"""Build step 12b: reproduce the b12a robustness outputs with pandas and statsmodels.

Recomputes every survey-weighted percentage (weighted mean) and every contrast log-PR
(weighted Poisson GLM, same covariates and domain) written by ``b12a_robustness.R``.
Each must equal the R survey estimate to ``TOLERANCE``, or the step exits 1. The Wald
interaction tests are design-based and have no second route; their inputs, the
per-year contrasts, are checked here.

Usage (project root, after b12a_robustness.R):
    .venv/bin/python src/build/b12b_robustness_check.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "build"))
from b11b_pathways_check import (
    ANALYTIC,
    GROUPS,
    PERCENT,
    QUANTITIES,
    RACE_GROUPS,
    RACE_REF,
    SEX_GROUPS,
    SEX_REF,
    prepare,
)

BUILD = PROJECT_ROOT / "reports" / "build"
TOLERANCE = 1e-6
HARD_ITEMS = [
    "cocaineuse_qn50",
    "inhalantuse_qn51",
    "heroinuse_qn52",
    "methuse_qn53",
    "ecstasyuse_qn54",
    "ivdruguse_qn55",
]
INJURY = "suicideatt_injury_qn30"
ADJUST_RACE = ["age", "grade", "C(year)", "C(sex)"]
ADJUST_SEX = ["age", "grade", "C(year)", "C(race)"]
INJURY_QUANTITIES = {
    "injury_given_attempt_ideation": 1,
    "injury_given_attempt_no_ideation": 0,
}


def weighted_pct(d: pd.DataFrame, y: str, mask: pd.Series) -> float:
    """Survey-weighted percentage of ``y`` == 1 among rows in ``mask``."""
    sub = d[mask]
    return float(PERCENT * np.average(sub[y], weights=sub["weight"]))


def log_prs(d: pd.DataFrame, y: str, cond: pd.Series, adjust: bool) -> dict[str, float]:
    """Weighted Poisson log-PRs for race vs White and male vs female in ``cond``."""
    out: dict[str, float] = {}
    specs = [
        ("race", RACE_GROUPS, RACE_REF, "white", ADJUST_RACE),
        ("sex", SEX_GROUPS, SEX_REF, "F", ADJUST_SEX),
    ]
    for col, groups, ref, label, covs in specs:
        sub = d[cond & d[col].isin(groups)].copy()
        sub["grp"] = sub[col].astype(str)
        rhs = " + ".join([f"C(grp, Treatment('{ref}'))", *(covs if adjust else [])])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm(
                f"{y} ~ {rhs}",
                data=sub,
                family=sm.families.Poisson(),
                var_weights=sub["weight"],
            ).fit()
        for g in groups:
            if g != ref:
                out[f"{g} vs {label}"] = float(
                    fit.params[f"C(grp, Treatment('{ref}'))[T.{g}]"]
                )
    return out


def check_prevalence(d: pd.DataFrame, path: Path, extra: pd.Series | None) -> float:
    """Largest |difference| over a b12a prevalence file (b11a quantities)."""
    prev = pd.read_csv(path)
    worst = 0.0
    for row in prev.itertuples():
        y, cond = QUANTITIES[row.quantity]
        mask = d.eval(cond) & d.eval(GROUPS[row.group])
        if "cut" in prev.columns:
            mask &= d["hard_count"] < row.cut
        if "year" in prev.columns:
            mask &= d["year"] == row.year
        if extra is not None:
            mask &= extra
        worst = max(worst, abs(weighted_pct(d, y, mask) - row.pct))
    return worst


def check_contrasts(d: pd.DataFrame, path: Path, adjust: bool) -> float:
    """Largest |log difference| over a b12a contrast file."""
    con = pd.read_csv(path)
    keys = [k for k in ("cut", "year") if k in con.columns]
    worst = 0.0
    for key, block in con.groupby(["quantity", *keys]):
        qn = key[0]
        y, cond = QUANTITIES[qn]
        mask = d.eval(cond)
        for k, v in zip(keys, key[1:]):
            mask &= (d["hard_count"] < v) if k == "cut" else (d["year"] == v)
        py = log_prs(d, y, mask, adjust)
        for row in block.itertuples():
            worst = max(worst, abs(py[row.contrast] - row.est))
    return worst


def check_injury(d: pd.DataFrame) -> float:
    """Largest |difference| over the injury percentages and log-PRs."""
    answered = (d["attempt"] == 1) & d["injury"].notna()
    worst = 0.0
    for row in pd.read_csv(BUILD / "robust_injury_prevalence.csv").itertuples():
        mask = (
            answered
            & (d["ideation"] == INJURY_QUANTITIES[row.quantity])
            & d.eval(GROUPS[row.group])
        )
        worst = max(worst, abs(weighted_pct(d, "injury", mask) - row.pct))
    for row in pd.read_csv(BUILD / "robust_injury_contrasts.csv").itertuples():
        sub = d[answered & d.eval(GROUPS[row.group])]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm(
                "injury ~ no_ideation",
                data=sub,
                family=sm.families.Poisson(),
                var_weights=sub["weight"],
            ).fit()
        worst = max(worst, abs(float(fit.params["no_ideation"]) - row.est))
    return worst


def main() -> int:
    """Run every comparison; exit 1 on any mismatch or unreadable input."""
    try:
        d = prepare(ANALYTIC)
        d["injury"] = d[INJURY]
        d["hard_count"] = (d[HARD_ITEMS] == 1).sum(axis=1)
        results = {
            "injury": check_injury(d),
            "excluded percentages": check_prevalence(
                d, BUILD / "robust_excluded_prevalence.csv", None
            ),
            "excluded contrasts": check_contrasts(
                d, BUILD / "robust_excluded_contrasts.csv", adjust=False
            ),
            "adjusted contrasts": check_contrasts(
                d, BUILD / "robust_adjusted_contrasts.csv", adjust=True
            ),
            "by-year percentages": check_prevalence(
                d, BUILD / "robust_by_year_prevalence.csv", None
            ),
            "by-year contrasts": check_contrasts(
                d, BUILD / "robust_by_year_contrasts.csv", adjust=False
            ),
        }
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for name, worst in results.items():
        print(f"{name}: max |difference| {worst:.1e}")
    ok = all(w <= TOLERANCE for w in results.values())
    print("ALL ROUTES AGREE" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
