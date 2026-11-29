"""Build step 11b: reproduce the screening-pathway outputs with pandas and statsmodels.

Every survey-weighted percentage in ``pathways_prevalence.csv`` is recomputed as a
weighted mean, and every contrast log-PR in ``pathways_contrasts.csv`` as a weighted
Poisson GLM coefficient on the same conditioning domain. Each must equal the R survey
estimate to ``TOLERANCE``, or the step exits 1.

Usage (project root, after b11a_pathways.R):
    .venv/bin/python src/build/b11b_pathways_check.py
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
from design import read_analytic

BUILD = PROJECT_ROOT / "reports" / "build"
ANALYTIC = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
IN_PREV = BUILD / "pathways_prevalence.csv"
IN_CONTRAST = BUILD / "pathways_contrasts.csv"
TOLERANCE = 1e-6
PERCENT = 100
RACE_REF, SEX_REF = "white", "F"
RACE_GROUPS = ["white", "black", "hispanic", "other"]
SEX_GROUPS = ["F", "M"]

QUANTITIES: dict[str, tuple[str, str]] = {
    "no_ideation_given_attempt": ("no_ideation", "attempt == 1"),
    "attempt_given_ideation": ("attempt", "ideation == 1"),
    "attempt_given_no_ideation": ("attempt", "ideation == 0"),
    "attempt_given_neither": ("attempt", "ideation == 0 & dep == 0"),
    "attempt_given_dep_no_ideation": ("attempt", "ideation == 0 & dep == 1"),
    "no_plan_given_attempt": ("no_plan", "attempt == 1"),
    "dep_given_attempt_no_ideation": ("dep", "attempt == 1 & ideation == 0"),
}
GROUPS: dict[str, str] = {
    "overall": "attempt == attempt",
    "white": "race == 'white'",
    "black": "race == 'black'",
    "hispanic": "race == 'hispanic'",
    "other": "race == 'other'",
    "aian": "aian == 1",
    "female": "sex == 'F'",
    "male": "sex == 'M'",
}


def prepare(path: Path) -> pd.DataFrame:
    """The analytic file with the pathway indicator columns b11a uses."""
    d = read_analytic(path)
    d = d.assign(
        attempt=d["suicideattempt_qn29"],
        ideation=d["thinksuicide_qn27"],
        dep=d["sad_qn26"],
        no_ideation=1 - d["thinksuicide_qn27"],
        no_plan=1 - d["plansuicide_qn28"],
        aian=(d["race7"] == "AI/AN").astype(int),
    )
    return d


def weighted_pct(d: pd.DataFrame, y: str, mask: pd.Series) -> float:
    """Survey-weighted percentage of ``y`` == 1 among rows in ``mask``."""
    sub = d[mask]
    return float(PERCENT * np.average(sub[y], weights=sub["weight"]))


def contrast_log_prs(d: pd.DataFrame, y: str, cond: pd.Series) -> dict[str, float]:
    """Unadjusted weighted Poisson log-PRs: race vs White and male vs female."""
    out: dict[str, float] = {}
    specs = [
        ("race", RACE_GROUPS, RACE_REF, "white"),
        ("sex", SEX_GROUPS, SEX_REF, "F"),
    ]
    for col, groups, ref, label in specs:
        sub = d[cond & d[col].isin(groups)].copy()
        sub[col] = sub[col].astype(str)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm(
                f"{y} ~ C({col}, Treatment('{ref}'))",
                data=sub,
                family=sm.families.Poisson(),
                var_weights=sub["weight"],
            ).fit()
        for g in groups:
            if g != ref:
                out[f"{g} vs {label}"] = float(
                    fit.params[f"C({col}, Treatment('{ref}'))[T.{g}]"]
                )
    return out


def max_differences(d: pd.DataFrame) -> tuple[float, float, int, int]:
    """Largest absolute differences from the R outputs, and rows compared.

    Raises:
        KeyError: If an R row has no matching quantity, group or contrast.
    """
    prev = pd.read_csv(IN_PREV)
    contrasts = pd.read_csv(IN_CONTRAST)
    worst_pct, worst_log = 0.0, 0.0
    for row in prev.itertuples():
        y, cond = QUANTITIES[row.quantity]
        mask = d.eval(cond) & d.eval(GROUPS[row.group])
        worst_pct = max(worst_pct, abs(weighted_pct(d, y, mask) - row.pct))
    for qn, (y, cond) in QUANTITIES.items():
        py = contrast_log_prs(d, y, d.eval(cond))
        r = contrasts[contrasts["quantity"] == qn].set_index("contrast")["est"]
        for name, est in py.items():
            worst_log = max(worst_log, abs(est - float(r[name])))
    return worst_pct, worst_log, len(prev), len(contrasts)


def main() -> int:
    """Compare both routes; exit 1 on any mismatch or unreadable input."""
    try:
        worst_pct, worst_log, n_prev, n_con = max_differences(prepare(ANALYTIC))
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{n_prev} percentages: max |difference| {worst_pct:.1e} points")
    print(f"{n_con} contrasts: max |log difference| {worst_log:.1e}")
    ok = worst_pct <= TOLERANCE and worst_log <= TOLERANCE
    print("ALL ROUTES AGREE" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
