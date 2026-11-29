"""Build step 5 check: re-derive the pooled regression point estimates another way.

Route 2 for every overall and race/sex-subgroup depression PR (B0, A) and the
overall crude, B, C: statsmodels weighted Poisson on each of the 20 imputations,
averaged on the log scale (the Rubin point estimate). Must equal the R survey
pooled estimate to ``TOLERANCE`` on the log scale.
Route 2 also for the additive interaction (RERI): for Black, Hispanic and Other
vs White, a weighted Poisson on the race pair with Model B0 covariates and a group x
depression term gives exp(b_dep + b_grp + b_int) - exp(b_dep) - exp(b_grp) + 1 in each
imputation, which must equal the R per-imputation RERI to ``TOLERANCE``.
Route 3 for the crude PR: ratio of weighted attempt prevalences, depressed vs not,
by hand (identical in every imputation, since no imputed variable is used).

Usage (project root, after b05_regression.R):
    .venv/bin/python src/build/b05_check.py
Writes reports/build/regression_check.csv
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
IMPUTED = "data/imputed/yrbs2025_imputed_m{:02d}.csv"
N_IMP = 20
RETAIN_PCT = 80
TOLERANCE = 1e-6
ATTEMPT, IDEATION, PLANNING, EXPOSURE = (
    "suicideattempt_qn29",
    "thinksuicide_qn27",
    "plansuicide_qn28",
    "sad_qn26",
)
DEMO = [
    "C(sex, Treatment('F'))",
    "C(race, Treatment('white'))",
    "grade",
    "age",
    "C(year)",
]
RACE_REF = "white"
RERI_GROUPS = ["black", "hispanic", "other"]
GROUPS = {
    "overall": None,
    "white": ("race", "white"),
    "black": ("race", "black"),
    "hispanic": ("race", "hispanic"),
    "other": ("race", "other"),
    "sex_F": ("sex", "F"),
    "sex_M": ("sex", "M"),
}


def q(v: str) -> str:
    """Formula-safe name (8hoursleep_qn85 starts with a digit)."""
    return f"Q('{v}')" if v[0].isdigit() else v


def selected(tag: str, included: set[str]) -> list[str]:
    """LASSO items at >= 80% for one outcome run, among the final included items."""
    s = pd.read_csv(BUILD / f"lasso_selection_{tag}.csv")
    return [q(v) for v in s.loc[s["pct"] >= RETAIN_PCT, "variable"] if v in included]


def log_pr(d: pd.DataFrame, y: str, terms: list[str]) -> float:
    """Weighted Poisson log-PR for depression (equals svyglm's point estimate)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(
            f"{y} ~ {' + '.join(terms)}",
            data=d,
            family=sm.families.Poisson(),
            var_weights=d["weight"],
        ).fit()
    return float(m.params[EXPOSURE])


def reri(d: pd.DataFrame, group: str, b0_terms: list[str]) -> float:
    """RERI for one race vs White, Model B0 covariates, on the race pair."""
    pair = d[d["race"].isin([group, RACE_REF])].copy()
    pair["grp"] = (pair["race"] == group).astype(int)
    terms = [t for t in b0_terms if "C(race," not in t] + ["grp", f"{EXPOSURE}:grp"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = (
            smf.glm(
                f"{ATTEMPT} ~ {' + '.join(terms)}",
                data=pair,
                family=sm.families.Poisson(),
                var_weights=pair["weight"],
            )
            .fit()
            .params
        )
    a, g, ag = b[EXPOSURE], b["grp"], b[f"{EXPOSURE}:grp"]
    return float(np.exp(a + g + ag) - np.exp(a) - np.exp(g) + 1)


def check_reri(b0_terms: list[str]) -> float:
    """Largest |difference| between statsmodels and R per-imputation RERIs.

    Raises:
        KeyError: If an R RERI row is missing for a group or imputation.
    """
    per_imp = pd.read_csv(BUILD / "regression_per_imputation.csv")
    per_imp = per_imp[per_imp["quantity"] == "RERI"].set_index(["imp", "group"])
    worst = 0.0
    for k in range(1, N_IMP + 1):
        d = read_analytic(PROJECT_ROOT / IMPUTED.format(k))
        for g in RERI_GROUPS:
            r_est = float(per_imp.loc[(k, f"{g} vs white"), "est"])
            worst = max(worst, abs(reri(d, g, b0_terms) - r_est))
    return worst


def specs(included: set[str]) -> dict[str, tuple[str, list[str]]]:
    """Outcome and terms for each specification."""
    b_items, c_items = selected("attempt", included), selected("ideation", included)
    return {
        "crude": (ATTEMPT, [EXPOSURE]),
        "B0": (ATTEMPT, [EXPOSURE, *DEMO]),
        "B": (ATTEMPT, [EXPOSURE, *DEMO, *b_items]),
        "A": (ATTEMPT, [EXPOSURE, *DEMO, *b_items, IDEATION, PLANNING]),
        "C": (IDEATION, [EXPOSURE, *DEMO, *c_items]),
    }


def drop_constant(
    d: pd.DataFrame, group: tuple[str, str] | None, terms: list[str]
) -> list[str]:
    """Remove the grouping covariate inside its own subgroup."""
    if group is None:
        return terms
    return [t for t in terms if f"C({group[0]}," not in t]


def main() -> int:
    """Compare route 2 and 3 with the pooled R estimates; exit 1 on any mismatch."""
    try:
        final = pd.read_csv(BUILD / "final_items_checked.csv")
        included = set(
            final.loc[final["final_status"].str.startswith("included"), "item"]
        )
        sp = specs(included)
        wanted = [("overall", s) for s in sp] + [
            (g, s) for g in GROUPS if g != "overall" for s in ("B0", "A")
        ]
        logs = {key: [] for key in wanted}
        for k in range(1, N_IMP + 1):
            d = read_analytic(PROJECT_ROOT / IMPUTED.format(k))
            for g, s in wanted:
                group = GROUPS[g]
                dd = d if group is None else d[d[group[0]] == group[1]]
                y, terms = sp[s]
                logs[(g, s)].append(log_pr(dd, y, drop_constant(dd, group, terms)))
        pooled = pd.read_csv(BUILD / "regression_pooled.csv")
        pooled = pooled[
            (pooled["scale"] == "PR") & (pooled["quantity"] == "depression")
        ]
        rows = []
        for (g, s), values in logs.items():
            r_est = float(
                pooled.loc[(pooled["group"] == g) & (pooled["model"] == s), "est"].iloc[
                    0
                ]
            )
            py_est = float(np.mean(values))
            rows.append(
                {
                    "group": g,
                    "model": s,
                    "pr_r": np.exp(r_est),
                    "pr_statsmodels": np.exp(py_est),
                    "abs_log_diff": abs(r_est - py_est),
                }
            )
        out = pd.DataFrame(rows)
        dep = d[EXPOSURE] == 1
        by_hand = np.average(
            d.loc[dep, ATTEMPT], weights=d.loc[dep, "weight"]
        ) / np.average(d.loc[~dep, ATTEMPT], weights=d.loc[~dep, "weight"])
        out.to_csv(BUILD / "regression_check.csv", index=False)
        reri_worst = check_reri(sp["B0"][1])
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(out.round(4).to_string(index=False))
    crude = float(
        out.loc[(out["group"] == "overall") & (out["model"] == "crude"), "pr_r"].iloc[0]
    )
    print(
        f"crude PR by hand (weighted prevalence ratio): {by_hand:.4f}; R pooled {crude:.4f}"
    )
    print(
        f"RERI (3 race contrasts x {N_IMP} imputations): max |difference| {reri_worst:.1e}"
    )
    bad = out["abs_log_diff"] > TOLERANCE
    ok = (
        not bad.any()
        and abs(np.log(by_hand) - np.log(crude)) < TOLERANCE
        and reri_worst < TOLERANCE
    )
    reri_bad = reri_worst >= TOLERANCE
    print(
        "ALL ROUTES AGREE"
        if ok
        else f"MISMATCH in {int(bad.sum())} rows"
        + ("; RERI differs" if reri_bad else "")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
