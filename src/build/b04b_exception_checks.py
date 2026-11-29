"""Build step 4b: observed-cycles check for every retained partial-cycle exception.

For each item with final status "included: partial-cycle exception" (b04_lasso.R), using
the never-imputed 2013-2025 analytic file restricted to the cycles that asked it,
complete case on the Model B specification (depression, sex, race, grade, age,
survey year and the attempt-run LASSO items):
    - the item's own PR for attempt, with 95% CI;
    - depression's PR in the same model.
Weighted Poisson with cluster-robust SE by year-aware PSU (statsmodels).
``b04b_exception_checks.R`` re-fits the same extracts with the R survey package.

Usage (project root):
    .venv/bin/python src/build/b04b_exception_checks.py
Writes data/analytical_datasets/b04b_<item>.csv (gitignored) and
reports/build/exception_checks_statsmodels.csv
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

ANALYTIC = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
FINAL = PROJECT_ROOT / "reports" / "build" / "final_items.csv"
SELECTION = PROJECT_ROOT / "reports" / "build" / "lasso_selection_attempt.csv"
EXTRACT = "data/analytical_datasets/b04b_{}.csv"
OUT_FILE = PROJECT_ROOT / "reports" / "build" / "exception_checks_statsmodels.csv"
EXCEPTION = "included: partial-cycle exception"
RETAIN_PCT = 80
OUTCOME, EXPOSURE = "suicideattempt_qn29", "sad_qn26"
DEMO_TERMS = [
    "C(sex, Treatment('F'))",
    "C(race, Treatment('white'))",
    "grade",
    "age",
    "C(year)",
]


def model_b_items(final: pd.DataFrame) -> list[str]:
    """Attempt-run items at >= 80% among the final included items."""
    sel = pd.read_csv(SELECTION)
    included = set(final.loc[final["final_status"].str.startswith("included"), "item"])
    return [v for v in sel.loc[sel["pct"] >= RETAIN_PCT, "variable"] if v in included]


def extract_for(
    data: pd.DataFrame, item: str, unfielded: str, covs: list[str]
) -> pd.DataFrame:
    """Rows from the cycles that asked ``item``, complete case on the Model B spec."""
    skip = {int(y) for y in str(unfielded).split("/") if y}
    rows = data[~data["year"].isin(skip)]
    return rows.dropna(subset=[OUTCOME, EXPOSURE, item, "grade", "age", *covs])


def fit(cc: pd.DataFrame, item: str, covs: list[str]) -> dict[str, float]:
    """Item and depression PRs, cluster-robust by year-aware PSU."""
    q = [f"Q('{v}')" if v[0].isdigit() else v for v in covs]
    terms = [item, EXPOSURE, *DEMO_TERMS, *q]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(
            f"{OUTCOME} ~ {' + '.join(terms)}",
            data=cc,
            family=sm.families.Poisson(),
            var_weights=cc["weight"],
        ).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(cc["psu_y"])[0]})
    ci = np.exp(m.conf_int())
    return {
        "item_pr": float(np.exp(m.params[item])),
        "item_lo": float(ci.loc[item, 0]),
        "item_hi": float(ci.loc[item, 1]),
        "depression_pr": float(np.exp(m.params[EXPOSURE])),
        "n": int(m.nobs),
    }


def main() -> int:
    """Check every retained exception and write the results."""
    try:
        data = read_analytic(ANALYTIC)
        final = pd.read_csv(FINAL)
        covs_all = model_b_items(final)
        rows = []
        for r in final[final["final_status"].str.startswith(EXCEPTION)].itertuples():
            covs = [c for c in covs_all if c != r.item]
            cc = extract_for(data, r.item, r.unfielded_cycles, covs)
            cc.to_csv(PROJECT_ROOT / EXTRACT.format(r.item), index=False)
            rows.append(
                {"item": r.item, "cycles_excluded": r.unfielded_cycles}
                | fit(cc, r.item, covs)
            )
        out = pd.DataFrame(rows)
        out.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
