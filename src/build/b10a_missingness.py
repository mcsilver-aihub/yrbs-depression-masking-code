"""Build step 10a: describe the missing data before it is imputed.

On the never-imputed analytic file, for the 54 imputed items:

    structure   every missing cell is either structural (the cycle did not field
                the item: under 5% of students answered it, the b02 rule) or item
                nonresponse (the cycle fielded it)
    by cycle    each item's missing share in each fielded cycle; a design that
                rotated items across questionnaire forms would leave large blocks
                of students missing an item within a cycle
    association weighted Poisson of "any nonresponse among Model B's 21 items
                (fielded cycles)" on attempt, depression, sex, race/ethnicity,
                grade, age and survey year; these statsmodels point estimates are
                the second route for b10b_missingness_assoc.R, which adds CIs

Usage (project root, after b04c):
    .venv/bin/python src/build/b10a_missingness.py
Writes reports/build/missingness_structure.csv, missingness_by_cycle.csv,
missingness_assoc_statsmodels.csv and data/analytical_datasets/missingness_flags.csv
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
FLAGS = PROJECT_ROOT / "data" / "analytical_datasets" / "missingness_flags.csv"
UNFIELDED_SHARE = 0.05  # same rule as b02: under 5% answered = not fielded
RETAIN_PCT = 80
IMPUTED_STATUS = ("candidate", "partial-cycle")
OUT_STRUCTURE = BUILD / "missingness_structure.csv"
OUT_BY_CYCLE = BUILD / "missingness_by_cycle.csv"
OUT_ASSOC = BUILD / "missingness_assoc_statsmodels.csv"
TERMS = [
    "suicideattempt_qn29",
    "sad_qn26",
    "C(sex, Treatment('F'))",
    "C(race, Treatment('white'))",
    "grade",
    "age",
    "C(year)",
]


def imputed_items() -> list[str]:
    """The 54 items b03 imputes (candidates and partial-cycle items)."""
    c = pd.read_csv(BUILD / "candidate_items.csv")
    return c.loc[c["status"].isin(IMPUTED_STATUS), "item"].tolist()


def model_b_items() -> list[str]:
    """Model B's LASSO items (>= 80%, attempt run) among the included items."""
    f = pd.read_csv(BUILD / "final_items_checked.csv")
    included = set(f.loc[f["final_status"].str.startswith("included"), "item"])
    s = pd.read_csv(BUILD / "lasso_selection_attempt.csv")
    return [v for v in s.loc[s["pct"] >= RETAIN_PCT, "variable"] if v in included]


def by_cycle(d: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    """Missing share of each item in each cycle, with the fielded flag."""
    share = d.groupby("year")[items].apply(lambda g: g.isna().mean())
    long = share.stack().rename("missing_share").rename_axis(["year", "item"])
    long = long.reset_index()
    long["fielded"] = (1 - long["missing_share"]) >= UNFIELDED_SHARE
    return long


def structure(d: pd.DataFrame, cycles: pd.DataFrame) -> pd.DataFrame:
    """Missing cells split into structural and item nonresponse."""
    n_by_year = d["year"].value_counts()
    cycles = cycles.assign(
        cells=cycles["year"].map(n_by_year) * cycles["missing_share"]
    )
    structural = cycles.loc[~cycles["fielded"], "cells"].sum()
    nonresponse = cycles.loc[cycles["fielded"], "cells"].sum()
    total = structural + nonresponse
    fielded = cycles[cycles["fielded"]]
    return pd.DataFrame(
        [
            {
                "missing_cells": round(total),
                "structural_cells": round(structural),
                "nonresponse_cells": round(nonresponse),
                "structural_pct": 100 * structural / total,
                "nonresponse_pct_of_fielded_cells": 100
                * nonresponse
                / (fielded["year"].map(n_by_year)).sum(),
                "fielded_item_cycles": len(fielded),
                "median_missing_pct_fielded": 100 * fielded["missing_share"].median(),
                "max_missing_pct_fielded": 100 * fielded["missing_share"].max(),
                "item_cycles_over_20pct": int((fielded["missing_share"] > 0.20).sum()),
            }
        ]
    )


def nonresponse_flags(
    d: pd.DataFrame, cycles: pd.DataFrame, items: list[str]
) -> pd.Series:
    """1 when a student skipped any Model B item that their cycle fielded."""
    fielded = cycles[cycles["fielded"]].groupby("item")["year"].apply(set)
    miss = np.zeros(len(d), dtype=bool)
    for item in items:
        asked = d["year"].isin(fielded.get(item, set())).to_numpy()
        miss |= asked & d[item].isna().to_numpy()
    return pd.Series(miss.astype(int), index=d.index, name="any_nonresponse")


def association(d: pd.DataFrame) -> pd.DataFrame:
    """Weighted Poisson log-PRs (point estimates equal svyglm's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(
            f"any_nonresponse ~ {' + '.join(TERMS)}",
            data=d,
            family=sm.families.Poisson(),
            var_weights=d["weight"],
        ).fit()
    return pd.DataFrame({"term": m.params.index, "est_py": m.params.to_numpy()})


def main() -> int:
    """Describe the missingness and write the flags for the R route."""
    try:
        d = read_analytic(ANALYTIC)
        items = imputed_items()
        cycles = by_cycle(d, items)
        cycles.to_csv(OUT_BY_CYCLE, index=False)
        summary = structure(d, cycles)
        summary.to_csv(OUT_STRUCTURE, index=False)
        d["any_nonresponse"] = nonresponse_flags(d, cycles, model_b_items())
        d[["any_nonresponse"]].to_csv(FLAGS, index=False)
        association(d).to_csv(OUT_ASSOC, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(summary.round(2).T.to_string(header=False))
    worst = cycles[cycles["fielded"]].nlargest(8, "missing_share")
    print("\nhighest missing shares in fielded cycles:")
    print(worst.round(3).to_string(index=False))
    print(f"\nany Model B nonresponse (unweighted): {d['any_nonresponse'].mean():.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
