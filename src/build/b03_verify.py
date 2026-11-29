"""Build step 3 check: imputation changed nothing except missing cells (and skip edits).

For each of the 20 imputed files, against the gated analytic file:
    - same rows, same order, same columns for the design, demographics and outcomes;
    - every observed value of every imputed item is unchanged, except the
      consistency edits (dependent sexual-behavior items set to 0 where
      ever-had-sex is 0, which can only touch imputed cells or imputed eversex);
    - no imputed item has a missing value; all values are 0 or 1;
    - the predictor matrix b03 wrote gives every imputed item depression,
      ideation, plan and attempt as predictors, and no item predicts itself;
      for the ML set, depression and plan always and attempt and ideation never.

Usage (project root):
    .venv/bin/python src/build/b03_verify.py      inference set
    .venv/bin/python src/build/b03_verify.py ml   ML set
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYTIC = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
CANDIDATES = PROJECT_ROOT / "reports" / "build" / "candidate_items.csv"
N_IMP = 20
FIXED = ["year", "weight", "strata_y", "psu_y", "sex", "race", "race7", "age", "grade"]
OUTCOMES = [
    "sad_qn26",
    "thinksuicide_qn27",
    "plansuicide_qn28",
    "suicideattempt_qn29",
    "suicideatt_injury_qn30",  # carried unchanged, never imputed
]
DEPRESSION, IDEATION, PLANNING, ATTEMPT = OUTCOMES[:4]
ML_SET = "ml"
# set name -> (imputed file pattern, predictor file, required, forbidden predictors)
SETS = {
    "inference": (  # all four suicidality variables forced
        "data/imputed/yrbs2025_imputed_m{:02d}.csv",
        "reports/build/imputation_predictors.csv",
        {DEPRESSION, IDEATION, PLANNING, ATTEMPT},
        set(),
    ),
    ML_SET: (  # outcome-free imputations for ML
        "data/imputed/ml/yrbs2025_imputed_m{:02d}.csv",
        "reports/build/imputation_predictors_ml.csv",
        {DEPRESSION, PLANNING},
        {IDEATION, ATTEMPT},
    ),
}


def verify_predictors(
    raw: pd.DataFrame,
    pred: pd.DataFrame,
    items: list[str],
    required: set[str],
    forbidden: set[str],
) -> list[str]:
    """Problems in the predictor matrix (empty list means it passed).

    Args:
        raw: the never-imputed analytic file.
        pred: one row per (item, predictor) pair that b03 used.
        items: the items b03 imputes or carries.
        required: predictors every imputed item must use.
        forbidden: predictors no imputed item may use.

    Returns:
        One message per imputed item that lacks a required predictor, uses a
        forbidden one, or predicts itself.
    """
    problems = []
    imputed = [v for v in items if raw[v].isna().any()]
    used = pred.groupby("item")["predictor"].apply(set)
    for item in imputed:
        missing = required - used.get(item, set())
        if missing:
            problems.append(f"{item}: not predicted by {sorted(missing)}")
        leaked = forbidden & used.get(item, set())
        if leaked:
            problems.append(f"{item}: predicted by forbidden {sorted(leaked)}")
        if item in used.get(item, set()):
            problems.append(f"{item}: predicts itself")
    return problems


def verify(raw: pd.DataFrame, imp: pd.DataFrame, items: list[str]) -> list[str]:
    """Problems found in one imputed file (empty list means it passed)."""
    problems = []
    if len(imp) != len(raw):
        return [f"rows {len(imp)} vs {len(raw)}"]
    for col in (
        FIXED + OUTCOMES
    ):  # compare values, not dtypes (R writes 16, pandas 16.0)
        same = (
            raw[col]
            .fillna("NA")
            .astype(str)
            .str.removesuffix(".0")
            .equals(imp[col].fillna("NA").astype(str).str.removesuffix(".0"))
        )
        if not same:
            problems.append(f"{col} changed")
    for item in items:
        observed = raw[item].notna()
        if not np.array_equal(raw.loc[observed, item], imp.loc[observed, item]):
            problems.append(f"{item}: observed values changed")
        if imp[item].isna().any() or not imp[item].isin([0, 1]).all():
            problems.append(f"{item}: missing or non-binary values")
    return problems


def main() -> int:
    """Verify all imputations of the set named on the command line; exit 1 on any problem."""
    name = sys.argv[1] if len(sys.argv) > 1 else "inference"
    if name not in SETS:
        print(f"ERROR: unknown imputation set {name!r}", file=sys.stderr)
        return 1
    pattern, pred_file, required, forbidden = SETS[name]
    try:
        raw = pd.read_csv(ANALYTIC, low_memory=False)
        cand = pd.read_csv(CANDIDATES)
        items = cand.loc[cand["status"].isin(["candidate", "partial-cycle"]), "item"]
        pred = pd.read_csv(PROJECT_ROOT / pred_file)
        pred_problems = verify_predictors(raw, pred, list(items), required, forbidden)
        failed = bool(pred_problems)
        print(f"predictors: {'OK' if not pred_problems else '; '.join(pred_problems)}")
        for k in range(1, N_IMP + 1):
            imp = pd.read_csv(PROJECT_ROOT / pattern.format(k), low_memory=False)
            problems = verify(raw, imp, list(items))
            failed += bool(problems)
            print(f"m{k:02d}: {'OK' if not problems else '; '.join(problems)}")
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
