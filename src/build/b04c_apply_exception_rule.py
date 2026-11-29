"""Build step 4c: apply the observed-cycles criterion and fix the final item set.

A stability-selected partial-cycle item stays in only if its observed-cycles PR
(b04b, both routes) has a 95% CI excluding 1 and the two routes agree on the
point estimate to within ``ROUTE_TOLERANCE``. Otherwise it is excluded. This is
the partial-cycle rule's "supported by an observed-cycles sensitivity analysis",
the same standard qn49 met when it was first kept.

Reads reports/build/final_items.csv (b04_lasso.R, never modified here) and
writes reports/build/final_items_checked.csv, which every later step reads, so
re-running any step gives the same result.

Usage (project root, after b04b_exception_checks.py and .R):
    .venv/bin/python src/build/b04c_apply_exception_rule.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD = PROJECT_ROOT / "reports" / "build"
FINAL = BUILD / "final_items.csv"
ROUTES = {
    "py": BUILD / "exception_checks_statsmodels.csv",
    "r": BUILD / "exception_checks_survey.csv",
}
OUT_FILE = BUILD / "final_items_checked.csv"
EXCEPTION = "included: partial-cycle exception"
ROUTE_TOLERANCE = 0.01
NULL_PR = 1.0
EXCLUDED = "excluded: partial-cycle, not supported in observed cycles"


def supported(row: pd.Series) -> bool:
    """CI excludes 1 in both routes, same direction, points agree.

    Raises:
        ValueError: If the two routes disagree on the point estimate.
    """
    if abs(row["item_pr_py"] - row["item_pr_r"]) > ROUTE_TOLERANCE:
        raise ValueError(
            f"{row['item']}: routes disagree ({row['item_pr_py']}, {row['item_pr_r']})"
        )
    above = all(row[f"item_lo_{k}"] > NULL_PR for k in ROUTES)
    below = all(row[f"item_hi_{k}"] < NULL_PR for k in ROUTES)
    return above or below


def main() -> int:
    """Join both routes, apply the criterion, write the checked item set."""
    try:
        final = pd.read_csv(FINAL)
        py, r = (pd.read_csv(p).set_index("item") for p in ROUTES.values())
        cols = ["item_pr", "item_lo", "item_hi"]
        checks = py[cols].add_suffix("_py").join(r[cols].add_suffix("_r"), how="outer")
        checks["supported"] = checks.reset_index().apply(supported, axis=1).to_numpy()
        is_exc = final["final_status"].str.startswith(EXCEPTION)
        missing = set(final.loc[is_exc, "item"]) - set(checks.index)
        if missing:
            raise ValueError(f"no observed-cycles check for {sorted(missing)}")
        final["lasso_status"] = final["final_status"]
        ok = final["item"].map(lambda i: bool(checks["supported"].get(i, True)))
        failed = is_exc & ~ok
        final.loc[failed, "final_status"] = EXCLUDED
        final = final.merge(checks, left_on="item", right_index=True, how="left")
        final.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    n = int(final["final_status"].str.startswith("included").sum())
    print(checks.round(3).to_string())
    print(f"final candidate predictors: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
