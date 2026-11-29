"""Build step 2: classify every behavioral item before imputation.

Rules, applied to the 2013-2025 analytic file:
    no 2025 code       : excluded (CDC does not harmonize the item)
    missing >= 50%     : excluded, not imputed (high missingness)
    observed < 5% in some cycle : partial-cycle; imputed, then kept only if
                         stability-selected (>= 80% in a LASSO run)
    otherwise          : candidate
The final status of partial-cycle items is set after LASSO (build step 4).

Usage (project root):
    .venv/bin/python src/build/b02_candidates.py
Writes reports/build/candidate_items.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYTIC = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
ITEM_MAP = PROJECT_ROOT / "data" / "item_map.csv"
OUT_FILE = PROJECT_ROOT / "reports" / "build" / "candidate_items.csv"
HIGH_MISSING = 0.50  # carried from the original imputation rule
UNFIELDED_SHARE = 0.05
CANDIDATE, PARTIAL = "candidate", "partial-cycle"
EXPECTED_FULLY_FIELDED = (
    46  # rule above on the current sample (drinkdrive_qn10 at 50.2% missing)
)


def classify(data: pd.DataFrame, item_map: pd.DataFrame) -> pd.DataFrame:
    """One row per behavioral item: missing share, unfielded cycles, status."""
    rows = []
    for row in item_map[item_map["role"] == "behavioral"].itertuples():
        if pd.isna(row.qn_2025):
            rows.append({"item": row.item, "status": "excluded: no 2025 code"})
            continue
        missing = float(data[row.item].isna().mean())
        observed = data.groupby("year")[row.item].apply(lambda s: s.notna().mean())
        gaps = [str(y) for y, share in observed.items() if share < UNFIELDED_SHARE]
        if missing >= HIGH_MISSING:
            status = "excluded: high missingness"
        elif gaps:
            status = PARTIAL
        else:
            status = CANDIDATE
        rows.append(
            {
                "item": row.item,
                "status": status,
                "missing_share": missing,
                "unfielded_cycles": "/".join(gaps),
            }
        )
    return pd.DataFrame(rows).merge(item_map[["item", "domain"]], on="item", how="left")


def main() -> int:
    """Classify items, check the expected count, write the table."""
    try:
        table = classify(pd.read_csv(ANALYTIC, low_memory=False), pd.read_csv(ITEM_MAP))
        n_candidate = int((table["status"] == CANDIDATE).sum())
        if n_candidate != EXPECTED_FULLY_FIELDED:
            raise ValueError(
                f"{n_candidate} fully fielded candidates, expected {EXPECTED_FULLY_FIELDED}"
            )
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(table["status"].value_counts().to_string())
    print(table[table["status"] == PARTIAL].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
