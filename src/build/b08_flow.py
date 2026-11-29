"""Build step 8b: STROBE participant-flow counts for Figure 1.

Sequential exclusions from the raw CDC 2025 SADC release, in the order of the
sample rule in ``build_analytic_2013_2025.py``: all records, the seven cycles
2013-2025, then each required variable in turn. Missing values are identical in
raw codes and after recoding (raw items are only 1, 2 or missing), so the
raw columns are used directly. The final count must equal the analytic file.

Usage (project root):
    .venv/bin/python src/build/b08_flow.py
Writes reports/build/strobe_flow.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))
import build_analytic_2013_2025 as build
import check_yrbs2025_feasibility as feas

OUT_FILE = PROJECT_ROOT / "reports" / "build" / "strobe_flow.csv"
LABELS = {
    "weight": "missing survey weight",
    "stratum": "missing stratum",
    "PSU": "missing PSU",
    "year": "missing survey year",
    "grade": "missing or ungraded grade",
    "age": "missing age",
    "sad_qn26": "missing depression (Q26)",
    "thinksuicide_qn27": "missing suicidal ideation",
    "plansuicide_qn28": "missing suicide plan",
    "suicideattempt_qn29": "missing suicide attempt",
}


def main() -> int:
    """Count each sequential exclusion and check the final N."""
    try:
        item_map = pd.read_csv(build.ITEM_MAP).set_index("item")["qn_2025"]
        _, sadc25, _, _ = feas.load_inputs(PROJECT_ROOT.parent)
        analytic_n = len(pd.read_csv(build.OUT_FILE, usecols=["year"]))
        rows = [
            {
                "step": "All records, 2025 SADC combined national release",
                "remaining": len(sadc25),
            }
        ]
        d = sadc25[sadc25["year"].isin(build.YEARS)]
        rows.append(
            {
                "step": "Cycles 2013-2025",
                "remaining": len(d),
                "excluded": len(sadc25) - len(d),
            }
        )
        for col in build.REQUIRED:
            raw = item_map.get(col, col)
            kept = d[d[raw].notna()]
            rows.append(
                {
                    "step": f"Excluded: {LABELS[col]}",
                    "remaining": len(kept),
                    "excluded": len(d) - len(kept),
                }
            )
            d = kept
        if len(d) != analytic_n:
            raise ValueError(
                f"flow ends at {len(d):,}, analytic file has {analytic_n:,}"
            )
        out = pd.DataFrame(rows)
        out.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
