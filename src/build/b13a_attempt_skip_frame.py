"""Build step 13a: the attempt-item skip frame.

Applies the analytic-file sample rule (``build_analytic_2013_2025.build_new``) to the
raw 2025 SADC release with one change: a missing suicide-attempt answer is allowed.
The builder is called unchanged, with its required-variable list temporarily
excluding the attempt item, so the coding cannot drift from the analytic file.
Students who answered the attempt item must reproduce the analytic file exactly.

Usage (project root):
    .venv/bin/python src/build/b13a_attempt_skip_frame.py
Writes data/analytical_datasets/yrbs_attempt_skip_frame_2013_2025.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))
import build_analytic_2013_2025 as build
import check_yrbs2025_feasibility as feas

ATTEMPT = "suicideattempt_qn29"
OUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "analytical_datasets"
    / "yrbs_attempt_skip_frame_2013_2025.csv"
)


def skip_frame(sadc25: pd.DataFrame, item_map: pd.DataFrame) -> pd.DataFrame:
    """The sample rule without the attempt requirement, via the analytic builder."""
    required = build.REQUIRED
    build.REQUIRED = [c for c in required if c != ATTEMPT]
    try:
        return build.build_new(sadc25, item_map)
    finally:
        build.REQUIRED = required


def check_against_analytic(frame_csv: Path) -> int:
    """Answered-attempt rows of the written frame must equal the analytic file.

    Returns:
        The number of students who skipped the attempt item.

    Raises:
        ValueError: If the answered rows differ from the analytic file.
    """
    frame = pd.read_csv(frame_csv, low_memory=False)
    analytic = pd.read_csv(build.OUT_FILE, low_memory=False)
    answered = frame[frame[ATTEMPT].notna()].reset_index(drop=True)
    if not answered[analytic.columns].equals(analytic):
        raise ValueError("answered-attempt rows do not reproduce the analytic file")
    return int(frame[ATTEMPT].isna().sum())


def main() -> int:
    """Build, write and check the skip frame."""
    try:
        item_map = pd.read_csv(build.ITEM_MAP)
        _, sadc25, _, _ = feas.load_inputs(PROJECT_ROOT.parent)
        frame = skip_frame(sadc25, item_map)
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(OUT_FILE, index=False)
        skipped = check_against_analytic(OUT_FILE)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"skip frame: {len(frame):,} students, {skipped:,} skipped the attempt item")
    print("answered rows reproduce the analytic file exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
