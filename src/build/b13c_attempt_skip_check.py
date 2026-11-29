"""Build step 13c: reproduce the b13b attempt-skip outputs with pandas and statsmodels.

Recomputes the weighted skip percentages, the skipper-vs-answerer profile, the skip
contrasts (unadjusted and adjusted), every per-imputation contrast log-PR from the
saved imputed attempt values, and the two deterministic extremes. Each must equal
the R survey estimate to ``TOLERANCE``, or the step exits 1.

Usage (project root, after b13b_attempt_skip.R):
    .venv/bin/python src/build/b13c_attempt_skip_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from b11b_pathways_check import GROUPS, QUANTITIES, prepare
from b12b_robustness_check import log_prs, weighted_pct

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD = PROJECT_ROOT / "reports" / "build"
SKIP_FRAME = (
    PROJECT_ROOT
    / "data"
    / "analytical_datasets"
    / "yrbs_attempt_skip_frame_2013_2025.csv"
)
DRAW_DIR = PROJECT_ROOT / "data" / "imputed" / "attempt_skip"
TOLERANCE = 1e-6
SKIP_GROUPS = {**GROUPS, "overall": "year == year"}  # attempt is missing for skippers
EXTREMES = {"no_skipper_attempted": 0.0, "every_skipper_attempted": 1.0}


def check_rates(d: pd.DataFrame) -> float:
    """Skip percentages overall, by group and by year."""
    worst = 0.0
    for name in ("rates", "rates_by_year"):
        for row in pd.read_csv(BUILD / f"attempt_skip_{name}.csv").itertuples():
            mask = d.eval(SKIP_GROUPS[row.group])
            if name == "rates_by_year":
                mask &= d["year"] == row.year
            worst = max(worst, abs(weighted_pct(d, "skipped", mask) - row.pct))
    return worst


def check_profile(d: pd.DataFrame) -> float:
    """Ideation, plan and depression among skippers and answerers."""
    worst = 0.0
    for row in pd.read_csv(BUILD / "attempt_skip_profile.csv").itertuples():
        status = d["skipped"] == (1 if row.status == "skipped" else 0)
        mask = status & d.eval(SKIP_GROUPS[row.group])
        worst = max(worst, abs(weighted_pct(d, row.quantity, mask) - row.pct))
    return worst


def check_rate_contrasts(d: pd.DataFrame) -> float:
    """Skip contrasts, unadjusted and adjusted."""
    con = pd.read_csv(BUILD / "attempt_skip_rate_contrasts.csv")
    everyone = pd.Series(True, index=d.index)
    worst = 0.0
    for adjusted, block in con.groupby("adjusted"):
        py = log_prs(d, "skipped", everyone, bool(adjusted))
        for row in block.itertuples():
            worst = max(worst, abs(py[row.contrast] - row.est))
    return worst


def contrasts_with_attempt(d: pd.DataFrame, filled: pd.Series) -> dict:
    """Both bound quantities' log-PRs with the given attempt values filled in."""
    dk = d.assign(attempt=filled)
    out = {}
    for qn in ("no_ideation_given_attempt", "attempt_given_no_ideation"):
        y, cond = QUANTITIES[qn]
        for name, est in log_prs(dk, y, dk.eval(cond), adjust=False).items():
            out[(qn, name)] = est
    return out


def check_bounds(d: pd.DataFrame) -> float:
    """Per-imputation contrasts from the saved draws, and the two extremes.

    Raises:
        ValueError: If a saved draw file does not cover the skippers exactly.
    """
    per_imp = pd.read_csv(BUILD / "attempt_skip_per_imputation.csv")
    skippers = d.index[d["skipped"] == 1]
    worst = 0.0
    for scenario, block in per_imp.groupby("scenario"):
        delta = scenario.removeprefix("delta_")
        draws = pd.read_csv(DRAW_DIR / f"delta_{delta}.csv.gz")
        rows = draws["row"].to_numpy() - 1  # R row numbers are 1-based
        if not (d.index[rows] == skippers).all():
            raise ValueError(f"{scenario}: saved draws do not match the skippers")
        for imp, imp_block in block.groupby("imp"):
            filled = d["attempt"].copy()
            filled.iloc[rows] = draws[f"X{imp}"].to_numpy()
            py = contrasts_with_attempt(d, filled)
            for row in imp_block.itertuples():
                worst = max(worst, abs(py[(row.quantity, row.contrast)] - row.est))
    bounds = pd.read_csv(BUILD / "attempt_skip_bounds.csv")
    for scenario, value in EXTREMES.items():
        py = contrasts_with_attempt(d, d["attempt"].fillna(value))
        for row in bounds[bounds["scenario"] == scenario].itertuples():
            worst = max(worst, abs(py[(row.quantity, row.contrast)] - row.est))
    return worst


def main() -> int:
    """Run every comparison; exit 1 on any mismatch or unreadable input."""
    try:
        d = prepare(SKIP_FRAME)
        d["skipped"] = d["attempt"].isna().astype(int)
        d["plan"] = 1 - d["no_plan"]
        results = {
            "skip percentages": check_rates(d),
            "skipper profile": check_profile(d),
            "skip contrasts": check_rate_contrasts(d),
            "bounds": check_bounds(d),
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
