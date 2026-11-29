"""Shared survey-design helpers for the Python build steps.

Year-aware labels come from the analytic file (``strata_y``, ``psu_y``); this
module only reads them and fixes the demographic coding, so Python and R use
the same design and the same "Missing" levels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MISSING_LEVEL = "Missing"
DESIGN_COLS = ["weight", "strata_y", "psu_y", "year"]


def read_analytic(path: Path) -> pd.DataFrame:
    """Read a build CSV and give sex and race an explicit Missing level.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a design column has missing values.
    """
    d = pd.read_csv(path, low_memory=False)
    if d[DESIGN_COLS].isna().any().any():
        raise ValueError(f"{path}: missing design values")
    d[["sex", "race"]] = d[["sex", "race"]].fillna(MISSING_LEVEL)
    return d


def design_arrays(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(weights, year-aware strata, year-aware clusters) as numpy arrays."""
    return (
        d["weight"].to_numpy(float),
        d["strata_y"].astype(str).to_numpy(),
        d["psu_y"].astype(str).to_numpy(),
    )
