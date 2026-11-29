"""Build step 10d check: reproduce the tipping-point fits with statsmodels.

For each saved scenario (uniform -1, uniform +2, attempters +2) and imputation,
the imputed Model B items from b10c are put back into the never-imputed analytic
file and Model B is refit as a weighted Poisson GLM. Its depression log-PR must
equal b10c's R survey estimate to ``TOLERANCE``. A second, structural check: the
saved items must agree with the analytic file wherever the item was observed.

Usage (project root, after b10c_delta.R):
    .venv/bin/python src/build/b10d_delta_check.py
Writes reports/build/delta_check.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "build"))
from design import read_analytic

BUILD = PROJECT_ROOT / "reports" / "build"
ANALYTIC = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
SAVE_DIR = PROJECT_ROOT / "data" / "imputed" / "delta"
IN_R = BUILD / "delta_per_imputation.csv"
OUT_FILE = BUILD / "delta_check.csv"
TOLERANCE = 1e-6
ATTEMPT, EXPOSURE = "suicideattempt_qn29", "sad_qn26"
DEMO = [
    "C(sex, Treatment('F'))",
    "C(race, Treatment('white'))",
    "grade",
    "age",
    "C(year)",
]


def q(v: str) -> str:
    """Formula-safe name (8hoursleep_qn85 starts with a digit)."""
    return f"Q('{v}')" if v[0].isdigit() else v


def log_pr(d: pd.DataFrame, items: list[str]) -> float:
    """Model B depression log-PR, weighted Poisson (equals svyglm's estimate)."""
    rhs = [EXPOSURE, *DEMO, *(q(v) for v in items)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(
            f"{ATTEMPT} ~ {' + '.join(rhs)}",
            data=d,
            family=sm.families.Poisson(),
            var_weights=d["weight"],
        ).fit()
    return float(m.params[EXPOSURE])


def main() -> int:
    """Compare every saved fit; exit 1 on any mismatch."""
    try:
        base = read_analytic(ANALYTIC)
        r = pd.read_csv(IN_R).set_index(["scenario", "imp"])
        rows = []
        for path in sorted(SAVE_DIR.glob("*_m*.csv.gz")):
            scenario, imp = path.name[: -len(".csv.gz")].rsplit("_m", 1)
            imputed = pd.read_csv(path)
            items = list(imputed.columns)
            observed = base[items].notna().to_numpy()
            changed = imputed[items].to_numpy() != base[items].to_numpy()
            if (changed & observed).any():
                raise ValueError(f"{path.name}: an observed value was changed")
            d = base.copy()
            d[items] = imputed[items].to_numpy()
            est_py = log_pr(d, items)
            est_r = float(r.loc[(scenario, int(imp)), "est"])
            rows.append(
                {
                    "scenario": scenario,
                    "imp": int(imp),
                    "est_r": est_r,
                    "est_py": est_py,
                    "abs_diff": abs(est_r - est_py),
                }
            )
        out = pd.DataFrame(rows)
        if out.empty:
            raise ValueError(f"no saved imputations in {SAVE_DIR}")
        out.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    bad = int((out["abs_diff"] > TOLERANCE).sum())
    print(f"{len(out)} fits compared; max |log difference| {out['abs_diff'].max():.1e}")
    print("ALL ROUTES AGREE" if bad == 0 else f"MISMATCH in {bad} fits")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
