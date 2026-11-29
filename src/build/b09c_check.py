"""Build step 9c check: re-derive every b09b point estimate with statsmodels.

For each candidate item, imputation, group and contrast, the same specification
as b09b is fitted as a weighted Poisson GLM (statsmodels). Its coefficient must
equal the R survey estimate in group_factors_per_imputation.csv to ``TOLERANCE``
on the log scale, for every single fit (not only the pooled mean).

Usage (project root, after b09b_group_factors.R):
    .venv/bin/python src/build/b09c_check.py
Writes reports/build/group_factors_check.csv
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "build"))
from design import read_analytic

BUILD = PROJECT_ROOT / "reports" / "build"
IMPUTED = "data/imputed/yrbs2025_imputed_m{:02d}.csv"
IN_R = BUILD / "group_factors_per_imputation.csv"
OUT_FILE = BUILD / "group_factors_check.csv"
RETAIN_PCT = 80
TOLERANCE = 1e-6
WORKERS = 6
ATTEMPT, EXPOSURE = "suicideattempt_qn29", "sad_qn26"
DEMO = {
    "sex": "C(sex, Treatment('F'))",
    "race": "C(race, Treatment('white'))",
    "grade": "grade",
    "age": "age",
    "year": "C(year)",
}
GROUPS = {
    "white": ("race", "white"),
    "black": ("race", "black"),
    "hispanic": ("race", "hispanic"),
    "other": ("race", "other"),
    "sex_F": ("sex", "F"),
    "sex_M": ("sex", "M"),
}
CONTRASTS = {
    "black vs white": ("race", "black", "white"),
    "hispanic vs white": ("race", "hispanic", "white"),
    "other vs white": ("race", "other", "white"),
    "M vs F": ("sex", "M", "F"),
}


def q(v: str) -> str:
    """Formula-safe name (8hoursleep_qn85 starts with a digit)."""
    return f"Q('{v}')" if v[0].isdigit() else v


def model_b_items() -> list[str]:
    """Model B's LASSO items (>= 80%, attempt run) among the included items."""
    final = pd.read_csv(BUILD / "final_items_checked.csv")
    included = set(final.loc[final["final_status"].str.startswith("included"), "item"])
    s = pd.read_csv(BUILD / "lasso_selection_attempt.csv")
    return [v for v in s.loc[s["pct"] >= RETAIN_PCT, "variable"] if v in included]


def terms(item: str, base_items: list[str], drop: str | None) -> list[str]:
    """Model B terms plus the item, without the demographic named ``drop``."""
    demo = [t for k, t in DEMO.items() if k != drop]
    items = list(dict.fromkeys([*base_items, item]))
    return [EXPOSURE, *demo, *(q(v) for v in items)]


def coef(d: pd.DataFrame, rhs: list[str], name: str) -> float:
    """One weighted Poisson coefficient (equals svyglm's point estimate)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(
            f"{ATTEMPT} ~ {' + '.join(rhs)}",
            data=d,
            family=sm.families.Poisson(),
            var_weights=d["weight"],
        ).fit()
    return float(m.params[name])


def one_imputation(args: tuple[int, list[str], list[str]]) -> list[dict]:
    """Every within-group and contrast fit for one imputation."""
    k, candidates, base_items = args
    d = read_analytic(PROJECT_ROOT / IMPUTED.format(k))
    rows = []
    for item in candidates:
        for g, (col, level) in GROUPS.items():
            sub = d[d[col] == level]
            est = coef(sub, terms(item, base_items, col), q(item))
            rows.append({"imp": k, "item": item, "group": g, "est_py": est})
        for cname, (col, level, ref) in CONTRASTS.items():
            sub = d[d[col].isin([level, ref])].copy()
            sub["groupf"] = (sub[col] == level).astype(int)
            rhs = [*terms(item, base_items, col), "groupf", f"{q(item)}:groupf"]
            est = coef(sub, rhs, f"{q(item)}:groupf")
            rows.append({"imp": k, "item": item, "group": cname, "est_py": est})
    return rows


def main() -> int:
    """Compare every R fit with statsmodels; exit 1 on any mismatch."""
    try:
        r = pd.read_csv(IN_R)
        candidates = sorted(r["item"].unique())
        base_items = model_b_items()
        jobs = [(k, candidates, base_items) for k in sorted(r["imp"].unique())]
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            py = pd.DataFrame(
                [row for rows in pool.map(one_imputation, jobs) for row in rows]
            )
        out = r.merge(py, on=["imp", "item", "group"], validate="one_to_one")
        if len(out) != len(r):
            raise ValueError(f"matched {len(out)} of {len(r)} R fits")
        out["abs_diff"] = (out["est"] - out["est_py"]).abs()
        out.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    worst = float(out["abs_diff"].max())
    bad = int((out["abs_diff"] > TOLERANCE).sum())
    print(f"{len(out)} fits compared; max |log difference| {worst:.2e}")
    print("ALL ROUTES AGREE" if bad == 0 else f"MISMATCH in {bad} fits")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
