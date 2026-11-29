"""Build step 7c: pool the ML results across the 20 imputations.

Metrics with a cluster-bootstrap SE in every imputation are combined by Rubin's
rules (within = mean bootstrap variance, between = variance of the 20 estimates).
AUCs are pooled on the logit scale (SE by the delta method) and back-transformed.
Metrics without an SE (CV mean and SD, Brier, slope, thresholds, PPV, NPV) are
reported as the mean with the min and max across imputations.
SHAP importance is the mean across imputations; ranks are taken on that mean.
Permutation importance (Model B) is the mean AUC drop across imputations,
with its min and max; ranks are taken on that mean.

Usage (project root, after b07_ml.py):
    .venv/bin/python src/build/b07_pool.py
Writes reports/build/ml_pooled.csv, ml_shap_pooled.csv, ml_permutation_pooled.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BUILD = Path(__file__).resolve().parents[2] / "reports" / "build"
IN_METRICS = BUILD / "ml_metrics_per_imputation.csv"
IN_SHAP = BUILD / "ml_shap_per_imputation.csv"
OUT_METRICS = BUILD / "ml_pooled.csv"
OUT_SHAP = BUILD / "ml_shap_pooled.csv"
IN_PERM = BUILD / "ml_permutation_per_imputation.csv"
OUT_PERM = BUILD / "ml_permutation_pooled.csv"
LEVEL = 0.975
LOGIT_METRICS = {"auc"}
KEYS = ["model", "design", "metric", "group"]


def rubin(est: np.ndarray, se: np.ndarray) -> tuple[float, float, float]:
    """Pooled estimate and 95% CI from per-imputation estimates and SEs."""
    m = len(est)
    qbar, ubar = float(np.mean(est)), float(np.mean(se**2))
    b = float(np.var(est, ddof=1)) if m > 1 else 0.0
    t = ubar + (1 + 1 / m) * b
    df = np.inf if b == 0 else (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2
    q = float(stats.t.ppf(LEVEL, df))
    return qbar, qbar - q * np.sqrt(t), qbar + q * np.sqrt(t)


def pool_group(g: pd.DataFrame) -> pd.Series:
    """One pooled row: Rubin CI where SEs exist, otherwise mean with range."""
    est, se = g["est"].to_numpy(float), g["se"].to_numpy(float)
    out = {"n_imp": len(g), "min_imp": est.min(), "max_imp": est.max()}
    if np.isnan(se).any():
        return pd.Series(out | {"est": est.mean(), "lo": np.nan, "hi": np.nan})
    if g.name[2] in LOGIT_METRICS:
        lest = np.log(est / (1 - est))
        lse = se / (est * (1 - est))
        q, lo, hi = rubin(lest, lse)
        inv = lambda v: 1 / (1 + np.exp(-v))
        return pd.Series(out | {"est": inv(q), "lo": inv(lo), "hi": inv(hi)})
    q, lo, hi = rubin(est, se)
    return pd.Series(out | {"est": q, "lo": lo, "hi": hi})


def pool_permutation(perm: pd.DataFrame) -> pd.DataFrame:
    """Mean AUC drop per model, group and feature across imputations, ranked."""
    out = (
        perm.groupby(["model", "group", "feature"])["auc_drop"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .rename(columns={"count": "n_imp"})
    )
    out["rank"] = out.groupby(["model", "group"])["mean"].rank(
        ascending=False, method="min"
    )
    return out.sort_values(["model", "group", "rank"])


def main() -> int:
    """Pool metrics and SHAP and write both tables."""
    try:
        metrics = pd.read_csv(IN_METRICS)
        pooled = (
            metrics.groupby(KEYS).apply(pool_group, include_groups=False).reset_index()
        )
        shap = pd.read_csv(IN_SHAP)
        imp = shap.groupby(["model", "group", "feature"])["mean_abs_shap"].agg(
            ["mean", "min", "max"]
        )
        imp = imp.reset_index()
        ci = (
            shap.rename(columns={"mean_abs_shap": "est"})
            .groupby(["model", "group", "feature"])
            .apply(
                lambda g: (
                    pd.Series(
                        dict(
                            zip(
                                ("pooled", "lo", "hi"),
                                rubin(g["est"].to_numpy(), g["se"].to_numpy()),
                                strict=True,
                            )
                        )
                    )
                    if g["se"].notna().all()
                    else pd.Series({"pooled": np.nan, "lo": np.nan, "hi": np.nan})
                ),
                include_groups=False,
            )
            .reset_index()
        )
        imp = imp.merge(
            ci[["model", "group", "feature", "lo", "hi"]],
            on=["model", "group", "feature"],
        )
        imp["rank"] = imp.groupby(["model", "group"])["mean"].rank(
            ascending=False, method="min"
        )
        rank_range = shap.groupby(["model", "group", "feature"])["rank"].agg(
            ["min", "max"]
        )
        imp = imp.merge(
            rank_range.rename(
                columns={"min": "rank_min_imp", "max": "rank_max_imp"}
            ).reset_index(),
            on=["model", "group", "feature"],
        )
        pool_permutation(pd.read_csv(IN_PERM)).to_csv(OUT_PERM, index=False)
        pooled.to_csv(OUT_METRICS, index=False)
        imp.sort_values(["model", "group", "rank"]).to_csv(OUT_SHAP, index=False)
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    main_rows = pooled[
        (pooled["group"] == "overall")
        & pooled["metric"].isin(["auc", "cv_auc_mean", "brier", "calibration_slope"])
    ]
    print(main_rows.round(4).to_string(index=False))
    dep = imp[imp["feature"] == "sad_qn26"][
        ["model", "group", "rank", "rank_min_imp", "rank_max_imp"]
    ]
    print("\ndepression SHAP rank (pooled; range over imputations):")
    print(dep.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
