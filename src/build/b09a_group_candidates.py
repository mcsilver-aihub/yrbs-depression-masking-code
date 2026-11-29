"""Build step 9a: rank the secondary items within each group by two methods.

Secondary items are the included candidate predictors (depression and the
demographics are not ranked). For Model B on the held-out PSUs:

    route 1  survey-weighted mean |SHAP| (b07_ml, Rubin-pooled by b07_pool), with
             the range of the item's rank across the 20 imputations
    route 2  permutation importance, mean drop in survey-weighted AUC (b07_pool)

Ranks are re-taken among the secondary items only. Each item's weighted
prevalence in each group (mean over the 20 imputations) gives the rare-exposure
flag (under 3%). Every item in any group's top 10 by either route becomes a
candidate for the regression routes in b09b.

Usage (project root, after b07_pool.py):
    .venv/bin/python src/build/b09a_group_candidates.py
Writes reports/build/group_factor_ranks.csv and group_factor_candidates.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from ml_common import BUILD, N_IMP, included_items, load_imputation

MODEL = "B"
TOP_N = 10
RARE_PREVALENCE = 0.03
GROUPS = {
    "white": ("race", "white"),
    "black": ("race", "black"),
    "hispanic": ("race", "hispanic"),
    "other": ("race", "other"),
    "sex_F": ("sex", "F"),
    "sex_M": ("sex", "M"),
}
IN_SHAP_POOLED = BUILD / "ml_shap_pooled.csv"
IN_SHAP_PER_IMP = BUILD / "ml_shap_per_imputation.csv"
IN_PERM_POOLED = BUILD / "ml_permutation_pooled.csv"
OUT_RANKS = BUILD / "group_factor_ranks.csv"
OUT_CANDIDATES = BUILD / "group_factor_candidates.csv"


def rank_within(frame: pd.DataFrame, value: str, by: list[str]) -> pd.Series:
    """Rank 1 = largest ``value`` within each ``by`` group (ties share the lower rank)."""
    return frame.groupby(by)[value].rank(ascending=False, method="min").astype(int)


def shap_route(items: list[str]) -> pd.DataFrame:
    """Route 1: pooled mean |SHAP| with CI, rank and rank range among the items.

    Raises:
        ValueError: If a group or item is missing from the SHAP outputs.
    """
    pooled = pd.read_csv(IN_SHAP_POOLED)
    pooled = pooled[
        (pooled["model"] == MODEL)
        & pooled["group"].isin(GROUPS)
        & pooled["feature"].isin(items)
    ].copy()
    if len(pooled) != len(GROUPS) * len(items):
        raise ValueError(f"SHAP pooled rows {len(pooled)}, expected groups x items")
    pooled["shap_rank"] = rank_within(pooled, "mean", ["group"])
    per_imp = pd.read_csv(IN_SHAP_PER_IMP)
    per_imp = per_imp[
        (per_imp["model"] == MODEL)
        & per_imp["group"].isin(GROUPS)
        & per_imp["feature"].isin(items)
    ].copy()
    per_imp["r"] = rank_within(per_imp, "mean_abs_shap", ["imp", "group"])
    spread = per_imp.groupby(["group", "feature"])["r"].agg(
        shap_rank_min="min", shap_rank_max="max"
    )
    out = pooled.rename(
        columns={"mean": "shap_mean", "lo": "shap_lo", "hi": "shap_hi"}
    )[["group", "feature", "shap_mean", "shap_lo", "shap_hi", "shap_rank"]]
    return out.merge(spread.reset_index(), on=["group", "feature"])


def permutation_route(items: list[str]) -> pd.DataFrame:
    """Route 2: mean AUC drop and its rank among the items.

    Raises:
        ValueError: If a group or item is missing from the permutation output.
    """
    perm = pd.read_csv(IN_PERM_POOLED)
    perm = perm[
        (perm["model"] == MODEL)
        & perm["group"].isin(GROUPS)
        & perm["feature"].isin(items)
    ].copy()
    if len(perm) != len(GROUPS) * len(items):
        raise ValueError(f"permutation rows {len(perm)}, expected groups x items")
    perm["perm_rank"] = rank_within(perm, "mean", ["group"])
    return perm.rename(columns={"mean": "perm_auc_drop"})[
        ["group", "feature", "perm_auc_drop", "perm_rank"]
    ]


def prevalence(items: list[str]) -> pd.DataFrame:
    """Weighted prevalence of each item per group, averaged over the imputations."""
    per_imp = []
    for k in range(1, N_IMP + 1):
        d = load_imputation(k)
        w = d["weight"].to_numpy()
        for g, (column, level) in GROUPS.items():
            m = (d[column] == level).to_numpy()
            values = d.loc[m, items].to_numpy(float)
            per_imp.append(
                pd.DataFrame(
                    {
                        "group": g,
                        "feature": items,
                        "prevalence": np.average(values, axis=0, weights=w[m]),
                    }
                )
            )
    return (
        pd.concat(per_imp).groupby(["group", "feature"])["prevalence"].mean()
    ).reset_index()


def main() -> int:
    """Rank, flag, and list the regression candidates."""
    try:
        items = included_items()
        ranks = shap_route(items).merge(
            permutation_route(items), on=["group", "feature"]
        )
        ranks = ranks.merge(prevalence(items), on=["group", "feature"])
        ranks["rare"] = ranks["prevalence"] < RARE_PREVALENCE
        ranks["top_shap"] = ranks["shap_rank"] <= TOP_N
        ranks["top_perm"] = ranks["perm_rank"] <= TOP_N
        ranks["top_both"] = ranks["top_shap"] & ranks["top_perm"]
        candidates = sorted(
            ranks.loc[ranks["top_shap"] | ranks["top_perm"], "feature"].unique()
        )
        ranks.sort_values(["group", "shap_rank"]).to_csv(OUT_RANKS, index=False)
        pd.DataFrame({"item": candidates}).to_csv(OUT_CANDIDATES, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{len(items)} secondary items; {len(candidates)} regression candidates")
    for g in GROUPS:
        top = ranks[(ranks["group"] == g) & ranks["top_both"]].sort_values("shap_rank")
        print(f"{g:9s} top 10 by both: {', '.join(top['feature'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
