"""Build step 9d: label group-specific and shared secondary factors.

Inputs: the two importance routes and prevalence (b09a) and the regression route
(b09b). Families: race (White reference) and sex (Female reference).

    shared          top 10 by SHAP and by permutation in every group of the family
    group-specific  top 10 by both in the group, not shared, and an FDR-significant
                    (q < .05) PR ratio against the reference; for the reference
                    group, against a group where the item is not top 10 by both
    rare exposure   weighted prevalence under 3% in the group (never called
                    group-specific in the text)
    top 10 only     top 10 by both, with no difference shown

Usage (project root, after b09c_check.py):
    .venv/bin/python src/build/b09d_classify.py
Writes reports/build/group_factors_table.csv
"""

from __future__ import annotations

import sys

import pandas as pd
from ml_common import BUILD, PROJECT_ROOT

Q_LEVEL = 0.05
FAMILIES = {
    "race": (["white", "black", "hispanic", "other"], "white"),
    "sex": (["sex_F", "sex_M"], "sex_F"),
}
IN_RANKS = BUILD / "group_factor_ranks.csv"
IN_POOLED = BUILD / "group_factors_pooled.csv"
ITEM_MAP = PROJECT_ROOT / "data" / "item_map.csv"
OUT_FILE = BUILD / "group_factors_table.csv"


def contrast_name(group: str, ref: str) -> str:
    """The b09b contrast label for a group against its reference."""
    return "M vs F" if group == "sex_M" else f"{group} vs {ref}"


def significant(contrasts: pd.DataFrame, item: str, name: str) -> bool:
    """True when the item's contrast exists and its BH q is below ``Q_LEVEL``."""
    row = contrasts[(contrasts["item"] == item) & (contrasts["group"] == name)]
    return bool(len(row) and row["q_bh"].iloc[0] < Q_LEVEL)


def status(ranks: pd.DataFrame, contrasts: pd.DataFrame, group: str, item: str) -> str:
    """Shared, group-specific or ranked label for one item in one group."""
    family = next(f for f, (groups, _) in FAMILIES.items() if group in groups)
    groups, ref = FAMILIES[family]
    top = ranks.set_index(["group", "feature"])["top_both"]
    rare = ranks.set_index(["group", "feature"])["rare"]
    if not top[(group, item)]:
        return ""
    if all(top[(g, item)] for g in groups):
        return "shared"
    if rare[(group, item)]:
        return "rare exposure"
    if group != ref:
        differs = significant(contrasts, item, contrast_name(group, ref))
    else:
        differs = any(
            not top[(g, item)] and significant(contrasts, item, contrast_name(g, ref))
            for g in groups
            if g != ref
        )
    return "group-specific" if differs else "top 10 only"


def main() -> int:
    """Join the three routes, label each item, and write the table rows."""
    try:
        ranks = pd.read_csv(IN_RANKS)
        pooled = pd.read_csv(IN_POOLED)
        labels = pd.read_csv(ITEM_MAP).set_index("item")["label_2025"]
        within = pooled[pooled["quantity"] == "within"][
            ["item", "group", "ratio", "ratio_lo", "ratio_hi"]
        ].rename(columns={"item": "feature"})
        contrasts = pooled[pooled["quantity"] == "contrast"]
        rows = ranks[ranks["top_shap"] | ranks["top_perm"]].merge(
            within, on=["group", "feature"], how="left"
        )
        rows["label"] = rows["feature"].map(labels)
        rows["status"] = [
            status(ranks, contrasts, g, f)
            for g, f in zip(rows["group"], rows["feature"], strict=True)
        ]
        ref = {g: r for groups, r in FAMILIES.values() for g in groups}
        c = contrasts.set_index(["item", "group"])
        for col in ("ratio", "ratio_lo", "ratio_hi", "q_bh"):
            rows[f"contrast_{col}"] = [
                c[col].get((f, contrast_name(g, ref[g])))
                if g != ref[g]
                else float("nan")
                for g, f in zip(rows["group"], rows["feature"], strict=True)
            ]
        rows.sort_values(["group", "shap_rank"]).to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    labelled = rows[rows["status"] != ""]
    print(
        labelled[["group", "feature", "shap_rank", "perm_rank", "status"]].to_string(
            index=False
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
