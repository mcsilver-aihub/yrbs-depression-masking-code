"""Build step 8c: the five display items and the appendix tables, from build outputs.

Main text (JAH limit 5):
    Table 1  sample characteristics (unweighted n, weighted %, weighted attempt %)
    Table 2  depression PR sequence crude, B0, B, A, C (PR primary, OR secondary)
             and held-out AUC for A, B, C
    Table 3  equity by race and sex: B0 PR, A PR, masking (B0 / A), % of
             attempters with no reported ideation, PR-scale interaction vs White
             (Holm); SHAP rank columns only if the SHAP rebuild confirms the Black
             rank-shift claim (Black's Model A rank strictly lowest, Model B rank 1)
    Figure 1 STROBE participant flow
    Figure 2 forest plot, B0 and A per subgroup (log scale)
Appendix (Table A-n): regression on the OR scale, interactions and RERI,
sensitivity analyses, partial-cycle exception checks, ML validation, operating points,
fairness, SHAP top 10, hyperparameters, candidate items, and group-specific
secondary factors (Table A11).

Number style follows AMA 11th: ratios to 2 decimals, percentages to 1, P to
2 significant digits with a P < .001 floor and no leading zero.

Usage (project root, after steps 5-8b):
    .venv/bin/python src/build/b08_tables_figures.py
Writes reports/build/tables/*.csv, reports/build/tables/display_items.md,
figures/build/Figure_1_STROBE_flow.{png,pdf}, figures/build/Figure_2_forest.{png,pdf},
figures/build/Figure_A1_dag.{png,pdf}, figures/build/Figure_A2_calibration.{png,pdf}
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b08_appendix as apx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD = PROJECT_ROOT / "reports" / "build"
TABLES = BUILD / "tables"
FIGURES = PROJECT_ROOT / "figures" / "build"
DPI = 600
COLOR_B0, COLOR_A = (
    "#2a78d6",
    "#eb6834",
)  # validated pair (dataviz validator, white surface)
INK, MUTED = "#1f1f1e", "#6b6a64"
P_FLOOR = 0.001
MISSING_LEVEL = "Missing"
A0_NOTE = (
    "a Model A0 (B0 + ideation and planning, no behavioral correlates): the full"
    " Model A estimate for AI/AN students did not meet the reliability limit (relative SE of the"
    " log PR over 30%)."
)
AIAN_FLAG = " a"
GROUP_LABELS = {
    "overall": "Overall",
    "white": "White",
    "black": "Black",
    "hispanic": "Hispanic",
    "other": "Other race",
    "race7_AI/AN": "American Indian/Alaska Native",
    "sex_F": "Female",
    "sex_M": "Male",
}
# Short labels for Table 3 (eight columns; keeps it on a portrait page) and Figure 2,
# so the two match; both notes define AI/AN.
SHORT_GROUP_LABELS = {"race7_AI/AN": "AI/AN"}
RACE_ORDER = ["white", "black", "hispanic", "other"]
PATHWAY_GROUP = {  # Table 3 group keys -> pathway group keys
    "overall": "overall",
    "white": "white",
    "black": "black",
    "hispanic": "hispanic",
    "other": "other",
    "race7_AI/AN": "aian",
    "sex_F": "female",
    "sex_M": "male",
}
LEVEL_LABELS = {
    "sex": {"F": "Female", "M": "Male", "Missing": "Missing"},
    "race": {
        "white": "White",
        "black": "Black",
        "hispanic": "Hispanic",
        "other": "Other",
        "Missing": "Missing",
    },
}
VARIABLE_LABELS = {
    "sex": "Sex",
    "race": "Race and ethnicity",
    "aian": "American Indian/Alaska Native (7-level race)",
    "grade": "Grade",
    "age_group": "Age, y",
    "year_f": "Survey year",
    "depression": "Persistent sadness or hopelessness",
    "ideation": "Seriously considered suicide",
    "attempt": "Attempted suicide",
}


def ratio(est: float, lo: float, hi: float) -> str:
    """Ratio with 95% CI, 2 decimals."""
    return f"{est:.2f} ({lo:.2f}-{hi:.2f})"


def pct(est: float, lo: float | None = None, hi: float | None = None) -> str:
    """Percentage, 1 decimal, optional CI."""
    return (
        f"{est:.1f}" if lo is None or pd.isna(lo) else f"{est:.1f} ({lo:.1f}-{hi:.1f})"
    )


def p_value(p: float) -> str:
    """AMA style: P < .001 floor, 2 significant digits, no leading zero."""
    if p < P_FLOOR:
        return "<.001"
    text = f"{p:.2g}" if p < 0.01 else f"{p:.2f}"
    return text.lstrip("0") if text.startswith("0") else text


def table1() -> pd.DataFrame:
    """Sample characteristics."""
    t = pd.read_csv(BUILD / "table1_descriptives.csv")
    rows = []
    for v, g in t.groupby("variable", sort=False):
        if v != "Overall":
            rows.append(
                {
                    "Characteristic": VARIABLE_LABELS.get(v, v),
                    "No.": "",
                    "Weighted % (95% CI)": "",
                    "Attempted suicide, weighted % (95% CI)": "",
                }
            )
        missing_last = g.sort_values(
            "level", key=lambda lev: lev.eq(MISSING_LEVEL), kind="stable"
        )
        for r in missing_last.itertuples():
            if v == "aian" and r.level != "AI/AN (race7)":
                continue
            label = (
                "Overall"
                if v == "Overall"
                else LEVEL_LABELS.get(v, {}).get(r.level, r.level)
            )
            rows.append(
                {
                    "Characteristic": label if v == "Overall" else f"  {label}",
                    "No.": f"{r.n:,}",
                    "Weighted % (95% CI)": "100"
                    if v == "Overall"
                    else pct(r.pct, r.pct_lo, r.pct_hi),
                    "Attempted suicide, weighted % (95% CI)": ""
                    if v == "attempt"  # prevalence within the outcome itself
                    else pct(r.attempt_pct, r.attempt_lo, r.attempt_hi),
                }
            )
    return pd.DataFrame(rows)


def regression() -> pd.DataFrame:
    """Pooled regression table (b05)."""
    return pd.read_csv(BUILD / "regression_pooled.csv")


def lookup(
    reg: pd.DataFrame, scale: str, model: str, group: str, quantity: str = "depression"
) -> pd.Series:
    """One pooled row; raises if absent."""
    hit = reg[
        (reg["scale"] == scale)
        & (reg["model"] == model)
        & (reg["group"] == group)
        & (reg["quantity"] == quantity)
    ]
    if len(hit) != 1:
        raise KeyError(f"{scale} {model} {group} {quantity}: {len(hit)} rows")
    return hit.iloc[0]


def table2(reg: pd.DataFrame, ml: pd.DataFrame) -> pd.DataFrame:
    """Depression PR sequence and held-out discrimination."""
    labels = {
        "crude": "Crude",
        "B0": "B0: demographics and survey year (total association)",
        "B": "B: B0 + behavioral correlates",
        "A": "A: B + ideation and planning",
        "C": "C: outcome ideation; B0 + behavioral correlates",
    }
    rows = []
    for m, label in labels.items():
        pr, orr = lookup(reg, "PR", m, "overall"), lookup(reg, "OR", m, "overall")
        auc = ml[
            (ml["model"] == m)
            & (ml["design"] == "heldout")
            & (ml["metric"] == "auc")
            & (ml["group"] == "overall")
        ]
        rows.append(
            {
                "Model": label,
                "Depression PR (95% CI)": ratio(pr.ratio, pr.ratio_lo, pr.ratio_hi),
                "Depression OR (95% CI)": ratio(orr.ratio, orr.ratio_lo, orr.ratio_hi),
                "Held-out AUC (95% CI)": ""
                if auc.empty
                else f"{auc.est.iloc[0]:.3f} ({auc.lo.iloc[0]:.3f}-{auc.hi.iloc[0]:.3f})",
            }
        )
    return pd.DataFrame(rows)


def rank_shift_confirmed(shap: pd.DataFrame) -> bool:
    """True if depression ranks lower in Model A among Black adolescents than in
    every other race group, and first in Model B among Black adolescents."""
    dep = shap[shap["feature"] == "sad_qn26"].set_index(["model", "group"])["rank"]
    a = {g: dep[("A", g)] for g in RACE_ORDER}
    return (
        all(a["black"] > a[g] for g in RACE_ORDER if g != "black")
        and dep[("B", "black")] == 1
    )


def table3(
    reg: pd.DataFrame,
    boot: pd.DataFrame,
    no_id: pd.DataFrame,
    shap: pd.DataFrame,
    paths: pd.DataFrame,
) -> tuple[pd.DataFrame, bool]:
    """Equity by race and sex."""
    boot = boot.set_index("quantity")
    attempt_no_ideation = paths[
        paths["quantity"] == "attempt_given_no_ideation"
    ].set_index("group")
    no_id = no_id.set_index("group")
    confirmed = rank_shift_confirmed(shap)
    dep_rank = shap[shap["feature"] == "sad_qn26"].set_index(["model", "group"])["rank"]
    rows = []
    for g in ["overall", *RACE_ORDER, "race7_AI/AN", "sex_F", "sex_M"]:
        b0 = lookup(reg, "PR", "B0", g)
        a_model = "A0" if g == "race7_AI/AN" else "A"  # full A unreliable for AI/AN
        a = lookup(reg, "PR", a_model, g)
        mask_key = f"log_masking_{g}"
        row = {
            "Group": SHORT_GROUP_LABELS.get(g, GROUP_LABELS[g]),
            "PR, B0 (95% CI)": ratio(b0.ratio, b0.ratio_lo, b0.ratio_hi),
            "PR, A (95% CI)": ratio(a.ratio, a.ratio_lo, a.ratio_hi)
            + (AIAN_FLAG if a_model == "A0" else ""),
            "Masking, B0/A (95% CI)": ratio(
                *boot.loc[mask_key, ["display", "display_lo", "display_hi"]]
            )
            if mask_key in boot.index
            else "n/a",
            "Attempters with no ideation, weighted % (95% CI)": pct(
                *no_id.loc[g, ["no_ideation_pct", "no_ideation_lo", "no_ideation_hi"]]
            ),
            "Attempt among students reporting no ideation, weighted % (95% CI)": pct(
                *attempt_no_ideation.loc[PATHWAY_GROUP[g], ["pct", "pct_lo", "pct_hi"]]
            ),
        }
        contrast = {
            "black": "black vs white",
            "hispanic": "hispanic vs white",
            "other": "other vs white",
            "sex_M": "M vs F",
        }.get(g)
        if contrast:
            it = lookup(reg, "PR", "B0", contrast, "interaction")
            row["Interaction PR ratio, B0 (95% CI); Holm P"] = (
                f"{ratio(it.ratio, it.ratio_lo, it.ratio_hi)}; {p_value(it.p_holm)}"
            )
        else:
            row["Interaction PR ratio, B0 (95% CI); Holm P"] = (
                "Reference" if g in ("white", "sex_F") else ""
            )
        if confirmed:  # no ML subgroup for AI/AN (descriptive only)
            row["SHAP rank, A / B"] = (
                f"{int(dep_rank[('A', g)])} / {int(dep_rank[('B', g)])}"
                if g != "race7_AI/AN"
                else "n/a"
            )
        rows.append(row)
    return pd.DataFrame(rows), confirmed


def figure1() -> None:
    """STROBE flow as stacked boxes with each exclusion beside its arrow."""
    flow = pd.read_csv(BUILD / "strobe_flow.csv")
    kept = flow[flow["excluded"].fillna(1) > 0]
    n = len(kept)
    fig, ax = plt.subplots(figsize=(7, 0.62 * n + 0.4))
    ax.axis("off")
    for i, r in enumerate(kept.itertuples()):
        y = n - i
        label = r.step if i < 2 else ("Analytic sample" if i == n - 1 else "Remaining")
        ax.text(
            0.28,
            y,
            f"{label}\nn = {r.remaining:,}",
            ha="center",
            va="center",
            fontsize=8,
            color=INK,
            weight="bold" if i == n - 1 else "normal",
            bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": INK, "lw": 0.8},
        )
        if i > 0:
            ax.annotate(
                "",
                xy=(0.28, y + 0.3),
                xytext=(0.28, y + 0.7),
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": INK},
            )
        if i >= 2:
            reason = r.step.removeprefix("Excluded: ")
            ax.text(
                0.55,
                y + 0.5,
                f"Excluded, {reason}: {int(r.excluded):,}",
                ha="left",
                va="center",
                fontsize=7.5,
                color=MUTED,
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, n + 0.5)
    save(fig, "Figure_1_STROBE_flow")


def figure2(reg: pd.DataFrame) -> None:
    """Forest plot: depression PR under B0 and A for each subgroup, log scale."""
    groups = ["overall", *RACE_ORDER, "race7_AI/AN", "sex_F", "sex_M"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    offsets = {"B0": 0.15, "A": -0.15}
    for spec, color, marker in (("B0", COLOR_B0, "o"), ("A", COLOR_A, "s")):
        for i, g in enumerate(groups):
            model = "A0" if spec == "A" and g == "race7_AI/AN" else spec
            r = lookup(reg, "PR", model, g)
            y = len(groups) - i + offsets[spec]
            ax.plot(
                [r.ratio_lo, r.ratio_hi],
                [y, y],
                color=color,
                lw=2,
                solid_capstyle="round",
            )
            ax.plot(
                r.ratio,
                y,
                marker=marker,
                ms=8,
                color=color,
                mec="white",
                mew=1,
                label=None
                if i
                else {
                    "B0": "B0: demographics and survey year",
                    "A": "A: + behavioral correlates, ideation and planning",
                }[spec],
            )
    ax.axvline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(
        range(len(groups), 0, -1),
        [
            SHORT_GROUP_LABELS.get(g, GROUP_LABELS[g])
            + (r"$^{\mathrm{a}}$" if g == "race7_AI/AN" else "")
            for g in groups
        ],
        fontsize=8,
    )
    ax.set_xlabel(
        "Prevalence ratio for suicide attempt, depression vs none (log scale)",
        fontsize=8,
    )
    ax.tick_params(colors=INK, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", lw=0.5)
    ax.legend(
        frameon=False,
        fontsize=7.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=1,
    )
    save(fig, "Figure_2_forest")


def save(fig: plt.Figure, name: str) -> None:
    """Write PNG (600 dpi) and PDF."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=DPI)
    plt.close(fig)


def appendix(
    reg: pd.DataFrame, ml: pd.DataFrame, shap: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Appendix tables A2-A13, formatted for the reader (b08_appendix)."""
    return {
        "A2_regression_odds_ratios": apx.a2_odds_ratios(reg, ratio),
        "A3_interactions_reri": apx.a3_interactions(reg, ratio, p_value),
        "A4_sensitivity": apx.a4_sensitivity(ratio),
        "A5_candidate_items": apx.a5_items(),
        "A6_ml_validation": apx.a6_validation(ml),
        "A7_operating_points": apx.a7_operating_points(ml),
        "A8_fairness_by_race": apx.a8_fairness(ml),
        "A9_shap_top10": apx.a9_shap(shap),
        "A10_hyperparameters": apx.a10_hyperparameters(),
        "A11_group_secondary_factors": group_factors_table(),
        "A12_screening_pathways": apx.a12_pathways(pct),
        "A13_pathway_robustness": apx.a13_pathway_robustness(ratio, p_value),
    }


def group_factors_table() -> pd.DataFrame:
    """Table A11: top 10 secondary items by SHAP per group, all three routes."""
    t = pd.read_csv(BUILD / "group_factors_table.csv")
    t = t[t["top_shap"]].copy()
    t["Group"] = t["group"].map(GROUP_LABELS)
    t["SHAP rank (range over imputations)"] = [
        f"{int(r)} ({int(a)}-{int(b)})"
        for r, a, b in t[["shap_rank", "shap_rank_min", "shap_rank_max"]].to_numpy()
    ]
    t["Mean absolute SHAP (95% CI)"] = [
        f"{m:.3f} ({lo:.3f}-{hi:.3f})"
        for m, lo, hi in t[["shap_mean", "shap_lo", "shap_hi"]].to_numpy()
    ]
    t["Permutation rank"] = t["perm_rank"].astype(int)
    t["PR in group (95% CI)"] = [
        ratio(a, b, c) for a, b, c in t[["ratio", "ratio_lo", "ratio_hi"]].to_numpy()
    ]
    t["PR ratio vs reference (95% CI); q"] = [
        "" if pd.isna(a) else f"{ratio(a, b, c)}; {p_value(q)}"
        for a, b, c, q in t[
            [
                "contrast_ratio",
                "contrast_ratio_lo",
                "contrast_ratio_hi",
                "contrast_q_bh",
            ]
        ].to_numpy()
    ]
    t["Weighted prevalence, %"] = (100 * t["prevalence"]).map(lambda v: f"{v:.1f}")
    t["Status"] = t["status"].fillna("")
    return t.rename(columns={"label": "Item"})[
        [
            "Group",
            "Item",
            "SHAP rank (range over imputations)",
            "Mean absolute SHAP (95% CI)",
            "Permutation rank",
            "PR in group (95% CI)",
            "PR ratio vs reference (95% CI); q",
            "Weighted prevalence, %",
            "Status",
        ]
    ]


def np_exp(v: float) -> float:
    """exp() that keeps NaN."""
    return math.exp(v) if pd.notna(v) else float("nan")


def to_markdown(title: str, df: pd.DataFrame) -> str:
    """A table as Markdown under a heading."""
    cells = df.astype(str).replace({"nan": ""})
    head = "| " + " | ".join(cells.columns) + " |"
    rule = "|" + "|".join("---" for _ in cells.columns) + "|"
    body = ["| " + " | ".join(row) + " |" for row in cells.to_numpy()]
    return f"## {title}\n\n" + "\n".join([head, rule, *body]) + "\n"


def main() -> int:
    """Build every display item and appendix table."""
    try:
        TABLES.mkdir(parents=True, exist_ok=True)
        reg, ml = regression(), pd.read_csv(BUILD / "ml_pooled.csv")
        shap = pd.read_csv(BUILD / "ml_shap_pooled.csv")
        boot = pd.read_csv(BUILD / "bootstrap_pooled.csv")
        no_id = pd.read_csv(BUILD / "table3_no_ideation.csv")
        t1, t2 = table1(), table2(reg, ml)
        paths = pd.read_csv(BUILD / "pathways_prevalence.csv")
        t3, confirmed = table3(reg, boot, no_id, shap, paths)
        figure1()
        figure2(reg)
        apx.figure_a1(save)
        apx.figure_a2(ml, save)
        parts = [
            "# Display items (build output; values are weighted unless labeled No.)\n"
        ]
        for name, df in (("Table 1", t1), ("Table 2", t2), ("Table 3", t3)):
            df.to_csv(TABLES / f"{name.replace(' ', '_')}.csv", index=False)
            parts.append(to_markdown(name, df))
        parts.append(f"{A0_NOTE}\n\nFigure 2 uses the same note for the AI/AN row.\n")
        parts.append(
            f"Table 3 SHAP rank columns included: {confirmed} (rank-shift criterion).\n"
        )
        for name, df in appendix(reg, ml, shap).items():
            df.to_csv(TABLES / f"Table_{name}.csv", index=False)
            parts.append(to_markdown(f"Table {name}", df))
        (TABLES / "display_items.md").write_text("\n".join(parts))
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for name, df in (("Table 2", t2), ("Table 3", t3)):
        print(f"\n{name}\n{df.to_string(index=False)}")
    print(f"\nSHAP rank-shift claim confirmed: {confirmed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
