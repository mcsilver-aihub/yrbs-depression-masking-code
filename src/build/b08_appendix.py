"""Appendix A tables A2-A10 and Figure A2, formatted for the reader.

Each function turns one build output into the table a reader sees: plain-
language labels instead of internal codes, ratios to 2 decimals and
probabilities to 3 (AMA 11th), and one row per item rather than long format.
Table A11 is built in b08_tables_figures.py. Figure A1 is the assumed
causal structure (B0 is the total association). Figure A2 is the
calibration plot (TRIPOD+AI): weighted mean observed vs predicted risk in
survey-weighted deciles of recalibrated predicted risk, averaged over the 20
imputations (b07_ml calib_pred / calib_obs).

Imported by b08_tables_figures.py; not run on its own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD = PROJECT_ROOT / "reports" / "build"
ITEM_MAP = PROJECT_ROOT / "data" / "item_map.csv"
MODEL_LABELS = {
    "crude": "Crude",
    "B0": "B0 (demographics and survey year)",
    "B": "B (B0 + behavioral correlates)",
    "A": "A (B + ideation and planning)",
    "C": "C (outcome: ideation)",
    "A0": "A0 (B0 + ideation and planning)",
}
GROUPS = {
    "overall": "Overall",
    "white": "White",
    "black": "Black",
    "hispanic": "Hispanic",
    "other": "Other race",
    "race7_AI/AN": "American Indian/Alaska Native",
    "sex_F": "Female",
    "sex_M": "Male",
    "race": "Across race groups",
    "black vs white": "Black vs White",
    "hispanic vs white": "Hispanic vs White",
    "other vs white": "Other vs White",
    "M vs F": "Male vs Female",
}
DESIGNS = {"heldout": "Held-out PSUs", "temporal": "Temporal (2025)"}
ANALYSES = {
    "missing_excluded": "Students missing sex or race/ethnicity excluded",
    "sexid_2021_2025": "2021-2025, with and without sexual identity",
    "drop_2025_race": "Race-specific estimates without the 2025 cycle",
    "lowmiss_B": "Model B with items under 20% missing only",
    "complete_case_B": "Complete-case Model B",
}
ML_METRICS = {
    "auc": "AUC",
    "cv_auc_mean": "Cross-validated AUC, mean",
    "cv_auc_sd": "Cross-validated AUC, SD",
    "brier": "Brier score",
    "calibration_slope": "Calibration slope",
    "citl": "Calibration-in-the-large",
}
STATUS = {
    "included": "Included",
    "included: partial-cycle exception (stability-selected)": (
        "Included: not asked in every cycle, selected and supported"
    ),
    "excluded: high missingness": "Excluded: more than 50% missing",
    "excluded: no 2025 code": "Excluded: no 2025 equivalent",
    "excluded: partial-cycle, not stability-selected": (
        "Excluded: not asked in every cycle, not selected"
    ),
    "excluded: partial-cycle, not supported in observed cycles": (
        "Excluded: not asked in every cycle, not supported"
    ),
}
ROLE_STATUS = {"exposure": "Exposure (depression)", "outcome": "Suicide item"}
FEATURE_EXTRAS = {
    "grade": "Grade",
    "age": "Age",
    "race_black": "Race: Black",
    "race_hispanic": "Race: Hispanic",
    "race_other": "Race: other",
    "race_Missing": "Race: missing",
    "sex_M": "Sex: male",
    "sex_Missing": "Sex: missing",
}
PCT = 100
COLOR_HELDOUT, COLOR_TEMPORAL = "#2a78d6", "#eb6834"  # validated pair (Figure 2)
MUTED = "#6b6a64"
INK = "#1f1f1e"
NODE_FILL, EXPOSURE_FILL, MEDIATOR_FILL = "#f4f3ef", "#e7f1fb", "#f9ece7"


def ci3(est: float, lo: float, hi: float) -> str:
    """Probability-scale estimate with 95% CI, 3 decimals."""
    est, lo, hi = (round(v, 3) + 0 for v in (est, lo, hi))  # + 0 drops "-0.000"
    if pd.isna(lo):
        return f"{est:.3f}"
    sep = " to " if lo < 0 else "-"  # AMA: "to" when a bound is negative
    return f"{est:.3f} ({lo:.3f}{sep}{hi:.3f})"


def item_labels() -> dict[str, str]:
    """Item code -> CDC question label, plus labels for non-item features."""
    m = pd.read_csv(ITEM_MAP)
    return dict(zip(m["item"], m["label_2025"].fillna(m["item"]), strict=True)) | (
        FEATURE_EXTRAS
    )


def a2_odds_ratios(reg: pd.DataFrame, ratio: Callable) -> pd.DataFrame:
    """Table A2: depression odds ratios for every model and group."""
    t = reg[(reg["scale"] == "OR") & (reg["quantity"] == "depression")]
    return pd.DataFrame(
        {
            "Model": t["model"].map(MODEL_LABELS),
            "Group": t["group"].map(GROUPS),
            "Depression OR (95% CI)": [
                ratio(*v) for v in t[["ratio", "ratio_lo", "ratio_hi"]].to_numpy()
            ],
            "Fraction of missing information": t["fmi"].map(lambda v: f"{v:.2f}"),
        }
    )


def a3_interactions(
    reg: pd.DataFrame, ratio: Callable, p_value: Callable
) -> pd.DataFrame:
    """Table A3: depression x group PR ratios (Holm) and the RERI."""
    t = reg[reg["quantity"].isin(["interaction", "RERI"])]
    est = [
        f"{e:.2f} ({lo:.2f} to {hi:.2f})"
        if q == "RERI"
        else ratio(math.exp(e), math.exp(lo), math.exp(hi))
        for q, e, lo, hi in t[["quantity", "est", "lo", "hi"]].to_numpy()
    ]
    return pd.DataFrame(
        {
            "Scale": t["scale"],
            "Model": t["model"].map(MODEL_LABELS),
            "Contrast": t["group"].map(GROUPS),
            "Measure": t["quantity"].map(
                {"interaction": "Ratio of depression PRs", "RERI": "RERI"}
            ),
            "Estimate (95% CI)": est,
            "P": t["p"].map(p_value),
            "Holm P": t["p_holm"].map(lambda v: "" if pd.isna(v) else p_value(v)),
        }
    )


def a4_sensitivity(ratio: Callable) -> pd.DataFrame:
    """Table A4: depression PRs under each sensitivity analysis."""
    t = pd.read_csv(BUILD / "sensitivity_pooled.csv")
    return pd.DataFrame(
        {
            "Analysis": t["analysis"].map(ANALYSES),
            "Model": t["model"].map(MODEL_LABELS),
            "Group or variant": t["group"].map(lambda g: GROUPS.get(g, g)),
            "Depression PR (95% CI)": [
                ratio(*v) for v in t[["pr", "pr_lo", "pr_hi"]].to_numpy()
            ],
        }
    )


def a5_items() -> pd.DataFrame:
    """Table A5: all 77 harmonized items with their status."""
    m = pd.read_csv(ITEM_MAP)
    f = pd.read_csv(BUILD / "final_items_checked.csv").set_index("item")
    rows = []
    for r in m.itertuples():
        known = r.item in f.index
        rows.append(
            {
                "Item": r.label_2025 if pd.notna(r.label_2025) else r.item,
                "Code": r.item,
                "Domain": r.domain,
                "Status": STATUS[f.loc[r.item, "final_status"]]
                if known
                else ROLE_STATUS.get(r.role, r.role),
                "Missing, %": f"{PCT * f.loc[r.item, 'missing_share']:.1f}"
                if known and pd.notna(f.loc[r.item, "missing_share"])
                else "",
                "Cycles not asked": f.loc[r.item, "unfielded_cycles"]
                if known and pd.notna(f.loc[r.item, "unfielded_cycles"])
                else "",
                "LASSO selection, max %": f"{f.loc[r.item, 'max_lasso_pct']:.0f}"
                if known and pd.notna(f.loc[r.item, "max_lasso_pct"])
                else "",
            }
        )
    return pd.DataFrame(rows)


def a6_validation(ml: pd.DataFrame) -> pd.DataFrame:
    """Table A6: discrimination and calibration by model and design."""
    t = ml[ml["metric"].isin(ML_METRICS) & (ml["group"] == "overall")]
    return pd.DataFrame(
        {
            "Model": t["model"].map(MODEL_LABELS),
            "Design": t["design"].map(DESIGNS),
            "Measure": t["metric"].map(ML_METRICS),
            "Estimate (95% CI)": [ci3(*v) for v in t[["est", "lo", "hi"]].to_numpy()],
            "Range over imputations": [
                f"{a + 0:.3f}{' to ' if a < 0 else '-'}{b + 0:.3f}"
                for a, b in t[["min_imp", "max_imp"]].round(3).to_numpy()
            ],
        }
    )


def a7_operating_points(ml: pd.DataFrame) -> pd.DataFrame:
    """Table A7: held-out operating points, one row per model and point."""
    t = ml[(ml["design"] == "heldout") & ml["group"].str.contains("%")]
    wide = t.pivot_table(index=["model", "group"], columns="metric", values="est")
    wide = wide.sort_values(["model", "threshold"])
    return pd.DataFrame(
        {
            "Model": [MODEL_LABELS[m] for m, _ in wide.index],
            "Operating point (chosen in training data)": [g for _, g in wide.index],
            "Cut-off, recalibrated risk %": (PCT * wide["threshold"]).round(1).values,
            "Sensitivity, %": (PCT * wide["sensitivity"]).round(1).values,
            "Specificity, %": (PCT * wide["specificity"]).round(1).values,
            "PPV, %": (PCT * wide["ppv"]).round(1).values,
            "NPV, %": (PCT * wide["npv"]).round(1).values,
            "Flagged, %": (PCT * wide["flagged"]).round(1).values,
        }
    )


def fair_cell(
    t: pd.DataFrame, model: str, group: str, metric: str, percent: bool = False
) -> str:
    """One fairness cell: estimate with CI when it has one, as % or 3 decimals."""
    r = t.loc[(model, group, metric)]
    k = PCT if percent else 1
    if pd.isna(r["lo"]):
        return f"{k * r['est']:.1f}" if percent else f"{r['est']:.2f}"
    if percent:
        return f"{k * r['est']:.1f} ({k * r['lo']:.1f}-{k * r['hi']:.1f})"
    return ci3(r["est"], r["lo"], r["hi"])


def a8_fairness(ml: pd.DataFrame) -> pd.DataFrame:
    """Table A8: held-out performance by race at the shared 90%-sensitivity cut-off."""
    t = ml[(ml["design"] == "heldout")].set_index(["model", "group", "metric"])
    rows = []
    for model in ("A", "B", "C"):
        for g in ("white", "black", "hispanic", "other"):
            rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Group": GROUPS[g],
                    "AUC (95% CI)": fair_cell(t, model, g, "auc"),
                    "Sensitivity, % (95% CI)": fair_cell(
                        t, model, g, "sensitivity_at_90sens", True
                    ),
                    "Specificity, % (95% CI)": fair_cell(
                        t, model, g, "specificity_at_90sens", True
                    ),
                    "PPV, %": fair_cell(t, model, g, "ppv_at_90sens", True),
                    "NPV, %": fair_cell(t, model, g, "npv_at_90sens", True),
                    "Calibration-in-the-large (95% CI)": fair_cell(t, model, g, "citl"),
                    "Calibration slope": fair_cell(t, model, g, "calibration_slope"),
                }
            )
        eod = t.loc[(model, "race", "equalized_odds_difference")]
        rows.append(
            {
                "Model": MODEL_LABELS[model],
                "Group": "Equalized-odds difference across groups (95% CI)",
                "AUC (95% CI)": ci3(eod["est"], eod["lo"], eod["hi"]),
            }
        )
    return pd.DataFrame(rows).fillna("")


def a9_shap(shap: pd.DataFrame) -> pd.DataFrame:
    """Table A9: top 10 features by mean absolute SHAP, overall, per model."""
    labels = item_labels()
    t = shap[(shap["group"] == "overall") & (shap["rank"] <= 10)]
    t = t.sort_values(["model", "rank"])
    return pd.DataFrame(
        {
            "Model": t["model"].map(MODEL_LABELS),
            "Rank": t["rank"].astype(int),
            "Feature": t["feature"].map(lambda f: labels.get(f, f)),
            "Mean absolute SHAP (95% CI)": [
                ci3(*v) for v in t[["mean", "lo", "hi"]].to_numpy()
            ],
            "Rank range over imputations": [
                f"{int(a)}-{int(b)}"
                for a, b in t[["rank_min_imp", "rank_max_imp"]].to_numpy()
            ],
        }
    )


def a10_hyperparameters() -> pd.DataFrame:
    """Table A10: tuned XGBoost hyperparameters per model and design."""
    params = json.loads((BUILD / "ml_params.json").read_text())
    rows = []
    for key, v in params.items():
        if not isinstance(v, dict):
            continue
        model, design = key.split("_")
        p = v["params"]
        rows.append(
            {
                "Model": MODEL_LABELS[model],
                "Design": DESIGNS[design],
                "Trees": p["n_estimators"],
                "Max depth": p["max_depth"],
                "Learning rate": f"{p['learning_rate']:.3f}",
                "Subsample": f"{p['subsample']:.2f}",
                "Column sample": f"{p['colsample_bytree']:.2f}",
                "Gamma": f"{p['gamma']:.1e}",
                "Min child weight": p["min_child_weight"],
                "Inner cross-validated AUC": f"{v['inner_cv_auc']:.3f}",
            }
        )
    return pd.DataFrame(rows)


PATHWAY_LABELS = {
    "no_ideation_given_attempt": "No ideation, among attempters",
    "attempt_given_ideation": "Attempt, among students reporting ideation",
    "attempt_given_no_ideation": "Attempt, among students reporting no ideation",
    "attempt_given_neither": "Attempt, among students reporting neither ideation nor depression",
    "attempt_given_dep_no_ideation": "Attempt, among students with depression but no ideation",
    "no_plan_given_attempt": "No plan, among attempters",
    "dep_given_attempt_no_ideation": "Depression, among attempters reporting no ideation",
}
PATHWAY_GROUPS = {
    "overall": "Overall",
    "white": "White",
    "black": "Black",
    "hispanic": "Hispanic",
    "other": "Other race",
    "aian": "AI/AN",
    "female": "Female",
    "male": "Male",
}
CONTRAST_LABELS = {
    "black vs white": "Black vs White",
    "hispanic vs white": "Hispanic vs White",
    "other vs white": "Other race vs White",
    "M vs F": "Male vs female",
}
SKIP_BOUND_SCENARIOS = "delta_"
FEW_EVENTS_FLAG = " b"


def a12_pathways(pct: Callable) -> pd.DataFrame:
    """Table A12: screening-pathway percentages by group, weighted, 95% CI."""
    prev = pd.read_csv(BUILD / "pathways_prevalence.csv")
    rows = []
    for qn, label in PATHWAY_LABELS.items():
        q = prev[prev["quantity"] == qn].set_index("group")
        row = {"Quantity, weighted % (95% CI)": label}
        for g, glabel in PATHWAY_GROUPS.items():
            r = q.loc[g]
            flag = FEW_EVENTS_FLAG if bool(r["few_events"]) else ""
            row[glabel] = pct(r["pct"], r["pct_lo"], r["pct_hi"]) + flag
        rows.append(row)
    return pd.DataFrame(rows)


def a13_pathway_robustness(ratio: Callable, p_value: Callable) -> pd.DataFrame:
    """Table A13: each group contrast and its robustness versions."""
    base = pd.read_csv(BUILD / "pathways_contrasts.csv")
    adjusted = pd.read_csv(BUILD / "robust_adjusted_contrasts.csv")
    excluded = pd.read_csv(BUILD / "robust_excluded_contrasts.csv")
    excluded = excluded[excluded["cut"] == excluded["cut"].max()]
    bounds = pd.read_csv(BUILD / "attempt_skip_bounds.csv")
    bounds = bounds[bounds["scenario"].str.startswith(SKIP_BOUND_SCENARIOS)]

    def cell(frame: pd.DataFrame, qn: str, contrast: str) -> str:
        r = frame[(frame["quantity"] == qn) & (frame["contrast"] == contrast)].iloc[0]
        return f"{ratio(r['pr'], r['pr_lo'], r['pr_hi'])}; {p_value(r['p_holm'])}"

    rows = []
    for qn, label in PATHWAY_LABELS.items():
        for contrast, clabel in CONTRAST_LABELS.items():
            b = bounds[(bounds["quantity"] == qn) & (bounds["contrast"] == contrast)]
            rows.append(
                {
                    "Quantity": label,
                    "Contrast": clabel,
                    "PR (95% CI); Holm P": cell(base, qn, contrast),
                    "Adjusted PR (95% CI); Holm P": cell(adjusted, qn, contrast),
                    "Implausible responders excluded, PR (95% CI); Holm P": cell(
                        excluded, qn, contrast
                    ),
                    "Skipped attempt item imputed, PR range (lowest lower to highest upper limit)": (
                        f"{b['pr'].min():.2f}-{b['pr'].max():.2f} "
                        f"({b['pr_lo'].min():.2f}-{b['pr_hi'].max():.2f})"
                        if len(b)
                        else ""
                    ),
                }
            )
    return pd.DataFrame(rows)


def figure_a2(ml: pd.DataFrame, save: Callable) -> None:
    """Figure A2: calibration, observed vs predicted risk by decile, per model."""
    t = ml[ml["metric"].isin(["calib_pred", "calib_obs"])].copy()
    t = t[t["group"].str.startswith("overall:")]
    wide = t.pivot_table(
        index=["model", "design", "group"], columns="metric", values="est"
    ).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharey=False)
    for ax, model in zip(axes, ("A", "B", "C"), strict=True):
        m = wide[wide["model"] == model]
        top = PCT * float(max(m["calib_pred"].max(), m["calib_obs"].max())) * 1.05
        ax.plot([0, top], [0, top], color=MUTED, lw=0.8, ls="--")
        for design, color, marker in (
            ("heldout", COLOR_HELDOUT, "o"),
            ("temporal", COLOR_TEMPORAL, "s"),
        ):
            d = m[m["design"] == design].sort_values("calib_pred")
            ax.plot(
                PCT * d["calib_pred"],
                PCT * d["calib_obs"],
                color=color,
                lw=1.5,
                marker=marker,
                ms=5,
                mec="white",
                mew=0.8,
                label=DESIGNS[design] if model == "A" else None,
            )
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_title(f"Model {model}", fontsize=8)
        ax.set_xlabel("Predicted risk, %", fontsize=7)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Observed risk, %", fontsize=7)
    fig.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.subplots_adjust(top=0.82, wspace=0.35)
    save(fig, "Figure_A2_calibration")


def box(
    ax: plt.Axes, x: float, y: float, text: str, fill: str, w: float = 0.17
) -> None:
    """A labelled DAG node centred at (x, y) in axes coordinates."""
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.5,
        bbox={
            "boxstyle": "round,pad=0.5",
            "fc": fill,
            "ec": INK,
            "lw": 1.0,
        },
        wrap=True,
    )


def arrow(
    ax: plt.Axes, start: tuple, end: tuple, color: str, style: str = "-", rad: float = 0
) -> None:
    """A DAG edge from ``start`` to ``end`` (axes coordinates)."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 1.2,
            "ls": style,
            "shrinkA": 30,
            "shrinkB": 30,
            "connectionstyle": f"arc3,rad={rad}",
        },
    )


def figure_a1(save: Callable) -> None:
    """Figure A1: assumed causal structure and what each model conditions on."""
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.09, 1)  # the arc's label sits just above the bottom edge
    ax.axis("off")
    row, beh = 0.68, 0.48
    xs = {"dep": 0.1, "ide": 0.37, "pla": 0.63, "att": 0.9}
    box(
        ax,
        0.5,
        0.95,
        "Confounders: sex, race/ethnicity (marker of structural exposure),\n"
        "grade, age, survey year",
        NODE_FILL,
    )
    box(ax, xs["dep"], row, "Depression\n(exposure)", EXPOSURE_FILL)
    box(ax, xs["ide"], row, "Ideation", MEDIATOR_FILL)
    box(ax, xs["pla"], row, "Planning", MEDIATOR_FILL)
    box(ax, xs["att"], row, "Attempt\n(outcome)", EXPOSURE_FILL)
    box(
        ax,
        0.5,
        beh,
        "Behavioral correlates (violence, substance use, ...),\n"
        "some plausibly downstream of depression",
        NODE_FILL,
    )
    for a, b in (("dep", "ide"), ("ide", "pla"), ("pla", "att")):
        arrow(ax, (xs[a], row), (xs[b], row), INK)
    arrow(ax, (0.5, 0.92), (xs["dep"], row), MUTED, "--")
    arrow(ax, (0.5, 0.92), (xs["att"], row), MUTED, "--")
    arrow(ax, (xs["dep"], row), (0.3, beh), MUTED)
    arrow(ax, (0.7, beh), (xs["att"], row), MUTED)
    arrow(ax, (xs["dep"], row), (xs["att"], row), COLOR_HELDOUT, (0, (5, 3)), 0.75)
    ax.text(
        0.5,
        0.12,
        "direct path (the only path left open in Model A)",
        ha="center",
        fontsize=7,
        color=COLOR_HELDOUT,
    )
    fig.text(
        0.5,
        0.005,
        "Model B0 adjusts for the confounders (total association). Model B also "
        "adjusts for the behavioral correlates.\nModel A also conditions on ideation "
        "and planning, leaving only the direct path.",
        ha="center",
        fontsize=7,
        color=INK,
    )
    save(fig, "Figure_A1_dag")
