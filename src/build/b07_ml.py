"""Build step 7b: fit and score every model on all 20 imputations.

Per imputation and model, with the b07_tune parameters:
    held-out  : 5-fold SurveyFold on the training PSUs gives the CV AUCs and the
                out-of-fold predictions; Platt recalibration is fitted on those;
                the model refit on all training PSUs scores the test PSUs.
                Metrics, survey-weighted: AUC (cluster-bootstrap SE), Brier,
                calibration slope and calibration-in-the-large after recalibration.
    operating points: 90% sensitivity, 80/95/99% specificity cut-offs
                chosen on recalibrated out-of-fold predictions, scored on test.
    fairness: at the 90%-sensitivity cut-off, per race group sensitivity,
                specificity, PPV, NPV, calibration-in-the-large and slope; the
                weighted equalized-odds difference across the four race groups;
                per-race AUC; cluster-bootstrap SEs.
    calibration plot: weighted mean predicted and observed risk in
                survey-weighted deciles of recalibrated risk (quintiles per race
                group), as metrics calib_pred / calib_obs with group "g:binNN".
    SHAP: survey-weighted mean |SHAP| on the test PSUs,
                overall and per race and sex group, each with a cluster-bootstrap SE.
    permutation (Model B held-out only): per race and sex group, the drop
                in survey-weighted AUC when one feature is permuted within that
                group's test rows (sklearn permutation_importance).
    temporal  : train 2013-2023 (temporal parameters), test 2025, same metrics.
Rubin pooling across imputations happens in b07_pool.py.

Usage (project root, after b07_tune.py):
    .venv/bin/python src/build/b07_ml.py [--imputations 20]
Writes reports/build/ml_metrics_per_imputation.csv, ml_shap_per_imputation.csv,
ml_permutation_per_imputation.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from ml_common import (
    BUILD,
    FIXED,
    MODELS,
    N_FOLDS,
    N_IMP,
    SEED,
    TEST_YEAR_TEMPORAL,
    TRAIN_YEARS_TEMPORAL,
    apply_platt,
    design_arrays,
    features,
    fit_platt,
    included_items,
    load_imputation,
    outer_split,
)
from research_pipeline.feature_selection import survey_weighted_shap_importance
from research_pipeline.survey_cv import (
    SurveyFold,
    cluster_bootstrap_ci,
    collapse_singleton_strata,
    weighted_auc,
    weighted_equalized_odds_difference,
    weighted_mean,
    weighted_sensitivity,
    weighted_specificity,
)
from sklearn.inspection import permutation_importance

N_BOOT = 1000
N_SHAP_BOOT = 200
N_PERM_REPEATS = 5
CAL_BINS, CAL_BINS_GROUP = 10, 5  # calibration plot bins: overall, per race group
PERMUTATION_MODEL = "B"  # secondary factors come from the unmasked model
WORKERS = 4
THREADS_PER_WORKER = 3
RACE_GROUPS = ["white", "black", "hispanic", "other"]
SEX_GROUPS = ["F", "M"]
FAIRNESS_POINT = ("sensitivity", 0.90)
OPERATING_POINTS = [
    ("sensitivity", 0.90),
    ("specificity", 0.80),
    ("specificity", 0.95),
    ("specificity", 0.99),
]
PARAMS_FILE = BUILD / "ml_params.json"
OUT_METRICS = BUILD / "ml_metrics_per_imputation.csv"
OUT_SHAP = BUILD / "ml_shap_per_imputation.csv"
OUT_PERM = BUILD / "ml_permutation_per_imputation.csv"


def threshold_for(
    p: np.ndarray, y: np.ndarray, w: np.ndarray, kind: str, target: float
) -> float:
    """Weighted-quantile cut-off meeting a sensitivity or specificity target."""
    mask, q = (y == 1, 1 - target) if kind == "sensitivity" else (y == 0, target)
    return float(np.quantile(p[mask], q, weights=w[mask], method="inverted_cdf"))


def slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Calibration slope: coefficient of logit(p) in a weighted logistic model."""
    return float(fit_platt(p, y, w)[1])


def boot_se(
    stat, idx: np.ndarray, strata: np.ndarray, clusters: np.ndarray, k: int
) -> tuple[float, float]:
    """Point estimate and cluster-bootstrap SE of ``stat`` over rows ``idx``."""
    year = np.array(
        [label.split("_")[0] for label in strata[idx]]
    )  # strata_y = year_stratum
    s = collapse_singleton_strata(strata[idx], clusters[idx], group_by=year)
    r = cluster_bootstrap_ci(
        lambda j: stat(idx[j]),
        clusters=clusters[idx],
        strata=s,
        n_boot=N_BOOT,
        random_state=SEED + k,
    )
    return float(r.estimate), float(r.standard_error)


def oof_and_cv(
    params: dict, x, y, w, strata, clusters
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions and per-fold weighted AUC on a training set."""
    oof = np.empty(len(y))
    aucs = []
    for tr, va in SurveyFold(
        n_splits=N_FOLDS, strata=strata, clusters=clusters, random_state=SEED
    ).split(x):
        clf = xgb.XGBClassifier(**params, **FIXED | {"n_jobs": THREADS_PER_WORKER})
        clf.fit(x[tr], y[tr], sample_weight=w[tr])
        oof[va] = clf.predict_proba(x[va])[:, 1]
        aucs.append(weighted_auc(y[va], oof[va], w[va]))
    return oof, aucs


def score_design(
    k, model, design, params, d, x, y, names, train, test
) -> tuple[list[dict], list[dict], list[dict]]:
    """All metrics for one imputation, model and validation design."""
    w, strata, clusters = design_arrays(d)
    oof, cv_aucs = oof_and_cv(
        params, x[train], y[train], w[train], strata[train], clusters[train]
    )
    coef = fit_platt(oof, y[train], w[train])
    oof_cal = apply_platt(coef, oof)
    clf = xgb.XGBClassifier(**params, **FIXED | {"n_jobs": THREADS_PER_WORKER}).fit(
        x[train], y[train], sample_weight=w[train]
    )
    p = np.zeros(len(y))
    p[test] = apply_platt(coef, clf.predict_proba(x[test])[:, 1])
    base = {"imp": k, "model": model, "design": design}
    rows = []

    def add(metric: str, group: str, est: float, se: float = np.nan) -> None:
        rows.append(base | {"metric": metric, "group": group, "est": est, "se": se})

    auc, se = boot_se(
        lambda i: weighted_auc(y[i], p[i], w[i]), test, strata, clusters, k
    )
    add("auc", "overall", auc, se)
    add("cv_auc_mean", "overall", float(np.mean(cv_aucs)))
    add("cv_auc_sd", "overall", float(np.std(cv_aucs, ddof=1)))
    add("brier", "overall", float(weighted_mean((p[test] - y[test]) ** 2, w[test])))
    add("calibration_slope", "overall", slope(y[test], p[test], w[test]))
    add("citl", "overall", float(np.average(p[test] - y[test], weights=w[test])))
    for kind, target in OPERATING_POINTS:
        thr = threshold_for(oof_cal, y[train], w[train], kind, target)
        flag = (p >= thr).astype(int)
        label = f"{target:.0%} {kind}"
        add("threshold", label, thr)
        add("sensitivity", label, weighted_sensitivity(y[test], flag[test], w[test]))
        add("specificity", label, weighted_specificity(y[test], flag[test], w[test]))
        pos, neg = test[flag[test] == 1], test[flag[test] == 0]
        add("ppv", label, float(weighted_mean(y[pos], w[pos])))
        add("npv", label, float(weighted_mean(1 - y[neg], w[neg])))
        add("flagged", label, float(weighted_mean(flag[test], w[test])))
    thr = threshold_for(oof_cal, y[train], w[train], *FAIRNESS_POINT)
    flag = (p >= thr).astype(int)
    race = d["race"].to_numpy()
    for g in RACE_GROUPS:
        gi = test[race[test] == g]
        for metric, fn in (
            ("auc", lambda i: weighted_auc(y[i], p[i], w[i])),
            (
                "sensitivity_at_90sens",
                lambda i: weighted_sensitivity(y[i], flag[i], w[i]),
            ),
            (
                "specificity_at_90sens",
                lambda i: weighted_specificity(y[i], flag[i], w[i]),
            ),
            ("citl", lambda i: float(np.average(p[i] - y[i], weights=w[i]))),
        ):
            est, se = boot_se(fn, gi, strata, clusters, k)
            add(metric, g, est, se)
        pos, neg = gi[flag[gi] == 1], gi[flag[gi] == 0]
        add("ppv_at_90sens", g, float(weighted_mean(y[pos], w[pos])))
        add("npv_at_90sens", g, float(weighted_mean(1 - y[neg], w[neg])))
        add("calibration_slope", g, slope(y[gi], p[gi], w[gi]))
    known = test[np.isin(race[test], RACE_GROUPS)]
    est, se = boot_se(
        lambda i: weighted_equalized_odds_difference(y[i], flag[i], race[i], w[i]),
        known,
        strata,
        clusters,
        k,
    )
    add("equalized_odds_difference", "race", est, se)
    for g, gi in [("overall", test)] + [
        (g, test[race[test] == g]) for g in RACE_GROUPS
    ]:
        for b, (pred, obs) in enumerate(calibration_bins(p[gi], y[gi], w[gi], g), 1):
            add("calib_pred", f"{g}:bin{b:02d}", pred)
            add("calib_obs", f"{g}:bin{b:02d}", obs)
    shaps = shap_rows(base, clf, x, test, names, d, w, strata, clusters)
    perms = (
        permutation_rows(base, clf, x, y, test, names, d, w)
        if model == PERMUTATION_MODEL and design == "heldout"
        else []
    )
    return rows, shaps, perms


def calibration_bins(
    p: np.ndarray, y: np.ndarray, w: np.ndarray, group: str
) -> list[tuple[float, float]]:
    """Weighted mean predicted and observed risk in survey-weighted quantile bins
    of recalibrated predicted risk (deciles overall, quintiles within a group)."""
    n_bins = CAL_BINS if group == "overall" else CAL_BINS_GROUP
    edges = np.quantile(
        p, np.linspace(0, 1, n_bins + 1)[1:-1], weights=w, method="inverted_cdf"
    )
    which = np.searchsorted(edges, p, side="right")
    return [
        (
            float(np.average(p[which == b], weights=w[which == b])),
            float(np.average(y[which == b], weights=w[which == b])),
        )
        for b in range(n_bins)
    ]


def group_masks(d: pd.DataFrame, test: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks over the test rows for each race and sex group."""
    masks = {g: d["race"].to_numpy()[test] == g for g in RACE_GROUPS}
    return masks | {f"sex_{g}": d["sex"].to_numpy()[test] == g for g in SEX_GROUPS}


def weighted_shap(values, names, w, strata, clusters, seed) -> pd.DataFrame:
    """Survey-weighted mean |SHAP| with cluster-bootstrap SE (singleton strata
    merged within survey year), indexed by feature."""
    year = np.array([label.split("_")[0] for label in strata])
    collapsed = collapse_singleton_strata(strata, clusters, group_by=year)
    return survey_weighted_shap_importance(
        values,
        names,
        w,
        clusters,
        strata=collapsed,
        n_boot=N_SHAP_BOOT,
        random_state=seed,
    ).set_index("Feature")


def permutation_rows(base, clf, x, y, test, names, d, w) -> list[dict]:
    """Per group, mean drop in survey-weighted AUC when each feature is permuted
    within that group's test rows (route 2)."""
    rows = []
    for g, m in group_masks(d, test).items():
        gi = test[m]
        r = permutation_importance(
            clf,
            x[gi],
            y[gi],
            scoring="roc_auc",
            n_repeats=N_PERM_REPEATS,
            random_state=SEED + base["imp"],
            sample_weight=w[gi],
        )
        for j, name in enumerate(names):
            rows.append(
                base
                | {
                    "group": g,
                    "feature": name,
                    "auc_drop": float(r.importances_mean[j]),
                    "auc_drop_sd": float(r.importances_std[j]),
                }
            )
    return rows


def shap_rows(base, clf, x, test, names, d, w, strata, clusters) -> list[dict]:
    """Survey-weighted mean |SHAP| on the test PSUs with cluster-bootstrap SE,
    overall and per race and sex group (route 1)."""
    values = shap.TreeExplainer(clf).shap_values(x[test])
    groups = {"overall": np.ones(len(test), dtype=bool)} | group_masks(d, test)
    rows = []
    for g, m in groups.items():
        gi = test[m]
        imp = weighted_shap(
            values[m], names, w[gi], strata[gi], clusters[gi], SEED + base["imp"]
        )
        ranks = imp["SHAP_Value"].rank(ascending=False, method="min")
        for name in names:
            rows.append(
                base
                | {
                    "group": g,
                    "feature": name,
                    "mean_abs_shap": imp.loc[name, "SHAP_Value"],
                    "se": imp.loc[name, "SE"],
                    "rank": int(ranks[name]),
                }
            )
    return rows


def run_imputation(k: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Every model and design for one imputation."""
    params = json.loads(PARAMS_FILE.read_text())
    d = load_imputation(k)
    items = included_items()
    train, test = outer_split(d)
    years = d["year"].to_numpy()
    t_train = np.flatnonzero(np.isin(years, TRAIN_YEARS_TEMPORAL))
    t_test = np.flatnonzero(years == TEST_YEAR_TEMPORAL)
    metrics, shaps, perms = [], [], []
    for model in MODELS:
        x, y, names = features(d, model, items)
        for design, tr, te in (("heldout", train, test), ("temporal", t_train, t_test)):
            m, s, pm = score_design(
                k,
                model,
                design,
                params[f"{model}_{design}"]["params"],
                d,
                x,
                y,
                names,
                tr,
                te,
            )
            metrics += m
            shaps += s if design == "heldout" else []
            perms += pm
    print(f"imputation {k} done", flush=True)
    return metrics, shaps, perms


def main() -> int:
    """Run all imputations in parallel worker processes and save per-imputation rows."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--imputations", type=int, default=N_IMP)
    args = parser.parse_args()
    try:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(run_imputation, range(1, args.imputations + 1)))
        metrics = pd.DataFrame([r for m, _, _ in results for r in m])
        shaps = pd.DataFrame([r for _, s, _ in results for r in s])
        perms = pd.DataFrame([r for _, _, pm in results for r in pm])
        metrics.to_csv(OUT_METRICS, index=False)
        shaps.to_csv(OUT_SHAP, index=False)
        perms.to_csv(OUT_PERM, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        metrics[
            (metrics["group"] == "overall")
            & (metrics["metric"].isin(["auc", "brier", "calibration_slope"]))
        ]
        .groupby(["model", "design", "metric"])["est"]
        .mean()
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
