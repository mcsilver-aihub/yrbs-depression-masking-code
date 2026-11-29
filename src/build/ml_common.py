"""Shared pieces of the ML build steps.

Feature matrices, the outer whole-PSU split, recalibration, and the tuning
procedure (search space, inner design-aware CV, fixed XGBoost settings).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from research_pipeline.survey_cv import (
    SurveyFold,
    survey_train_test_split,
    weighted_auc,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "build"))
from design import design_arrays, read_analytic

BUILD = PROJECT_ROOT / "reports" / "build"
# ML uses the outcome-free imputations (b03_impute.R ml), not the inference set.
IMPUTED = "data/imputed/ml/yrbs2025_imputed_m{:02d}.csv"
N_IMP = 20
SEED = 42
TEST_SIZE = 0.2
TRAIN_YEARS_TEMPORAL = (2013, 2015, 2017, 2019, 2021, 2023)
TEST_YEAR_TEMPORAL = 2025
ATTEMPT, IDEATION, PLANNING = (
    "suicideattempt_qn29",
    "thinksuicide_qn27",
    "plansuicide_qn28",
)
# No survey year in ML. Model A adds ideation and planning.
MODELS = {
    "A": (ATTEMPT, [IDEATION, PLANNING]),
    "B": (ATTEMPT, []),
    "C": (IDEATION, []),
}
EXPOSURE = "sad_qn26"
PROB_FLOOR = 1e-6
N_FOLDS = 5
FIXED = {
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": SEED,
}


def suggest(trial: optuna.Trial) -> dict[str, float | int]:
    """Search space of research_pipeline.tuning (0.5.16), minus scale_pos_weight."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-6, 1e-1, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }


def inner_cv_auc(
    params: dict,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray,
) -> float:
    """Mean survey-weighted AUC over SurveyFold folds of the training PSUs."""
    cv = SurveyFold(
        n_splits=N_FOLDS, strata=strata, clusters=clusters, random_state=SEED
    )
    scores = []
    for tr, va in cv.split(x):
        clf = xgb.XGBClassifier(**params, **FIXED)
        clf.fit(x[tr], y[tr], sample_weight=w[tr])
        scores.append(weighted_auc(y[va], clf.predict_proba(x[va])[:, 1], w[va]))
    return float(np.mean(scores))


__all__ = [
    "BUILD",
    "FIXED",
    "IMPUTED",
    "MODELS",
    "N_FOLDS",
    "N_IMP",
    "PROJECT_ROOT",
    "SEED",
    "TEST_YEAR_TEMPORAL",
    "TRAIN_YEARS_TEMPORAL",
    "apply_platt",
    "design_arrays",
    "features",
    "fit_platt",
    "included_items",
    "inner_cv_auc",
    "load_imputation",
    "outer_split",
    "suggest",
]


def included_items() -> list[str]:
    """Final candidate predictors after the observed-cycles rule (b04c)."""
    final = pd.read_csv(BUILD / "final_items_checked.csv")
    return final.loc[final["final_status"].str.startswith("included"), "item"].tolist()


def load_imputation(k: int) -> pd.DataFrame:
    """Imputation k with "Missing" sex/race levels.

    Raises:
        OSError, ValueError: From ``read_analytic``.
    """
    return read_analytic(PROJECT_ROOT / IMPUTED.format(k))


def features(
    d: pd.DataFrame, model: str, items: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(X, y, feature names): depression, sex/race indicators, grade, age, items, extras.

    Sex and race are one-hot with their Missing level kept as its own indicator
    (an earlier Python version coded missing as female and Black). Fixed category
    order makes the columns identical across imputations.
    """
    outcome, extra = MODELS[model]
    demo = pd.DataFrame(index=d.index)
    for col, levels in (
        ("sex", ["M", "Missing"]),
        ("race", ["black", "hispanic", "other", "Missing"]),
    ):
        for level in levels:
            demo[f"{col}_{level}"] = (d[col] == level).astype(float)
    demo[["grade", "age"]] = d[["grade", "age"]].astype(float)
    x = pd.concat(
        [d[[EXPOSURE]].astype(float), demo, d[items + extra].astype(float)], axis=1
    )
    return x.to_numpy(float), d[outcome].to_numpy(int), list(x.columns)


def outer_split(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The whole-PSU held-out split (same rows for every imputation)."""
    _, strata, clusters = design_arrays(d)
    train, test = survey_train_test_split(
        strata=strata, clusters=clusters, test_size=TEST_SIZE, random_state=SEED
    )
    return np.asarray(train), np.asarray(test)


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds with probabilities clipped away from 0 and 1."""
    p = np.clip(p, PROB_FLOOR, 1 - PROB_FLOOR)
    return np.log(p / (1 - p))


def fit_platt(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted logistic recalibration of y on logit(p): (intercept, slope)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(
            y, sm.add_constant(logit(p)), family=sm.families.Binomial(), var_weights=w
        ).fit()
    return np.asarray(fit.params, float)


def apply_platt(coef: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Recalibrated probabilities."""
    return 1 / (1 + np.exp(-(coef[0] + coef[1] * logit(p))))
