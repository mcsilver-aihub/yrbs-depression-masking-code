"""Build step 7a: nested hyperparameter tuning per model on imputation m01.

For each model (A, B, C) and each validation design:
    heldout  : Optuna TPE (seed 42, 40 trials) on the training PSUs of the outer
               whole-PSU split; 5-fold SurveyFold, survey-weighted AUC
    temporal : the same search on the 2013-2023 rows only (test cycle 2025 unseen)
No early stopping, no class reweighting beyond survey weights. Search space and
inner CV are the nested-tuning procedure defined in ml_common.py.

Usage (project root):
    .venv/bin/python src/build/b07_tune.py
Writes reports/build/ml_params.json
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import optuna
from ml_common import (
    BUILD,
    FIXED,
    MODELS,
    SEED,
    TRAIN_YEARS_TEMPORAL,
    design_arrays,
    features,
    included_items,
    inner_cv_auc,
    load_imputation,
    outer_split,
    suggest,
)

N_TRIALS = int(os.environ.get("B07_TRIALS", "40"))  # override only for a smoke test
TUNING_IMPUTATION = 1
OUT_FILE = BUILD / "ml_params.json"
# Thread count does not change XGBoost hist results (verified: predictions identical
# with 1, 3 and 8 threads), so the six studies run in parallel with 2 threads each.
THREADS_PER_STUDY = 2
DESIGNS = ("heldout", "temporal")


def tune(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray,
) -> dict:
    """Best parameters and their inner-CV AUC for one training set."""

    def objective(trial: optuna.Trial) -> float:
        return inner_cv_auc(suggest(trial), x, y, w, strata, clusters)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=N_TRIALS)
    return {"params": study.best_params, "inner_cv_auc": study.best_value}


def run_study(job: tuple[str, str]) -> tuple[str, dict]:
    """One model x design study, in its own process."""
    model, design = job
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    FIXED["n_jobs"] = THREADS_PER_STUDY  # same dict inner_cv_auc reads
    d = load_imputation(TUNING_IMPUTATION)
    w, strata, clusters = design_arrays(d)
    rows = (
        outer_split(d)[0]
        if design == "heldout"
        else np.flatnonzero(d["year"].isin(TRAIN_YEARS_TEMPORAL).to_numpy())
    )
    x, y, _ = features(d, model, included_items())
    return f"{model}_{design}", tune(
        x[rows], y[rows], w[rows], strata[rows], clusters[rows]
    )


def main() -> int:
    """Tune every model for both validation designs and save the parameters."""
    jobs = [(m, des) for m in MODELS for des in DESIGNS]
    try:
        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            results = dict(pool.map(run_study, jobs))
        out = {
            "tuning_imputation": TUNING_IMPUTATION,
            "n_trials": N_TRIALS,
            "seed": SEED,
        }
        for key, result in results.items():
            out[key] = result
            print(
                f"{key}: inner-CV AUC {result['inner_cv_auc']:.4f} {result['params']}"
            )
        OUT_FILE.write_text(json.dumps(out, indent=2) + "\n")
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
