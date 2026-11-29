#!/usr/bin/env bash
# One command, from the raw CDC files to every reported number, table and figure.
#
# Inputs (outside the repository; see README.md for where to get them):
#   CDC 2025 YRBS combined national dataset (SADC; .dat file and SAS input program),
#   CDC 2025 national YRBS data file (.dat), and the CDC 2023 SADC release, used to
#   check that the 2013-2023 rows of the 2025 release match the earlier release.
# Environment:
#   R 4.5.1 with the packages in renv.lock   ->  Rscript -e 'renv::restore()'
#   Python 3.13 venv from requirements.txt   ->  python -m pip install -r requirements.txt
# The machine learning steps also need research_pipeline 0.5.16 (see requirements.txt);
# without it they are skipped and every other result is still produced.
# Every step is seeded, and results do not depend on the number of cores or threads.
# Runtime is about 3 hours on 16 cores.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
export OPENBLAS_NUM_THREADS=1   # needed by the parallel R steps; does not change results
mkdir -p data/analytical_datasets data/imputed/ml reports/build/tables \
         reports/yrbs2025_feasibility figures/build   # output folders, absent in a fresh clone

step() { echo; echo "== $1"; }
if $PY -c "import research_pipeline" 2>/dev/null; then ML=1; else ML=0; fi

step "0. Check the 2025 release against the 2023 release"
                                                      $PY data/scripts/check_yrbs2025_feasibility.py
step "1. Item map and analytic file"
                                                      $PY data/scripts/make_item_map.py
                                                      $PY data/scripts/build_analytic_2013_2025.py
step "2. Candidate predictors";                       $PY src/build/b02_candidates.py
step "3. Multiple imputation, for the regressions and for the machine learning models"
                                                      Rscript src/build/b03_impute.R
                                                      $PY src/build/b03_verify.py
                                                      Rscript src/build/b03_impute.R ml
                                                      $PY src/build/b03_verify.py ml
step "4. LASSO stability selection and the partial-cycle item rule"
                                                      Rscript src/build/b04_lasso.R
                                                      $PY src/build/b04b_exception_checks.py
                                                      Rscript src/build/b04b_exception_checks.R
                                                      $PY src/build/b04c_apply_exception_rule.py
step "5. Regression, independent check, bootstrap"
                                                      Rscript src/build/b05_regression.R
                                                      $PY src/build/b05_check.py
                                                      Rscript src/build/b05b_bootstrap.R
step "6. Sensitivity analyses";                       Rscript src/build/b06_sensitivity.R
if [ "$ML" = 1 ]; then
  step "7. Machine learning"
                                                      $PY src/build/b07_tune.py
                                                      $PY src/build/b07_ml.py
                                                      $PY src/build/b07_pool.py
  step "8. Group-specific secondary factors"
                                                      $PY src/build/b09a_group_candidates.py
                                                      Rscript src/build/b09b_group_factors.R
                                                      $PY src/build/b09c_check.py
                                                      $PY src/build/b09d_classify.py
else
  step "7-8. Skipped: research_pipeline is not installed (machine learning validation)"
fi
step "9. Missing data and tipping-point analysis"
                                                      $PY src/build/b10a_missingness.py
                                                      Rscript src/build/b10b_missingness_assoc.R
                                                      OMP_NUM_THREADS=1 Rscript src/build/b10c_delta.R
                                                      $PY src/build/b10d_delta_check.py
step "9b. Attempts with and without reported ideation, by group"
                                                      Rscript src/build/b11a_pathways.R
                                                      $PY src/build/b11b_pathways_check.py
step "9c. Robustness of those results"
                                                      Rscript src/build/b12a_robustness.R
                                                      $PY src/build/b12b_robustness_check.py
step "9d. Students who skipped the attempt question"
                                                      $PY src/build/b13a_attempt_skip_frame.py
                                                      Rscript src/build/b13b_attempt_skip.R
                                                      $PY src/build/b13c_attempt_skip_check.py
step "10. Descriptives, participant flow, tables and figures"
                                                      Rscript src/build/b08_descriptives.R
                                                      $PY src/build/b08_flow.py
if [ "$ML" = 1 ]; then
                                                      $PY src/build/b08_tables_figures.py
else
  echo "Formatted tables and figures skipped: they combine regression and machine learning results."
fi
step "11. Provenance manifest";                       $PY src/build/manifest.py
echo; echo "Done. Outputs in reports/build/; figures in figures/build/."
