# Suicide attempts without reported ideation among U.S. high school students, 2013-2025

Analysis code for our study of the Youth Risk Behavior Surveillance System (YRBS), 2013-2025.
We estimate how often adolescents who report a suicide attempt report no suicidal ideation, how that differs by race/ethnicity and sex, and how adding ideation and planning to a model changes the association between depression and suicide attempt.

`run_all.sh` runs the full analysis, starting from the public CDC data files and ending with every number, table and figure in the paper.
The data files are not in this repository; see Data below.

## Data

All inputs are public CDC files from the YRBS data and documentation pages (https://www.cdc.gov/yrbs/).
You need these four files in one folder:

| File | What it is |
|---|---|
| `sadc_2025_national.dat` | 2025 combined national YRBS dataset (SADC), all cycles, fixed-width data file |
| `2025-SADC-SAS-Input-Program.sas` | SAS input program for that file; the code reads the column layout and labels from it |
| `XXH2025_YRBS_Data.dat` | 2025 national YRBS data file, used to link race/ethnicity for the 2025 cycle |
| `SADC_2023_Combined_National.MDB.csv` | 2023 combined national dataset, exported from CDC's Access database to CSV; used only to check that the 2013-2023 rows of the 2025 release match the earlier release |

Then tell the code where they are:

```bash
export YRBS_INPUT_DIR=/path/to/yrbs_files
```

## Software

- R 4.5.1. Install the pinned packages with `Rscript -e 'renv::restore()'`.
- Python 3.13. Create a virtual environment in `.venv` and install the pinned packages:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The machine learning validation steps also use `research_pipeline` 0.5.16, a design-aware cross-validation library that is not publicly distributed.
Its method is described in Wieczorek J, Guerin C, McMahon T. K-fold cross-validation for complex sample surveys. Stat. 2022;11(1):e454.
Without the library, `run_all.sh` skips those steps and produces every other result (see "Without the validation library" below).

## Running

```bash
export YRBS_INPUT_DIR=/path/to/yrbs_files
bash run_all.sh
```

The full run takes about 3 hours on 16 cores.
Every step is seeded, so results are the same on any number of cores or threads.
Outputs go to `reports/build/` (tables as CSV files) and `figures/build/` (figures), and `reports/build/manifest.json` records a SHA-256 hash of every input, script and output.

## What each step does

| Step | Scripts | What it does |
|---|---|---|
| 0 | `data/scripts/check_yrbs2025_feasibility.py` | Reads the 2025 release, matches its question numbers to the 2023 release, and checks the overlapping cycles |
| 1 | `data/scripts/make_item_map.py`, `data/scripts/build_analytic_2013_2025.py` | Builds the item map and the 2013-2025 analytic file (86,484 students), and checks it cycle by cycle against the 2023 release |
| 2 | `src/build/b02_candidates.py` | Classifies each behavioral item as a candidate predictor or excluded (missing data, not asked in 2025, not asked in every cycle) |
| 3 | `src/build/b03_impute.R`, `b03_verify.py` | Multiple imputation (20 datasets) of the behavioral items: one set for the regressions and one, without attempt and ideation as predictors, for the machine learning models; checks each imputed file |
| 4 | `b04_lasso.R`, `b04b_exception_checks.py`, `b04b_exception_checks.R`, `b04c_apply_exception_rule.py` | Survey-weighted LASSO stability selection, and the rule for items not asked in every cycle |
| 5 | `b05_regression.R`, `b05_check.py`, `b05b_bootstrap.R` | Survey-weighted Poisson and logistic regression for each model, pooled across imputations; an independent statsmodels check; bootstrap CIs for the masking ratio and adjusted percentages |
| 6 | `b06_sensitivity.R` | Sensitivity analyses |
| 7 | `b07_tune.py`, `b07_ml.py`, `b07_pool.py` | XGBoost models with design-aware validation, calibration, fairness and SHAP importance (needs the validation library) |
| 8 | `b09a_group_candidates.py`, `b09b_group_factors.R`, `b09c_check.py`, `b09d_classify.py` | Secondary risk factors within each race/ethnicity and sex group (needs step 7) |
| 9 | `b10a_missingness.py`, `b10b_missingness_assoc.R`, `b10c_delta.R`, `b10d_delta_check.py` | Description of the missing data and a tipping-point analysis for departures from missing at random |
| 9b | `b11a_pathways.R`, `b11b_pathways_check.py` | Attempts with and without reported ideation, by race/ethnicity and sex |
| 9c | `b12a_robustness.R`, `b12b_robustness_check.py` | Robustness of those results: treated injury, implausible responders, adjustment, each survey cycle |
| 9d | `b13a_attempt_skip_frame.py`, `b13b_attempt_skip.R`, `b13c_attempt_skip_check.py` | Students who skipped the attempt question, and bounds on the results under assumptions about them |
| 10 | `b08_descriptives.R`, `b08_flow.py`, `b08_tables_figures.py`, `b08_appendix.py` | Descriptive statistics, participant flow, and the formatted tables and figures |
| 11 | `manifest.py` | Hashes every input, script and output |

Scripts in steps 2-11 are in `src/build/`.
Shared helpers: `design.R` (survey design), `pool.R` (Rubin's rules), `pathways_defs.R` (step 9b-9d definitions) and `ml_common.py` (machine learning setup and hyperparameter tuning).

Most analysis steps have a second script that recomputes the same estimates another way, usually statsmodels in Python against the R survey estimates, and the build stops if the two disagree.

## Without the validation library

If `research_pipeline` is not installed, `run_all.sh` skips steps 7 and 8 and the formatted tables and figures in step 10, which combine regression and machine learning results.
Every regression, missing-data, screening-pathway and robustness result is still written to `reports/build/` as CSV files.

## Notes

- `OPENBLAS_NUM_THREADS=1` is set by `run_all.sh`; the tipping-point step (`b10c_delta.R`) also needs `OMP_NUM_THREADS=1`, which `run_all.sh` sets on that line only.
- `data/project_items.txt` lists the 77 YRBS items the analysis uses, each named with its 2023 question number.
