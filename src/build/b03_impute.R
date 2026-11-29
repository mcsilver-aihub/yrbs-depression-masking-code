#!/usr/bin/env Rscript
# Build step 3: multiple imputation of the 2013-2025 analytic file.
#
# Same method as the original data/scripts/mice_logreg_imputation.R (mice logreg,
# m = 20, maxit = 5, seed 12345, quickpred mincor 0.2 / minpuc 0.5), with these
# changes:
#   - input is the gated 2013-2025 analytic file, not the 2023 mapped file;
#   - imputed items are exactly the "candidate" and "partial-cycle" items from
#     reports/build/candidate_items.csv; excluded items are dropped;
#   - sex and race carry an explicit "Missing" level as predictors;
#   - post-imputation consistency edit (skip-pattern logic), touching imputed cells only:
#     (a) an imputed ever-had-sex becomes 1 when any dependent item (sex before
#     13, 4+ partners, currently sexually active) was observed as 1;
#     (b) an imputed dependent item becomes 0 when ever-had-sex is 0.
#     Observed answers are never changed; the observed data has no violations,
#     and the step stops if any remain;
#   - no majority-vote "pooled" file is written (not valid for inference);
#   - depression, ideation, plan and attempt are forced predictors for every
#     imputed item (quickpred's include argument); the predictor matrix is
#     written to reports/build/imputation_predictors.csv for b03_verify.py.
# Year stays numeric in the imputation model: a year factor would give the
# partial-cycle items (never observed in 2013/2015) an inestimable level.
#
#   Rscript src/build/b03_impute.R      inference set (regressions)
#   Rscript src/build/b03_impute.R ml   ML set: attempt and ideation are never
#                                       predictors; depression and planning always are
# Writes data/imputed/[ml/]yrbs2025_imputed_m01.csv ... m20.csv (gitignored) and
# reports/build/imputation_summary[_ml].csv and imputation_predictors[_ml].csv

suppressMessages({ library(mice) })

SEED <- 12345
M <- as.integer(Sys.getenv("B03_M", "20"))  # override only for a smoke test
MAXIT <- as.integer(Sys.getenv("B03_MAXIT", "5"))
MINCOR <- 0.2
MINPUC <- 0.5
IN_FILE <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
CAND_FILE <- "reports/build/candidate_items.csv"
ML_SET <- "ml"
SET <- if (length(commandArgs(trailingOnly = TRUE)) > 0) commandArgs(trailingOnly = TRUE)[1] else "inference"
if (!SET %in% c("inference", ML_SET)) stop("unknown imputation set: ", SET)
SUFFIX <- if (SET == ML_SET) "_ml" else ""
OUT_PATTERN <- if (SET == ML_SET) "data/imputed/ml/yrbs2025_imputed_m%02d.csv" else
  "data/imputed/yrbs2025_imputed_m%02d.csv"
SUMMARY_FILE <- sprintf("reports/build/imputation_summary%s.csv", SUFFIX)
PRED_FILE <- sprintf("reports/build/imputation_predictors%s.csv", SUFFIX)
IMPUTE_STATUS <- c("candidate", "partial-cycle")
# Complete by the sample rule; the injurious-attempt item (Q30) is no longer required
# and is not used by any model, so it is not an imputation predictor.
OUTCOMES <- c("sad_qn26", "thinksuicide_qn27", "plansuicide_qn28", "suicideattempt_qn29")
EVERSEX <- "eversex_qn56"
SEX_DEPENDENT <- c("sexbefore13_qn57", "sexmorethan4partners_qn58", "sexuallyactive_qn59")
MISSING_LEVEL <- "Missing"
# The inference set forces all four suicidality variables as predictors.
# The ML set never uses the ML outcomes (attempt; ideation, Model C's outcome).
ML_OUTCOMES <- c("suicideattempt_qn29", "thinksuicide_qn27")
FORCED <- if (SET == ML_SET) setdiff(OUTCOMES, ML_OUTCOMES) else OUTCOMES
EXCLUDED <- if (SET == ML_SET) ML_OUTCOMES else character(0)

d <- tryCatch(read.csv(IN_FILE, na.strings = c("", "NA"), check.names = FALSE),
              error = function(e) stop("Cannot read ", IN_FILE, ": ", conditionMessage(e)))
cand <- read.csv(CAND_FILE)
items <- cand$item[cand$status %in% IMPUTE_STATUS]
if (anyNA(d[, OUTCOMES]) || anyNA(d[, c("age", "grade", "year")])) stop("sample rule violated")
if (!all(c(EVERSEX, SEX_DEPENDENT) %in% items)) stop("sexual-behavior items missing")
d$sex <- factor(ifelse(is.na(d$sex), MISSING_LEVEL, d$sex))
d$race <- factor(ifelse(is.na(d$race), MISSING_LEVEL, d$race))
cat(sprintf("rows %d; items to impute or carry %d\n", nrow(d), length(items)))

mice_data <- d[, c("sex", "race", "grade", "age", "year", OUTCOMES, items)]
# mice builds formulas, so names must be syntactic (8hoursleep_qn85 is not).
safe <- setNames(make.names(names(mice_data)), names(mice_data))
names(mice_data) <- safe
to_impute <- items[colSums(is.na(d[, items])) > 0]
meth <- setNames(rep("", ncol(mice_data)), names(mice_data))
meth[safe[to_impute]] <- "logreg"
pred <- quickpred(mice_data, mincor = MINCOR, minpuc = MINPUC,
                  include = safe[FORCED], exclude = safe[EXCLUDED])
original <- setNames(names(safe), safe)
pred_long <- which(pred[safe[to_impute], , drop = FALSE] == 1, arr.ind = TRUE)
dir.create(dirname(PRED_FILE), recursive = TRUE, showWarnings = FALSE)
write.csv(data.frame(item = original[safe[to_impute]][pred_long[, "row"]],
                     predictor = original[colnames(pred)][pred_long[, "col"]]),
          PRED_FILE, row.names = FALSE)
cat(sprintf("imputing %d items; mean predictors per item %.1f\n",
            length(to_impute), mean(rowSums(pred[safe[to_impute], ]))))

dir.create(dirname(OUT_PATTERN), recursive = TRUE, showWarnings = FALSE)
imp <- mice(mice_data, m = M, maxit = MAXIT, method = meth, predictorMatrix = pred,
            seed = SEED, printFlag = FALSE)

summary_rows <- list()
for (i in seq_len(M)) {
  done <- complete(imp, action = i)
  out <- d
  out[, items] <- done[, safe[items]]
  if (anyNA(out[, items])) stop("imputation ", i, ": NA left in imputed items")
  eversex_imputed <- is.na(d[[EVERSEX]])
  dep_observed_yes <- Reduce(`|`, lapply(SEX_DEPENDENT, function(v) !is.na(d[[v]]) & d[[v]] == 1))
  fix_eversex <- eversex_imputed & dep_observed_yes & out[[EVERSEX]] == 0
  out[[EVERSEX]][fix_eversex] <- 1
  edited <- sum(fix_eversex)
  for (v in SEX_DEPENDENT) {
    fix <- is.na(d[[v]]) & out[[EVERSEX]] == 0 & out[[v]] == 1
    edited <- edited + sum(fix)
    out[[v]][fix] <- 0
  }
  left <- sum(sapply(SEX_DEPENDENT, function(v) sum(out[[EVERSEX]] == 0 & out[[v]] == 1)))
  if (left > 0) stop("imputation ", i, ": ", left, " skip-logic violations remain")
  out$sex <- ifelse(out$sex == MISSING_LEVEL, NA, as.character(out$sex))
  out$race <- ifelse(out$race == MISSING_LEVEL, NA, as.character(out$race))
  write.csv(out, sprintf(OUT_PATTERN, i), row.names = FALSE, na = "")
  summary_rows[[i]] <- data.frame(imputation = i, rows = nrow(out), consistency_edits = edited)
  cat(sprintf("m%02d written; consistency edits %d\n", i, edited))
}

# Between-imputation variance must be non-zero for every imputed item.
prev <- sapply(seq_len(M), function(i) colMeans(complete(imp, i)[, safe[to_impute]]))
between_sd <- apply(prev, 1, sd)
if (M > 1 && any(between_sd == 0)) stop("zero between-imputation variance: ",
                               paste(names(between_sd)[between_sd == 0], collapse = ", "))
summary <- do.call(rbind, summary_rows)
summary$min_between_sd <- min(between_sd)
summary$logged_events <- if (is.null(imp$loggedEvents)) 0L else nrow(imp$loggedEvents)
dir.create(dirname(SUMMARY_FILE), recursive = TRUE, showWarnings = FALSE)
write.csv(summary, SUMMARY_FILE, row.names = FALSE)
cat(sprintf("done; min between-imputation SD of item prevalence %.2e; logged events %d\n",
            min(between_sd), summary$logged_events[1]))
