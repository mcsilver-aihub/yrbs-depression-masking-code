#!/usr/bin/env Rscript
# Build step 10c: tipping-point analysis for departures from missing at random.
#
# MICE is re-run with a fixed shift delta added to the log-odds of every imputed
# value. The imputation method is mice's own logreg, copied unchanged except for
# that shift (mice.impute.logreg.delta); delta = 0 is the MAR reference.
#   uniform    delta in {-1, -0.5, 0, 0.5, 1, 2} for every student
#   attempters delta in {-1, 1, 2} for students who reported an attempt only
# Positive delta: students who skipped an item were more likely to have said yes
# than MAR implies. Each scenario: 20 imputations, one per process (seed 12345 + k),
# the b03 settings (maxit 5, quickpred 0.2 / 0.5, suicidality variables forced
# as predictors) and skip-pattern edits; Model B
# refit (year-aware design, quasipoisson) and Rubin-pooled (pool.R).
# For uniform -1, uniform +2 and attempters +2 the imputed Model B items are saved
# so b10d_delta_check.py can reproduce every fit with statsmodels.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript src/build/b10c_delta.R
# This OpenBLAS is built on OpenMP, which reads OMP_NUM_THREADS. Without it, the
# forked workers deadlocked inside libgomp (gomp_barrier_wait, under dqrdc2 in the
# first glm fit) and sat at 0% CPU; OPENBLAS_NUM_THREADS alone did not prevent it.
# Writes reports/build/delta_per_imputation.csv, delta_pooled.csv and
# data/imputed/delta/<scenario>_mNN.csv.gz

suppressMessages({library(mice); library(parallel)})
source("src/build/design.R")
source("src/build/pool.R")

if (Sys.getenv("OPENBLAS_NUM_THREADS") != "1" || Sys.getenv("OMP_NUM_THREADS") != "1") {
  stop("run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1")
}
M <- as.integer(Sys.getenv("B10C_M", "20"))
N_CORES <- as.integer(Sys.getenv("B10C_CORES", max(1, detectCores() - 2)))
SEED <- 12345
MAXIT <- 5
MINCOR <- 0.2
MINPUC <- 0.5
RETAIN_PCT <- 80
IN_FILE <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
CAND_FILE <- "reports/build/candidate_items.csv"
FINAL_FILE <- "reports/build/final_items_checked.csv"
SEL_FILE <- "reports/build/lasso_selection_attempt.csv"
OUT_PER_IMP <- "reports/build/delta_per_imputation.csv"
OUT_POOLED <- "reports/build/delta_pooled.csv"
SAVE_DIR <- "data/imputed/delta"
IMPUTE_STATUS <- c("candidate", "partial-cycle")
OUTCOMES <- c("sad_qn26", "thinksuicide_qn27", "plansuicide_qn28", "suicideattempt_qn29")
ATTEMPT <- "suicideattempt_qn29"
EXPOSURE <- "sad_qn26"
DEMO <- c("sex", "race", "grade", "age", "year_f")
EVERSEX <- "eversex_qn56"
SEX_DEPENDENT <- c("sexbefore13_qn57", "sexmorethan4partners_qn58", "sexuallyactive_qn59")
MISSING_LEVEL <- "Missing"
SCENARIOS <- rbind(
  data.frame(who = "uniform", delta = c(-1, -0.5, 0, 0.5, 1, 2)),
  data.frame(who = "attempters", delta = c(-1, 1, 2))
)
SCENARIOS$name <- sprintf("%s_%+.1f", SCENARIOS$who, SCENARIOS$delta)
SAVED <- c("uniform_-1.0", "uniform_+2.0", "attempters_+2.0")

# mice's logreg (3.18.0) with a log-odds shift for the rows in DELTA_ROWS.
DELTA <- 0
DELTA_ROWS <- NULL
mice.impute.logreg.delta <- function(y, ry, x, wy = NULL, ...) {
  if (is.null(wy)) wy <- !ry
  shift <- (DELTA * DELTA_ROWS)[wy]
  aug <- mice:::augment(y, ry, x, wy)
  x <- aug$x; y <- aug$y; ry <- aug$ry; wy <- aug$wy; w <- aug$w
  x <- cbind(1, as.matrix(x))
  fit <- glm.fit(x = x[ry, , drop = FALSE], y = y[ry],
                 family = quasibinomial(link = logit), weights = w[ry])
  fit.sum <- summary.glm(fit)
  rv <- t(chol(mice:::sym(fit.sum$cov.unscaled)))
  beta.star <- coef(fit) + rv %*% rnorm(ncol(rv))
  p <- 1 / (1 + exp(-(x[wy, , drop = FALSE] %*% beta.star + shift)))
  vec <- (runif(nrow(p)) <= p)
  vec[vec] <- 1
  if (is.factor(y)) vec <- factor(vec, c(0, 1), levels(y))
  vec
}

d <- read.csv(IN_FILE, na.strings = c("", "NA"), check.names = FALSE)
cand <- read.csv(CAND_FILE)
items <- cand$item[cand$status %in% IMPUTE_STATUS]
final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
sel <- read.csv(SEL_FILE)
B_ITEMS <- intersect(sel$variable[sel$pct >= RETAIN_PCT], included)
mice_data <- d[, c("sex", "race", "grade", "age", "year", OUTCOMES, items)]
mice_data$sex <- factor(ifelse(is.na(mice_data$sex), MISSING_LEVEL, mice_data$sex))
mice_data$race <- factor(ifelse(is.na(mice_data$race), MISSING_LEVEL, mice_data$race))
safe <- setNames(make.names(names(mice_data)), names(mice_data))
names(mice_data) <- safe
to_impute <- items[colSums(is.na(d[, items])) > 0]
meth <- setNames(rep("", ncol(mice_data)), names(mice_data))
meth[safe[to_impute]] <- "logreg.delta"
pred <- quickpred(mice_data, mincor = MINCOR, minpuc = MINPUC, include = safe[OUTCOMES])
form_b <- as.formula(paste(bt(ATTEMPT), "~", paste(bt(c(EXPOSURE, DEMO, B_ITEMS)), collapse = " + ")))

# Same skip-pattern edits as b03, on imputed cells only.
consistency <- function(out) {
  fix <- is.na(d[[EVERSEX]]) & out[[EVERSEX]] == 0 &
    Reduce(`|`, lapply(SEX_DEPENDENT, function(v) !is.na(d[[v]]) & d[[v]] == 1))
  out[[EVERSEX]][fix] <- 1
  for (v in SEX_DEPENDENT) out[[v]][is.na(d[[v]]) & out[[EVERSEX]] == 0 & out[[v]] == 1] <- 0
  out
}

one_job <- function(j) {
  s <- SCENARIOS[jobs$scenario[j], ]
  k <- jobs$k[j]
  DELTA <<- s$delta
  DELTA_ROWS <<- if (s$who == "uniform") rep(1, nrow(d)) else as.numeric(d[[ATTEMPT]] == 1)
  imp <- mice(mice_data, m = 1, maxit = MAXIT, method = meth, predictorMatrix = pred,
              seed = SEED + k, printFlag = FALSE)
  done <- complete(imp, 1)
  out <- d
  out[, items] <- done[, safe[items]]
  out <- consistency(out)
  if (anyNA(out[, items])) stop(s$name, " m", k, ": NA left")
  if (s$name %in% SAVED) {
    f <- gzfile(sprintf("%s/%s_m%02d.csv.gz", SAVE_DIR, s$name, k), "w")
    write.csv(out[, B_ITEMS], f, row.names = FALSE)
    close(f)
  }
  a <- prepare_analytic(out, s$name)
  des <- year_aware_design(a)
  fit <- svyglm(form_b, design = des, family = quasipoisson())
  check_nobs(fit, nrow(a), s$name)
  data.frame(scenario = s$name, who = s$who, delta = s$delta, imp = k,
             est = coef(fit)[[EXPOSURE]], var = vcov(fit)[EXPOSURE, EXPOSURE],
             df_design = degf(des))
}

dir.create(SAVE_DIR, recursive = TRUE, showWarnings = FALSE)
jobs <- expand.grid(k = seq_len(M), scenario = seq_len(nrow(SCENARIOS)))
res <- mclapply(seq_len(nrow(jobs)), one_job, mc.cores = N_CORES, mc.preschedule = FALSE)
bad <- vapply(res, function(r) inherits(r, "try-error") || !is.data.frame(r), logical(1))
if (any(bad)) stop("failed jobs: ", paste(which(bad), collapse = ", "), "\n", res[[which(bad)[1]]])
per_imp <- do.call(rbind, res)
write.csv(per_imp, OUT_PER_IMP, row.names = FALSE)

pooled <- do.call(rbind, lapply(split(per_imp, per_imp$scenario), function(x) {
  cbind(x[1, c("scenario", "who", "delta")], rubin(x))
}))
pooled$pr <- exp(pooled$est); pooled$pr_lo <- exp(pooled$lo); pooled$pr_hi <- exp(pooled$hi)
pooled <- pooled[order(pooled$who, pooled$delta), ]
write.csv(pooled, OUT_POOLED, row.names = FALSE)
show <- pooled[, c("scenario", "pr", "pr_lo", "pr_hi")]
show[, 2:4] <- round(show[, 2:4], 2)
print(show, row.names = FALSE)
cat(sprintf("%d scenarios x %d imputations on %d cores; CI includes 1 in %d scenarios\n",
            nrow(SCENARIOS), M, N_CORES, sum(pooled$pr_lo <= 1)))
