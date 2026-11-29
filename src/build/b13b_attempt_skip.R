#!/usr/bin/env Rscript
# Build step 13b: students who skipped the attempt item.
#
# On the skip frame from b13a (the analytic rule without the attempt requirement),
# year-aware design, domains by subset() on the full design.
#   a  weighted % skipping the attempt item by group and survey year; PRs for Black,
#      Hispanic, Other vs White and male vs female, unadjusted and adjusted (age,
#      grade, survey year, and sex or race), Holm within each set (pathways_defs.R)
#   b  ideation, plan and depression among skippers vs answerers, by group
#   c  bounds: attempt multiply imputed for skippers (survey-weighted logistic model
#      on answerers; coefficients drawn from their sampling distribution; log-odds
#      shifted by DELTAS; one uniform draw per student and imputation, shared across
#      deltas), then no ideation among attempters and attempt among students reporting no
#      ideation, with their race and sex contrasts, recomputed on all students and
#      Rubin-pooled; plus the deterministic extremes (no skipper / every skipper
#      attempted)
#
#   OPENBLAS_NUM_THREADS=1 Rscript src/build/b13b_attempt_skip.R
# Writes reports/build/attempt_skip_*.csv and data/imputed/attempt_skip/*.csv.gz

source("src/build/design.R")
source("src/build/pathways_defs.R")
source("src/build/pool.R")

SKIP_FRAME <- "data/analytical_datasets/yrbs_attempt_skip_frame_2013_2025.csv"
OUT <- "reports/build/attempt_skip_%s.csv"
DRAW_DIR <- "data/imputed/attempt_skip"
M <- 20
SEED <- 20261129
DELTAS <- c(-1, 0, 1, 2)
BOUND_QUANTITIES <- c("no_ideation_given_attempt", "attempt_given_no_ideation")
ADJUST_RACE <- c("age", "grade", "year_f", "sex")
ADJUST_SEX <- c("age", "grade", "year_f", "race")
REPORT_GROUPS <- c("overall", "white", "black", "hispanic", "other", "aian", "female", "male")
IMPUTE_FORMULA <- attempt ~ race * ideation + sex + plan + dep + age + grade + year_f

d <- pathways_data(SKIP_FRAME)
d$skipped <- as.numeric(is.na(d$attempt))
skip <- d$skipped == 1
des <- year_aware_design(d)
QUANTITIES$skipped_attempt <- list(y = "skipped", cond = quote(rep(TRUE, nrow(d))))
write_out <- function(x, name) write.csv(x, sprintf(OUT, name), row.names = FALSE)
cat(sprintf("skip frame %d students; %d skipped the attempt item\n", nrow(d), sum(skip)))

# a. Who skips -----------------------------------------------------------------------
rates <- do.call(rbind, lapply(REPORT_GROUPS, function(gn) {
  prevalence_row(d, des, "skipped", eval(GROUPS[[gn]], d), "skipped_attempt", gn)
}))
years <- sort(unique(d$year))
rates_year <- do.call(rbind, lapply(years, function(y) {
  do.call(rbind, lapply(setdiff(REPORT_GROUPS, "aian"), function(gn) {
    cbind(year = y, prevalence_row(d, des, "skipped", eval(GROUPS[[gn]], d) & d$year == y,
                                   "skipped_attempt", gn))
  }))
}))
all_rows <- rep(TRUE, nrow(d))
rate_con <- rbind(cbind(adjusted = FALSE, contrast_rows(d, des, "skipped_attempt", all_rows)),
                  cbind(adjusted = TRUE, contrast_rows(d, des, "skipped_attempt", all_rows,
                                                       ADJUST_RACE, ADJUST_SEX)))
write_out(rates, "rates")
write_out(rates_year, "rates_by_year")
write_out(rate_con, "rate_contrasts")

# b. Skippers vs answerers -----------------------------------------------------------
profile <- do.call(rbind, lapply(c("ideation", "plan", "dep"), function(v) {
  do.call(rbind, lapply(REPORT_GROUPS, function(gn) {
    g <- eval(GROUPS[[gn]], d)
    rbind(cbind(status = "skipped", prevalence_row(d, des, v, g & skip, v, gn)),
          cbind(status = "answered", prevalence_row(d, des, v, g & !skip, v, gn)))
  }))
}))
write_out(profile, "profile")

# c. Bounds ----------------------------------------------------------------------------
# Unadjusted race and sex log-PRs with their variance (the b11a contrast models).
contrast_var <- function(dd, dsn, qn) {
  q <- QUANTITIES[[qn]]
  cond <- eval(q$cond, dd)
  specs <- list(list(term = "race4", known = "race_known", levels = c("black", "hispanic", "other"), ref = "white"),
                list(term = "sex2", known = "sex_known", levels = "M", ref = "F"))
  do.call(rbind, lapply(specs, function(s) {
    keep <- cond & dd[[s$known]] == 1
    m <- svyglm(as.formula(paste(q$y, "~", s$term)), design = subset(dsn, keep), family = quasipoisson())
    check_nobs(m, sum(keep), paste(qn, s$term))
    terms <- paste0(s$term, s$levels)
    data.frame(quantity = qn, contrast = paste(s$levels, "vs", s$ref), est = coef(m)[terms],
               var = diag(vcov(m))[terms], df_design = degf(m$survey.design), row.names = NULL)
  }))
}

answer_des <- subset(des, !skip)
fit <- svyglm(IMPUTE_FORMULA, design = answer_des, family = quasibinomial())
check_nobs(fit, sum(!skip), "imputation model")
x_skip <- model.matrix(delete.response(terms(fit)), model.frame(delete.response(terms(fit)), d[skip, ]))
if (!identical(colnames(x_skip), names(coef(fit)))) stop("imputation design columns do not match the model")
chol_v <- chol(vcov(fit))

dir.create(DRAW_DIR, recursive = TRUE, showWarnings = FALSE)
draws <- setNames(lapply(DELTAS, function(x) matrix(NA_real_, sum(skip), M)), sprintf("%+.1f", DELTAS))
per_imp <- list()
for (k in seq_len(M)) {
  set.seed(SEED + k)
  beta <- coef(fit) + as.vector(rnorm(length(coef(fit))) %*% chol_v)
  u <- runif(sum(skip))
  eta <- as.vector(x_skip %*% beta)
  for (delta in DELTAS) {
    name <- sprintf("%+.1f", delta)
    dk <- d
    dk$attempt[skip] <- as.numeric(u < plogis(eta + delta))
    draws[[name]][, k] <- dk$attempt[skip]
    dsn <- year_aware_design(dk)
    est <- do.call(rbind, lapply(BOUND_QUANTITIES, function(qn) contrast_var(dk, dsn, qn)))
    per_imp[[length(per_imp) + 1]] <- cbind(scenario = paste0("delta_", name), imp = k, est)
  }
}
per_imp <- do.call(rbind, per_imp)
for (name in names(draws)) {
  f <- gzfile(sprintf("%s/delta_%s.csv.gz", DRAW_DIR, name), "w")
  write.csv(data.frame(row = which(skip), draws[[name]]), f, row.names = FALSE)
  close(f)
}
write_out(per_imp, "per_imputation")

pooled <- do.call(rbind, lapply(split(per_imp, list(per_imp$scenario, per_imp$quantity, per_imp$contrast), drop = TRUE),
                                function(x) cbind(x[1, c("scenario", "quantity", "contrast")], rubin(x))))
extremes <- do.call(rbind, lapply(c(none = 0, all = 1), function(v) {
  dk <- d
  dk$attempt[skip] <- v
  dsn <- year_aware_design(dk)
  out <- do.call(rbind, lapply(BOUND_QUANTITIES, function(qn) contrast_rows(dk, dsn, qn, eval(QUANTITIES[[qn]]$cond, dk))))
  cbind(scenario = if (v == 0) "no_skipper_attempted" else "every_skipper_attempted", out)
}))
bounds <- rbind(
  data.frame(pooled[, c("scenario", "quantity", "contrast", "est", "lo", "hi", "p")]),
  extremes[, c("scenario", "quantity", "contrast", "est", "lo", "hi", "p")]
)
bounds$pr <- exp(bounds$est); bounds$pr_lo <- exp(bounds$lo); bounds$pr_hi <- exp(bounds$hi)
write_out(bounds, "bounds")

# Summary ------------------------------------------------------------------------------
r <- rates[, c("group", "n_denominator", "n_events", "pct", "pct_lo", "pct_hi")]
r[4:6] <- lapply(r[4:6], round, 1)
cat("\n== Skipped the attempt item (weighted %)\n"); print(r, row.names = FALSE)
rc <- rate_con[, c("adjusted", "contrast", "pr", "pr_lo", "pr_hi", "p_holm")]
rc[3:6] <- lapply(rc[3:6], signif, 3)
cat("\n== Skip contrasts\n"); print(rc, row.names = FALSE)
pr <- profile[profile$group %in% c("overall", "white", "black", "male", "female"), c("quantity", "group", "status", "pct")]
pr$pct <- round(pr$pct, 1)
cat("\n== Skippers vs answerers (weighted %)\n")
print(reshape(pr, idvar = c("quantity", "group"), timevar = "status", direction = "wide"), row.names = FALSE)
b <- bounds[bounds$contrast %in% c("black vs white", "M vs F"), c("scenario", "quantity", "contrast", "pr", "pr_lo", "pr_hi")]
b[4:6] <- lapply(b[4:6], signif, 3)
cat("\n== Bounds (Black vs White, male vs female)\n"); print(b[order(b$quantity, b$contrast), ], row.names = FALSE)
