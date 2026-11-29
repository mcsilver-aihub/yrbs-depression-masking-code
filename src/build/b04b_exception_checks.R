# Build step 4b, second route: R survey PRs on the extracts b04b_exception_checks.py
# writes (run that first). Same Model B specification; year-aware design as factors.
#   Rscript src/build/b04b_exception_checks.R
# Writes reports/build/exception_checks_survey.csv

source("src/build/design.R")

FINAL_FILE <- "reports/build/final_items.csv"
SEL_FILE <- "reports/build/lasso_selection_attempt.csv"
OUT_FILE <- "reports/build/exception_checks_survey.csv"
RETAIN_PCT <- 80
OUTCOME <- "suicideattempt_qn29"
EXPOSURE <- "sad_qn26"
DEMO <- c("sex", "race", "grade", "age", "year_f")

final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
sel <- read.csv(SEL_FILE)
covs_all <- intersect(sel$variable[sel$pct >= RETAIN_PCT], included)
exceptions <- final$item[grepl("^included: partial-cycle exception", final$final_status)]

rows <- lapply(exceptions, function(item) {
  cc <- read_analytic(sprintf("data/analytical_datasets/b04b_%s.csv", item))
  covs <- setdiff(covs_all, item)
  des <- year_aware_design(cc)
  f <- as.formula(paste(OUTCOME, "~", paste(bt(c(item, EXPOSURE, DEMO, covs)), collapse = " + ")))
  m <- suppressWarnings(svyglm(f, design = des, family = quasipoisson()))
  check_nobs(m, nrow(cc), item)
  ci <- confint(m)
  data.frame(item = item, n = nobs(m), df = degf(des),
             item_pr = exp(coef(m)[[item]]), item_lo = exp(ci[item, 1]), item_hi = exp(ci[item, 2]),
             depression_pr = exp(coef(m)[[EXPOSURE]]))
})
out <- do.call(rbind, rows)
write.csv(out, OUT_FILE, row.names = FALSE)
num <- vapply(out, is.numeric, logical(1)); out[num] <- lapply(out[num], round, 3)
print(out, row.names = FALSE)
