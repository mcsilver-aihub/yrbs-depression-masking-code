#!/usr/bin/env Rscript
# Build step 6: sensitivity analyses. Depression PR,
# quasipoisson, year-aware design, Rubin-pooled over the 20 imputations unless noted.
#
#   missing_excluded  : B0, B, A dropping students missing sex or race
#   sexid_2021_2025   : B0 and B in 2021-2025, without and with sexual identity
#   drop_2025_race    : B0 and A within each race group, 2013-2023 only
#   complete_case_B   : Model B on the never-imputed analytic file, complete case
#                       (single fit, no pooling)
#   lowmiss_B         : Model B keeping only selected items with < 20% missing in the
#                       never-imputed file
#
#   Rscript src/build/b06_sensitivity.R
# Writes reports/build/sensitivity_pooled.csv

source("src/build/design.R")
source("src/build/pool.R")

N_IMP <- as.integer(Sys.getenv("B06_M", "20"))
IMP_FILES <- sprintf("data/imputed/yrbs2025_imputed_m%02d.csv", seq_len(N_IMP))
ANALYTIC <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
FINAL_FILE <- "reports/build/final_items_checked.csv"
SEL_FILE <- "reports/build/lasso_selection_attempt.csv"
OUT_FILE <- "reports/build/sensitivity_pooled.csv"
RETAIN_PCT <- 80
LOWMISS <- 0.20
SEXID_YEARS <- c(2021, 2023, 2025)
DROP_YEAR <- 2025
EXPOSURE <- "sad_qn26"
ATTEMPT <- "suicideattempt_qn29"
DEMO <- c("sex", "race", "grade", "age", "year_f")
RACE_GROUPS <- c("white", "black", "hispanic", "other")
MISSING_LEVEL <- "Missing"

final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
sel <- read.csv(SEL_FILE)
items_B <- intersect(sel$variable[sel$pct >= RETAIN_PCT], included)
raw <- read_analytic(ANALYTIC)
items_low <- items_B[colMeans(is.na(raw[, items_B])) < LOWMISS]
B0 <- c(EXPOSURE, DEMO)
B <- c(B0, items_B)
A <- c(B, "thinksuicide_qn27", "plansuicide_qn28")

form <- function(x) as.formula(paste(bt(ATTEMPT), "~", paste(bt(x), collapse = " + ")))
usable <- function(x, d) x[vapply(x, function(v) v == EXPOSURE || length(unique(d[[v]])) > 1, logical(1))]

fit <- function(des, d, x, label) {
  m <- suppressWarnings(svyglm(form(usable(x, d)), design = des, family = quasipoisson()))
  check_nobs(m, nrow(d), label)
  data.frame(est = coef(m)[[EXPOSURE]], var = vcov(m)[EXPOSURE, EXPOSURE], df_design = degf(des))
}

domain <- function(des, d, keep, x, label) {
  fit(subset(des, keep), d[keep, ], x, label)
}

rows <- list()
add <- function(analysis, model, group, r, k) {
  rows[[length(rows) + 1]] <<- cbind(data.frame(analysis = analysis, model = model,
                                                group = group, imp = k), r)
}
for (k in seq_along(IMP_FILES)) {
  d <- read_analytic(IMP_FILES[k])
  des <- year_aware_design(d)
  known <- d$sex != MISSING_LEVEL & d$race != MISSING_LEVEL
  for (s in c("B0", "B", "A")) add("missing_excluded", s, "overall", domain(des, d, known, get(s), s), k)
  in_sid <- d$year %in% SEXID_YEARS
  d$sexid2_f <- relevel(factor(ifelse(is.na(d$sexid2), MISSING_LEVEL, d$sexid2)), ref = "Heterosexual")
  des <- year_aware_design(d)
  for (s in c("B0", "B")) {
    add("sexid_2021_2025", s, "without sexual identity", domain(des, d, in_sid, get(s), s), k)
    add("sexid_2021_2025", s, "with sexual identity", domain(des, d, in_sid, c(get(s), "sexid2_f"), s), k)
  }
  for (g in RACE_GROUPS) for (s in c("B0", "A")) {
    keep <- d$race == g & d$year != DROP_YEAR
    add("drop_2025_race", s, g, domain(des, d, keep, get(s), paste(s, g)), k)
  }
  add("lowmiss_B", "B", sprintf("%d of %d items", length(items_low), length(items_B)),
      fit(des, d, c(B0, items_low), "lowmiss"), k)
  cat(sprintf("imputation %d done\n", k))
}
per_imp <- do.call(rbind, rows)
keys <- unique(per_imp[, c("analysis", "model", "group")])
pooled <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
  k <- keys[i, ]
  x <- per_imp[per_imp$analysis == k$analysis & per_imp$model == k$model & per_imp$group == k$group, ]
  cbind(k, rubin(x), n_imp = nrow(x))
}))

cc <- raw[complete.cases(raw[, c(ATTEMPT, B)]), ]
cc_fit <- fit(year_aware_design(cc), cc, B, "complete case")
pooled <- rbind(pooled, cbind(data.frame(analysis = "complete_case_B", model = "B",
                                         group = sprintf("n = %d", nrow(cc))),
                              rubin(cc_fit), n_imp = 0))
pooled$pr <- exp(pooled$est); pooled$pr_lo <- exp(pooled$lo); pooled$pr_hi <- exp(pooled$hi)
write.csv(pooled, OUT_FILE, row.names = FALSE)
show <- pooled[, c("analysis", "model", "group", "pr", "pr_lo", "pr_hi")]
show[4:6] <- lapply(show[4:6], round, 3)
print(show, row.names = FALSE)
