#!/usr/bin/env Rscript
# Build step 8a: descriptive statistics for Table 1 and Table 3, from the
# never-imputed 2013-2025 analytic file (every variable used here is complete or has
# an explicit Missing level). Year-aware design. All percentages weighted with
# 95% CIs (svyciprop, logit method); counts unweighted (STROBE 14).
#
#   Table 1 rows : sex, race (race4 + Missing), AI/AN (race7), grade, age,
#                  survey year, depression, ideation, attempt
#     columns    : unweighted n, weighted % of sample, weighted attempt prevalence
#   Table 3 col  : weighted % of attempters reporting no ideation, by race and sex
#
#   Rscript src/build/b08_descriptives.R
# Writes reports/build/table1_descriptives.csv and table3_no_ideation.csv

source("src/build/design.R")

ANALYTIC <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
OUT_T1 <- "reports/build/table1_descriptives.csv"
OUT_T3 <- "reports/build/table3_no_ideation.csv"
PERCENT <- 100
ATTEMPT <- "suicideattempt_qn29"
IDEATION <- "thinksuicide_qn27"
ROW_VARS <- c("sex", "race", "aian", "grade", "age_group", "year_f", "depression", "ideation", "attempt")
AGE_BANDS <- c(-Inf, 14, 15, 16, 17, Inf)
AGE_LABELS <- c("14 or younger", "15", "16", "17", "18 or older")

d <- read_analytic(ANALYTIC)
d$aian <- factor(ifelse(d$race7 == "AI/AN", "AI/AN (race7)", "Not AI/AN"))
d$grade <- factor(d$grade)
d$age_group <- cut(d$age, AGE_BANDS, labels = AGE_LABELS)
d$depression <- factor(ifelse(d$sad_qn26 == 1, "Yes", "No"))
d$ideation <- factor(ifelse(d[[IDEATION]] == 1, "Yes", "No"))
d$attempt <- factor(ifelse(d[[ATTEMPT]] == 1, "Yes", "No"))
d$no_ideation <- as.numeric(d[[IDEATION]] == 0)
des <- year_aware_design(d)

ci_prop <- function(formula, design) {
  r <- svyciprop(formula, design, method = "logit")
  c(est = PERCENT * as.numeric(r), lo = PERCENT * attr(r, "ci")[[1]], hi = PERCENT * attr(r, "ci")[[2]])
}

rows <- list(data.frame(variable = "Overall", level = "All", n = nrow(d),
                        pct = PERCENT, pct_lo = NA, pct_hi = NA,
                        t(ci_prop(as.formula(paste0("~", ATTEMPT)), des)) |>
                          as.data.frame() |> setNames(c("attempt_pct", "attempt_lo", "attempt_hi"))))
for (v in ROW_VARS) {
  for (lev in levels(d[[v]])) {
    in_lev <- d[[v]] == lev
    share <- ci_prop(as.formula(sprintf("~I(%s == '%s')", v, lev)), des)
    # Attempt prevalence within the attempt rows is 0 or 100 by definition and the
    # logit CI cannot converge there, so it is left empty (Table 1 shows it blank).
    att <- if (v == "attempt") c(est = NA, lo = NA, hi = NA) else
      ci_prop(as.formula(paste0("~", ATTEMPT)), subset(des, in_lev))
    rows[[length(rows) + 1]] <- data.frame(variable = v, level = lev, n = sum(in_lev),
                                           pct = share[["est"]], pct_lo = share[["lo"]], pct_hi = share[["hi"]],
                                           attempt_pct = att[["est"]], attempt_lo = att[["lo"]],
                                           attempt_hi = att[["hi"]])
  }
}
t1 <- do.call(rbind, rows)
write.csv(t1, OUT_T1, row.names = FALSE)

groups <- list(overall = quote(TRUE), white = quote(race == "white"), black = quote(race == "black"),
               hispanic = quote(race == "hispanic"), other = quote(race == "other"),
               `race7_AI/AN` = quote(race7 == "AI/AN"), sex_F = quote(sex == "F"), sex_M = quote(sex == "M"))
t3 <- do.call(rbind, lapply(names(groups), function(g) {
  keep <- eval(groups[[g]], d) & d[[ATTEMPT]] == 1
  r <- ci_prop(~no_ideation, subset(des, keep))
  data.frame(group = g, attempters = sum(keep), no_ideation_pct = r[["est"]],
             no_ideation_lo = r[["lo"]], no_ideation_hi = r[["hi"]])
}))
write.csv(t3, OUT_T3, row.names = FALSE)
num <- vapply(t1, is.numeric, logical(1)); t1[num] <- lapply(t1[num], round, 1)
print(t1, row.names = FALSE)
num <- vapply(t3, is.numeric, logical(1)); t3[num] <- lapply(t3[num], round, 1)
print(t3, row.names = FALSE)
