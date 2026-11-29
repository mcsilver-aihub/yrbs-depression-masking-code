#!/usr/bin/env Rscript
# Build step 12a: robustness of the b11a screening-pathway findings.
#
# Never-imputed analytic file, year-aware design, domains by subset() on the full
# design; quantities and contrasts as in b11a (pathways_defs.R).
#   1 injury    : among attempters with QN30 answered, weighted % whose attempt was
#                 treated by a doctor or nurse, by ideation status and group; PR of
#                 injury, no ideation vs ideation, within each group
#   2 excluded  : every b11a percentage and contrast without students endorsing
#                 HARD_CUTS or more of six rare drug items (implausible responders)
#   3 adjusted  : every b11a contrast with age, grade and survey year, plus sex (race
#                 contrasts) or race (sex contrast)
#   4 by year   : the two headline quantities by survey year and group; per-year PRs;
#                 design-based Wald test of group x year (regTermTest)
#
#   Rscript src/build/b12a_robustness.R
# Writes reports/build/robust_*.csv

source("src/build/design.R")
source("src/build/pathways_defs.R")

OUT <- "reports/build/robust_%s.csv"
INJURY <- "suicideatt_injury_qn30"
HARD_ITEMS <- c("cocaineuse_qn50", "inhalantuse_qn51", "heroinuse_qn52", "methuse_qn53",
                "ecstasyuse_qn54", "ivdruguse_qn55")
HARD_CUTS <- c(4, 3)
ADJUST_RACE <- c("age", "grade", "year_f", "sex")
ADJUST_SEX <- c("age", "grade", "year_f", "race")
YEAR_QUANTITIES <- c("no_ideation_given_attempt", "attempt_given_no_ideation")
YEAR_GROUPS <- c("white", "black", "hispanic", "other", "female", "male")

d <- pathways_data()
d$injury <- d[[INJURY]]
d$hard_count <- rowSums(d[HARD_ITEMS] == 1, na.rm = TRUE)
des <- year_aware_design(d)
write_out <- function(x, name) write.csv(x, sprintf(OUT, name), row.names = FALSE)

# 1. Injury validity ---------------------------------------------------------------
answered <- d$attempt == 1 & !is.na(d$injury)
injury_prev <- do.call(rbind, lapply(names(GROUPS), function(gn) {
  g <- eval(GROUPS[[gn]], d)
  rbind(prevalence_row(d, des, "injury", answered & d$ideation == 1 & g, "injury_given_attempt_ideation", gn),
        prevalence_row(d, des, "injury", answered & d$ideation == 0 & g, "injury_given_attempt_no_ideation", gn))
}))
injury_pr <- do.call(rbind, lapply(names(GROUPS), function(gn) {
  keep <- answered & eval(GROUPS[[gn]], d)
  m <- svyglm(injury ~ no_ideation, design = subset(des, keep), family = quasipoisson())
  check_nobs(m, sum(keep), paste("injury", gn))
  ci <- confint(m, df = degf(m$survey.design))["no_ideation", ]
  data.frame(group = gn, est = coef(m)[["no_ideation"]], lo = ci[[1]], hi = ci[[2]],
             p = summary(m)$coefficients["no_ideation", 4])
}))
injury_pr$pr <- exp(injury_pr$est); injury_pr$pr_lo <- exp(injury_pr$lo); injury_pr$pr_hi <- exp(injury_pr$hi)
write_out(injury_prev, "injury_prevalence")
write_out(injury_pr, "injury_contrasts")
cat(sprintf("injury item answered by %d of %d attempters\n", sum(answered), sum(d$attempt == 1)))

# 2. Implausible responders excluded -------------------------------------------------
flags <- do.call(rbind, lapply(HARD_CUTS, function(k) {
  d$flag <- as.numeric(d$hard_count >= k)
  fdes <- year_aware_design(d)
  do.call(rbind, lapply(names(GROUPS), function(gn) {
    cbind(cut = k, prevalence_row(d, fdes, "flag", eval(GROUPS[[gn]], d), "flagged", gn))
  }))
}))
write_out(flags, "flag_rates")
excluded <- lapply(HARD_CUTS, function(k) {
  valid <- d$hard_count < k
  prev <- do.call(rbind, lapply(names(QUANTITIES), function(qn) {
    q <- QUANTITIES[[qn]]
    do.call(rbind, lapply(names(GROUPS), function(gn) {
      prevalence_row(d, des, q$y, eval(q$cond, d) & eval(GROUPS[[gn]], d) & valid, qn, gn)
    }))
  }))
  con <- do.call(rbind, lapply(names(QUANTITIES), function(qn) {
    contrast_rows(d, des, qn, eval(QUANTITIES[[qn]]$cond, d) & valid)
  }))
  list(prev = cbind(cut = k, prev), con = cbind(cut = k, con))
})
write_out(do.call(rbind, lapply(excluded, `[[`, "prev")), "excluded_prevalence")
write_out(do.call(rbind, lapply(excluded, `[[`, "con")), "excluded_contrasts")

# 3. Adjusted contrasts ----------------------------------------------------------------
adjusted <- do.call(rbind, lapply(names(QUANTITIES), function(qn) {
  contrast_rows(d, des, qn, eval(QUANTITIES[[qn]]$cond, d), ADJUST_RACE, ADJUST_SEX)
}))
write_out(adjusted, "adjusted_contrasts")

# 4. Stability over time ---------------------------------------------------------------
years <- sort(unique(d$year))
by_year_prev <- do.call(rbind, lapply(YEAR_QUANTITIES, function(qn) {
  q <- QUANTITIES[[qn]]
  do.call(rbind, lapply(years, function(y) {
    do.call(rbind, lapply(YEAR_GROUPS, function(gn) {
      keep <- eval(q$cond, d) & eval(GROUPS[[gn]], d) & d$year == y
      cbind(year = y, prevalence_row(d, des, q$y, keep, qn, gn))
    }))
  }))
}))
by_year_con <- do.call(rbind, lapply(YEAR_QUANTITIES, function(qn) {
  do.call(rbind, lapply(years, function(y) {
    cbind(year = y, contrast_rows(d, des, qn, eval(QUANTITIES[[qn]]$cond, d) & d$year == y))
  }))
}))
interaction <- do.call(rbind, lapply(YEAR_QUANTITIES, function(qn) {
  q <- QUANTITIES[[qn]]
  cond <- eval(q$cond, d)
  do.call(rbind, lapply(list(c("race4", "race_known"), c("sex2", "sex_known")), function(v) {
    keep <- cond & d[[v[2]]] == 1
    m <- svyglm(as.formula(paste(q$y, "~", v[1], "* year_f")), design = subset(des, keep),
                family = quasipoisson())
    check_nobs(m, sum(keep), paste(qn, v[1], "x year"))
    w <- regTermTest(m, as.formula(paste0("~", v[1], ":year_f")))
    data.frame(quantity = qn, term = paste0(v[1], ":year"), f = as.numeric(w$Ftest),
               df_num = w$df, df_den = w$ddf, p = as.numeric(w$p))
  }))
}))
write_out(by_year_prev, "by_year_prevalence")
write_out(by_year_con, "by_year_contrasts")
write_out(interaction, "interaction_tests")

# Summary ------------------------------------------------------------------------------
fmt <- function(x) {
  x <- x[, c(intersect(c("cut", "year"), names(x)), "quantity", "contrast", "pr", "pr_lo", "pr_hi", "p_holm")]
  x[c("pr", "pr_lo", "pr_hi", "p_holm")] <- lapply(x[c("pr", "pr_lo", "pr_hi", "p_holm")], signif, 3)
  x
}
cat("\n== Injury among attempters (weighted %), by ideation\n")
ip <- injury_prev[injury_prev$group %in% c("overall", "white", "black", "hispanic", "other", "female", "male"),
                  c("quantity", "group", "n_denominator", "pct", "pct_lo", "pct_hi")]
ip[4:6] <- lapply(ip[4:6], round, 1); print(ip, row.names = FALSE)
ir <- injury_pr; ir[c("pr", "pr_lo", "pr_hi", "p")] <- lapply(ir[c("pr", "pr_lo", "pr_hi", "p")], signif, 3)
print(ir[c("group", "pr", "pr_lo", "pr_hi", "p")], row.names = FALSE)
cat("\n== Flag rates (weighted %)\n")
fr <- flags[, c("cut", "group", "n_events", "pct")]; fr$pct <- round(fr$pct, 2); print(fr, row.names = FALSE)
cat("\n== Contrasts, implausible responders excluded (4+)\n")
print(fmt(excluded[[1]]$con), row.names = FALSE)
cat("\n== Adjusted contrasts\n"); print(fmt(adjusted), row.names = FALSE)
cat("\n== Group x year interaction tests\n"); print(interaction, row.names = FALSE)
cat("\n== Black vs White and male vs female by year\n")
print(fmt(by_year_con[by_year_con$contrast %in% c("black vs white", "M vs F"), ]), row.names = FALSE)
