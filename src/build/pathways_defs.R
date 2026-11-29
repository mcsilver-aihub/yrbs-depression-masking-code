# Shared definitions for the screening-pathway steps (b11a, b12a).
# Source, do not run. Needs design.R sourced first.

PATHWAYS_ANALYTIC <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
PERCENT <- 100
MIN_EVENTS <- 30
RACE_GROUPS <- c("white", "black", "hispanic", "other")
SEX_GROUPS <- c("F", "M")

# quantity -> outcome column and conditioning domain (evaluated on the data frame)
QUANTITIES <- list(
  no_ideation_given_attempt = list(y = "no_ideation", cond = quote(attempt == 1)),
  attempt_given_ideation = list(y = "attempt", cond = quote(ideation == 1)),
  attempt_given_no_ideation = list(y = "attempt", cond = quote(ideation == 0)),
  attempt_given_neither = list(y = "attempt", cond = quote(ideation == 0 & dep == 0)),
  attempt_given_dep_no_ideation = list(y = "attempt", cond = quote(ideation == 0 & dep == 1)),
  no_plan_given_attempt = list(y = "no_plan", cond = quote(attempt == 1)),
  dep_given_attempt_no_ideation = list(y = "dep", cond = quote(attempt == 1 & ideation == 0))
)
GROUPS <- list(overall = quote(TRUE), white = quote(race == "white"),
               black = quote(race == "black"), hispanic = quote(race == "hispanic"),
               other = quote(race == "other"), aian = quote(aian == 1),
               female = quote(sex == "F"), male = quote(sex == "M"))

# The analytic file with the pathway indicators and known-group factors added.
pathways_data <- function(path = PATHWAYS_ANALYTIC) {
  d <- read_analytic(path)
  d$attempt <- d$suicideattempt_qn29
  d$ideation <- d$thinksuicide_qn27
  d$plan <- d$plansuicide_qn28
  d$dep <- d$sad_qn26
  d$no_ideation <- 1 - d$ideation
  d$no_plan <- 1 - d$plan
  d$aian <- as.numeric(!is.na(d$race7) & d$race7 == "AI/AN")
  d$race_known <- as.numeric(d$race %in% RACE_GROUPS)
  d$sex_known <- as.numeric(d$sex %in% SEX_GROUPS)
  d$race4 <- relevel(factor(ifelse(d$race %in% RACE_GROUPS, as.character(d$race), NA)), ref = "white")
  d$sex2 <- relevel(factor(ifelse(d$sex %in% SEX_GROUPS, as.character(d$sex), NA)), ref = "F")
  d
}

# One survey-weighted percentage (logit CI) of y among rows in keep.
prevalence_row <- function(d, des, y, keep, quantity, group) {
  keep <- rep_len(keep, nrow(d))  # the overall group evaluates to a single TRUE
  r <- svyciprop(as.formula(paste0("~", y)), subset(des, keep), method = "logit")
  ci <- attr(r, "ci")
  events <- sum(d[[y]][keep] == 1)
  data.frame(quantity = quantity, group = group, n_denominator = sum(keep), n_events = events,
             pct = PERCENT * as.numeric(r), pct_lo = PERCENT * ci[[1]], pct_hi = PERCENT * ci[[2]],
             few_events = events < MIN_EVENTS)
}

# Race (vs White) and sex (male vs female) PRs for one quantity, quasipoisson in the
# conditioning domain, optional extra covariates; Holm across the four contrasts.
contrast_rows <- function(d, des, qn, cond, adjust_race = character(0), adjust_sex = character(0)) {
  q <- QUANTITIES[[qn]]
  fits <- list(
    race = list(term = "race4", keep = cond & d$race_known == 1,
                levels = c("black", "hispanic", "other"), ref = "white", adj = adjust_race),
    sex = list(term = "sex2", keep = cond & d$sex_known == 1, levels = "M", ref = "F",
               adj = adjust_sex)
  )
  out <- do.call(rbind, lapply(fits, function(f) {
    rhs <- paste(c(f$term, f$adj), collapse = " + ")
    m <- svyglm(as.formula(paste(q$y, "~", rhs)), design = subset(des, f$keep),
                family = quasipoisson())
    check_nobs(m, sum(f$keep), paste(qn, f$term))
    terms <- paste0(f$term, f$levels)
    ci <- confint(m, df = degf(m$survey.design))[terms, , drop = FALSE]
    data.frame(quantity = qn, contrast = paste(f$levels, "vs", f$ref),
               est = coef(m)[terms], lo = ci[, 1], hi = ci[, 2],
               p = summary(m)$coefficients[terms, 4], row.names = NULL)
  }))
  out$p_holm <- p.adjust(out$p, method = "holm")
  out$pr <- exp(out$est); out$pr_lo <- exp(out$lo); out$pr_hi <- exp(out$hi)
  out
}
