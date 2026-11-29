# Shared survey-design helpers for the build. Source, do not run.
#
#   read_analytic(path)   reads a build CSV with "" and NA as missing, adds the
#                         explicit "Missing" level for sex and race and
#                         factor year, and checks no required column is NA.
#   prepare_analytic(d)   the same coding for a data frame already in memory
#                         (read_analytic = read.csv + prepare_analytic).
#   year_aware_design(d)  svydesign with strata = year x stratum and
#                         PSU = year x stratum x PSU, both as factors.
#   check_nobs(m, n)      stops unless a fitted model used exactly n rows.
#
#   bt(x)                 backtick-quotes names for formulas (8hoursleep_qn85
#                         is not syntactic; names are read unchanged).
#
# Factors matter: with survey.lonely.psu = "adjust", character strata are coerced
# by as.numeric(), silently giving NA and infinite standard errors.

suppressMessages(library(survey))
options(survey.lonely.psu = "adjust")

MISSING_LEVEL <- "Missing"
SEX_REF <- "F"
RACE_REF <- "white"
DESIGN_COLS <- c("weight", "strata_y", "psu_y", "year")

read_analytic <- function(path) {
  d <- tryCatch(read.csv(path, na.strings = c("", "NA"), check.names = FALSE),
                error = function(e) stop("Cannot read ", path, ": ", conditionMessage(e)))
  prepare_analytic(d, path)
}

prepare_analytic <- function(d, label = "data") {
  if (anyNA(d[, DESIGN_COLS])) stop(label, ": missing design values")
  d$sex <- relevel(factor(ifelse(is.na(d$sex), MISSING_LEVEL, d$sex)), ref = SEX_REF)
  d$race <- relevel(factor(ifelse(is.na(d$race), MISSING_LEVEL, d$race)), ref = RACE_REF)
  d$year_f <- factor(d$year)
  d$strata_y <- factor(d$strata_y)
  d$psu_y <- factor(d$psu_y)
  d
}

year_aware_design <- function(d) {
  if (!is.factor(d$strata_y) || !is.factor(d$psu_y)) stop("design labels must be factors")
  svydesign(ids = ~psu_y, strata = ~strata_y, weights = ~weight, data = d, nest = TRUE)
}

check_nobs <- function(model, n, label) {
  if (nobs(model) != n) stop(label, ": model used ", nobs(model), " rows, expected ", n)
  invisible(TRUE)
}

bt <- function(x) paste0("`", x, "`")
