#!/usr/bin/env Rscript
# Build step 10b: is item nonresponse associated with attempt and depression?
#
# Outcome: any nonresponse among Model B's 21 items in cycles that fielded them
# (flag written by b10a_missingness.py, same row order as the analytic file).
# Survey-weighted Poisson (quasipoisson, year-aware design): PRs with 95% CIs for
# attempt, depression, sex, race/ethnicity, grade, age and survey year.
# Every point estimate must equal the statsmodels route from b10a to 1e-6.
#
#   Rscript src/build/b10b_missingness_assoc.R
# Writes reports/build/missingness_assoc_survey.csv

source("src/build/design.R")

ANALYTIC <- "data/analytical_datasets/yrbs_analytic_2013_2025.csv"
FLAGS <- "data/analytical_datasets/missingness_flags.csv"
PY_FILE <- "reports/build/missingness_assoc_statsmodels.csv"
OUT_FILE <- "reports/build/missingness_assoc_survey.csv"
TOLERANCE <- 1e-6

d <- read_analytic(ANALYTIC)
flags <- read.csv(FLAGS)
if (nrow(flags) != nrow(d)) stop("flag rows ", nrow(flags), " vs analytic ", nrow(d))
d$any_nonresponse <- flags$any_nonresponse
des <- year_aware_design(d)
m <- svyglm(any_nonresponse ~ suicideattempt_qn29 + sad_qn26 + sex + race + grade + age + year_f,
            design = des, family = quasipoisson())
check_nobs(m, nrow(d), "nonresponse model")
ci <- confint(m, df = degf(des))
out <- data.frame(term = names(coef(m)), est = coef(m), lo = ci[, 1], hi = ci[, 2],
                  pr = exp(coef(m)), pr_lo = exp(ci[, 1]), pr_hi = exp(ci[, 2]),
                  p = summary(m)$coefficients[, 4], row.names = NULL)

# Map statsmodels term names onto R's and compare point estimates.
py <- read.csv(PY_FILE)
py$term <- gsub("^C\\(sex, Treatment\\('F'\\)\\)\\[T\\.(.*)\\]$", "sex\\1", py$term)
py$term <- gsub("^C\\(race, Treatment\\('white'\\)\\)\\[T\\.(.*)\\]$", "race\\1", py$term)
py$term <- gsub("^C\\(year\\)\\[T\\.(.*)\\]$", "year_f\\1", py$term)
py$term[py$term == "Intercept"] <- "(Intercept)"
both <- merge(out, py, by = "term")
if (nrow(both) != nrow(out)) stop("matched ", nrow(both), " of ", nrow(out), " terms")
worst <- max(abs(both$est - both$est_py))
write.csv(out, OUT_FILE, row.names = FALSE)
show <- out[out$term %in% c("suicideattempt_qn29", "sad_qn26"), c("term", "pr", "pr_lo", "pr_hi", "p")]
show[, 2:5] <- round(show[, 2:5], 3)
print(show, row.names = FALSE)
cat(sprintf("statsmodels vs R survey: max |log difference| %.1e over %d terms\n", worst, nrow(both)))
if (worst > TOLERANCE) stop("routes disagree")
cat("ALL ROUTES AGREE\n")
