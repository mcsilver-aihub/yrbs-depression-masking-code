#!/usr/bin/env Rscript
# Build step 5: survey regression on the 20 imputations, pooled by Rubin's rules.
#
# Year-aware design (design.R). Sex and race keep Missing levels; references F, white.
# Specifications, depression = sad_qn26:
#   crude : attempt ~ depression
#   B0    : + sex + race + grade + age + survey year
#   B     : B0 + attempt-run LASSO items (>= 80%, final_items.csv included)
#   A     : B + ideation + planning
#   C     : ideation ~ depression + sex + race + grade + age + year + ideation-run items
# Scales: PR (quasipoisson, primary) and OR (quasibinomial, secondary).
# Subgroups (Figure 2): B0 and A within race4 groups, sex groups
# and the descriptive AI/AN race7 domain, via subset() domain estimation.
# Interactions: depression x group on the PR scale, B0 and A, each race
# group vs White and Male vs Female; Holm adjustment across the four contrasts
# within each specification.
# E-value from the Model B PR (PR is the primary measure, not the OR).
# Masking ratios, RERI and g-computed risks need replicate CIs: b05b_bootstrap.R.
#
#   Rscript src/build/b05_regression.R
# Writes reports/build/regression_pooled.csv and regression_per_imputation.csv

source("src/build/design.R")
source("src/build/pool.R")

N_IMP <- as.integer(Sys.getenv("B05_M", "20"))  # override only for a smoke test
IMP_FILES <- sprintf("data/imputed/yrbs2025_imputed_m%02d.csv", seq_len(N_IMP))
FINAL_FILE <- "reports/build/final_items_checked.csv"  # after the observed-cycles rule (b04c)
SEL_FILES <- c(attempt = "reports/build/lasso_selection_attempt.csv",
               ideation = "reports/build/lasso_selection_ideation.csv")
OUT_POOLED <- "reports/build/regression_pooled.csv"
OUT_PER_IMP <- "reports/build/regression_per_imputation.csv"
RETAIN_PCT <- 80
EXPOSURE <- "sad_qn26"
ATTEMPT <- "suicideattempt_qn29"
IDEATION <- "thinksuicide_qn27"
PLANNING <- "plansuicide_qn28"
DEMO <- c("sex", "race", "grade", "age", "year_f")
RACE_GROUPS <- c("white", "black", "hispanic", "other")
SEX_GROUPS <- c("F", "M")
AIAN <- "AI/AN"
RSE_LIMIT <- 0.30

final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
selected <- function(tag) {
  s <- read.csv(SEL_FILES[[tag]])
  intersect(s$variable[s$pct >= RETAIN_PCT], included)
}
SPECS <- list(
  crude = list(y = ATTEMPT, x = EXPOSURE),
  B0 = list(y = ATTEMPT, x = c(EXPOSURE, DEMO)),
  B = list(y = ATTEMPT, x = c(EXPOSURE, DEMO, selected("attempt"))),
  A = list(y = ATTEMPT, x = c(EXPOSURE, DEMO, selected("attempt"), IDEATION, PLANNING)),
  C = list(y = IDEATION, x = c(EXPOSURE, DEMO, selected("ideation"))),
  A0 = list(y = ATTEMPT, x = c(EXPOSURE, DEMO, IDEATION, PLANNING))  # AI/AN fallback
)
MAIN_SPECS <- c("crude", "B0", "B", "A", "C")
FAMILIES <- list(PR = quasipoisson(), OR = quasibinomial())

quote_term <- function(v) ifelse(grepl(":", v), v, bt(v))  # keep a:b as an interaction
form <- function(y, x) as.formula(paste(bt(y), "~", paste(quote_term(x), collapse = " + ")))

fit_coef <- function(design, spec, family, term, n_expected, label) {
  m <- suppressWarnings(svyglm(form(spec$y, spec$x), design = design, family = family))
  check_nobs(m, n_expected, label)
  c(est = coef(m)[[term]], var = vcov(m)[term, term], df = degf(design))
}

# Drop a covariate that is constant inside a domain (for example sex within a sex group).
spec_in <- function(spec, d) {
  keep <- vapply(spec$x, function(v) v == EXPOSURE || length(unique(d[[v]])) > 1, logical(1))
  list(y = spec$y, x = spec$x[keep])
}

interaction_coef <- function(des, d, spec_name, group_var, level, ref, family) {
  pair <- d[[group_var]] %in% c(level, ref)
  sub <- subset(des, pair)
  sub <- eval(bquote(update(sub, groupf = as.integer(.(as.name(group_var)) == .(level)))))
  # The grouping variable is collinear with groupf inside the pair, so it is dropped.
  spec <- spec_in(SPECS[[spec_name]], d[pair, ])
  spec$x <- c(setdiff(spec$x, group_var), "groupf", paste0(EXPOSURE, ":groupf"))
  fit_coef(sub, spec, family, paste0(EXPOSURE, ":groupf"), sum(pair),
           paste(spec_name, group_var, level))
}

# Additive interaction, each race vs White, B0 covariates, delta method.
# The group indicator is named blackf for Black, as in the original build.
reri_coef <- function(des, d, g) {
  pair <- d$race %in% c(g, "white")
  ind <- if (g == "black") "blackf" else paste0(g, "f")
  sub <- subset(des, pair)
  sub$variables[[ind]] <- as.integer(sub$variables$race == g)
  spec <- spec_in(SPECS$B0, d[pair, ])
  x <- c(setdiff(spec$x, "race"), ind, paste0(EXPOSURE, ":", ind))
  m <- suppressWarnings(svyglm(form(ATTEMPT, x), design = sub, family = quasipoisson()))
  check_nobs(m, sum(pair), paste("RERI", g))
  contrast <- substitute(exp(a + b + ab) - exp(a) - exp(b) + 1,
                         list(a = as.name(EXPOSURE), b = as.name(ind),
                              ab = as.name(paste0(EXPOSURE, ":", ind))))
  r <- svycontrast(m, contrast)
  c(est = as.numeric(r), var = as.numeric(attr(r, "var")), df = degf(sub))
}

rows <- list()
add <- function(k, scale, model, group, quantity, r) {
  rows[[length(rows) + 1]] <<- data.frame(imp = k, scale = scale, model = model, group = group,
                                          quantity = quantity, est = r[["est"]],
                                          var = r[["var"]], df_design = r[["df"]])
}

for (k in seq_along(IMP_FILES)) {
  d <- read_analytic(IMP_FILES[k])
  des <- year_aware_design(d)
  for (scale in names(FAMILIES)) {
    fam <- FAMILIES[[scale]]
    for (s in MAIN_SPECS) {
      add(k, scale, s, "overall", "depression", fit_coef(des, SPECS[[s]], fam, EXPOSURE, nrow(d), s))
    }
    for (s in c("B0", "A")) {
      for (g in RACE_GROUPS) {
        in_g <- d$race == g
        add(k, scale, s, g, "depression",
            fit_coef(subset(des, in_g), spec_in(SPECS[[s]], d[in_g, ]), fam, EXPOSURE, sum(in_g), paste(s, g)))
      }
      for (g in SEX_GROUPS) {
        in_g <- d$sex == g
        add(k, scale, s, paste0("sex_", g), "depression",
            fit_coef(subset(des, in_g), spec_in(SPECS[[s]], d[in_g, ]), fam, EXPOSURE, sum(in_g), paste(s, g)))
      }
      in_g <- d$race7 == AIAN
      add(k, scale, s, "race7_AI/AN", "depression",
          fit_coef(subset(des, in_g), spec_in(SPECS[[s]], d[in_g, ]), fam, EXPOSURE, sum(in_g), paste(s, AIAN)))
      for (g in setdiff(RACE_GROUPS, "white")) {
        add(k, scale, s, paste(g, "vs white"), "interaction",
            interaction_coef(des, d, s, "race", g, "white", fam))
      }
      add(k, scale, s, "M vs F", "interaction", interaction_coef(des, d, s, "sex", "M", "F", fam))
    }
    in_g <- d$race7 == AIAN
    add(k, scale, "A0", "race7_AI/AN", "depression",
        fit_coef(subset(des, in_g), spec_in(SPECS$A0, d[in_g, ]), fam, EXPOSURE, sum(in_g), "A0 AI/AN"))
    if (scale == "PR") {
      for (g in setdiff(RACE_GROUPS, "white")) {
        add(k, scale, "B0", paste(g, "vs white"), "RERI", reri_coef(des, d, g))
      }
    }
  }
  cat(sprintf("imputation %d done\n", k))
}
per_imp <- do.call(rbind, rows)
write.csv(per_imp, OUT_PER_IMP, row.names = FALSE)

keys <- unique(per_imp[, c("scale", "model", "group", "quantity")])
pooled <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
  k <- keys[i, ]
  x <- per_imp[per_imp$scale == k$scale & per_imp$model == k$model &
                 per_imp$group == k$group & per_imp$quantity == k$quantity, ]
  cbind(k, rubin(x))
}))
pooled$ratio <- exp(pooled$est); pooled$ratio_lo <- exp(pooled$lo); pooled$ratio_hi <- exp(pooled$hi)
is_reri <- pooled$quantity == "RERI"
pooled[is_reri, c("ratio", "ratio_lo", "ratio_hi")] <- NA  # RERI is additive: read est/lo/hi
pooled$rse_log <- pooled$se / abs(pooled$est)
# Reliability flag (RSE > 30%), defined only for the AI/AN domain (relative SE of the
# log PR is not meaningful near PR = 1 elsewhere).
pooled$unreliable <- ifelse(pooled$group == "race7_AI/AN", pooled$rse_log > RSE_LIMIT, NA)
pooled$p_holm <- NA
is_int <- pooled$quantity == "interaction"
for (sc in names(FAMILIES)) for (s in c("B0", "A")) {
  j <- is_int & pooled$scale == sc & pooled$model == s
  pooled$p_holm[j] <- p.adjust(pooled$p[j], method = "holm")
}
j <- pooled$quantity == "RERI"  # Holm across the three race RERIs
pooled$p_holm[j] <- p.adjust(pooled$p[j], method = "holm")
evalue <- function(rr) { rr <- ifelse(rr < 1, 1 / rr, rr); ifelse(rr <= 1, 1, rr + sqrt(rr * (rr - 1))) }
pooled$evalue <- NA
j <- pooled$scale == "PR" & pooled$model == "B" & pooled$group == "overall"
pooled$evalue[j] <- evalue(pooled$ratio[j])
pooled$evalue_ci <- NA
pooled$evalue_ci[j] <- evalue(pooled$ratio_lo[j])
write.csv(pooled, OUT_POOLED, row.names = FALSE)

show <- pooled[pooled$scale == "PR", c("model", "group", "quantity", "ratio", "ratio_lo",
                                        "ratio_hi", "p", "p_holm", "fmi", "unreliable")]
num <- vapply(show, is.numeric, logical(1))
show[num] <- lapply(show[num], signif, 4)
print(show, row.names = FALSE)
cat(sprintf("E-value (Model B PR): %.2f; at CI bound %.2f\n",
            pooled$evalue[j], pooled$evalue_ci[j]))
