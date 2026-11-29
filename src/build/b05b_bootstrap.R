#!/usr/bin/env Rscript
# Build step 5b: replicate-bootstrap CIs for quantities with no closed-form variance.
#
#   masking   : log(PR_B0 / PR_A) for depression, overall and within each race4 and
#               sex group (B0 and A as in b05_regression.R, PR scale)
#   contrast  : log ratio of masking ratios, inside the same replicates: each
#               group vs overall, and Black, Hispanic, Other vs White and male vs
#               female; pooled with a two-sided P value
#   g-comp    : Model B (quasibinomial) adjusted attempt risk with depression set to
#               1 and to 0 for everyone, survey-weighted mean; and the risk
#               difference. Standardized to each sample's own distribution.
# Per imputation: survey bootstrap replicate weights (as.svrepdesign, year-aware
# design), N_BOOT replicates; the replicate variance is the within-imputation
# variance, then Rubin's rules across the 20 imputations.
#
#   Rscript src/build/b05b_bootstrap.R          (N_BOOT, B05B_M env overrides for smoke tests)
# Writes reports/build/bootstrap_pooled.csv and bootstrap_per_imputation.csv

source("src/build/design.R")
suppressMessages(library(parallel))
# Parallel workers each start a multithreaded OpenBLAS (16 threads), oversubscribing
# the CPU about 14-fold. Results are identical with 1 or 16 BLAS threads (verified).
if (Sys.getenv("OPENBLAS_NUM_THREADS") != "1") stop("run with OPENBLAS_NUM_THREADS=1")
SEED <- 20261125  # imputation k uses SEED + k, so results do not depend on core count
N_CORES <- as.integer(Sys.getenv("B05B_CORES", max(1, detectCores() - 2)))

N_IMP <- as.integer(Sys.getenv("B05B_M", "20"))
N_BOOT <- as.integer(Sys.getenv("N_BOOT", "50"))
IMP_FILES <- sprintf("data/imputed/yrbs2025_imputed_m%02d.csv", seq_len(N_IMP))
FINAL_FILE <- "reports/build/final_items_checked.csv"  # after the observed-cycles rule (b04c)
SEL_FILE <- "reports/build/lasso_selection_attempt.csv"
OUT_POOLED <- "reports/build/bootstrap_pooled.csv"
OUT_PER_IMP <- "reports/build/bootstrap_per_imputation.csv"
RETAIN_PCT <- 80
EXPOSURE <- "sad_qn26"
ATTEMPT <- "suicideattempt_qn29"
DEMO <- c("sex", "race", "grade", "age", "year_f")
DOMAINS <- list(overall = quote(TRUE), white = quote(race == "white"),
                black = quote(race == "black"), hispanic = quote(race == "hispanic"),
                other = quote(race == "other"), sex_F = quote(sex == "F"),
                sex_M = quote(sex == "M"))
MASK_CONTRASTS <- list(white_vs_overall = c("white", "overall"),
                       black_vs_overall = c("black", "overall"),
                       hispanic_vs_overall = c("hispanic", "overall"),
                       other_vs_overall = c("other", "overall"),
                       sex_F_vs_overall = c("sex_F", "overall"),
                       sex_M_vs_overall = c("sex_M", "overall"),
                       black_vs_white = c("black", "white"),
                       hispanic_vs_white = c("hispanic", "white"),
                       other_vs_white = c("other", "white"),
                       sex_M_vs_sex_F = c("sex_M", "sex_F"))
Z_LEVEL <- 0.975
PERCENT <- 100

final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
sel <- read.csv(SEL_FILE)
behavior <- intersect(sel$variable[sel$pct >= RETAIN_PCT], included)
B0 <- c(EXPOSURE, DEMO)
B <- c(B0, behavior)
A <- c(B, "thinksuicide_qn27", "plansuicide_qn28")
form <- function(x) as.formula(paste(bt(ATTEMPT), "~", paste(bt(x), collapse = " + ")))

# Covariates constant within a domain are dropped (race within a race group, etc.).
usable <- function(x, data) x[vapply(x, function(v) v == EXPOSURE || length(unique(data[[v]])) > 1, logical(1))]

statistic <- function(w, data) {
  data$.w <- w
  out <- c()
  for (dn in names(DOMAINS)) {
    rows <- eval(DOMAINS[[dn]], data) & w > 0
    sd <- data[rows, ]
    b0 <- suppressWarnings(glm(form(usable(B0, sd)), data = sd, weights = .w, family = quasipoisson()))
    a <- suppressWarnings(glm(form(usable(A, sd)), data = sd, weights = .w, family = quasipoisson()))
    out[paste0("log_masking_", dn)] <- coef(b0)[[EXPOSURE]] - coef(a)[[EXPOSURE]]
  }
  for (cn in names(MASK_CONTRASTS)) {
    g <- MASK_CONTRASTS[[cn]]
    out[paste0("log_mask_contrast_", cn)] <- out[[paste0("log_masking_", g[1])]] -
      out[[paste0("log_masking_", g[2])]]
  }
  mb <- suppressWarnings(glm(form(B), data = data, weights = .w, family = quasibinomial()))
  d1 <- data; d1[[EXPOSURE]] <- 1
  d0 <- data; d0[[EXPOSURE]] <- 0
  r1 <- weighted.mean(predict(mb, newdata = d1, type = "response"), w)
  r0 <- weighted.mean(predict(mb, newdata = d0, type = "response"), w)
  c(out, risk_dep1 = r1, risk_dep0 = r0, risk_difference = r1 - r0)
}

one_imputation <- function(k) {
  set.seed(SEED + k)
  d <- read_analytic(IMP_FILES[k])
  rep_des <- as.svrepdesign(year_aware_design(d), type = "bootstrap", replicates = N_BOOT)
  r <- withReplicates(rep_des, statistic, return.replicates = TRUE)
  data.frame(imp = k, quantity = names(r$theta), est = as.numeric(r$theta),
             var = diag(as.matrix(attr(r$theta, "var"))))
}
results <- mclapply(seq_along(IMP_FILES), one_imputation, mc.cores = N_CORES)
failed <- vapply(results, inherits, logical(1), "try-error")
if (any(failed)) stop("bootstrap failed for imputations ", paste(which(failed), collapse = ", "),
                      ": ", as.character(results[[which(failed)[1]]]))
per_imp <- do.call(rbind, results)
cat(sprintf("%d imputations x %d replicates on %d cores\n", length(IMP_FILES), N_BOOT, N_CORES))
write.csv(per_imp, OUT_PER_IMP, row.names = FALSE)

pooled <- do.call(rbind, lapply(split(per_imp, per_imp$quantity), function(x) {
  m <- nrow(x); qbar <- mean(x$est); ubar <- mean(x$var)
  b <- if (m > 1) var(x$est) else 0
  t <- ubar + (1 + 1 / m) * b
  df <- if (b == 0) Inf else (m - 1) * (1 + ubar / ((1 + 1 / m) * b))^2
  q <- qt(Z_LEVEL, df)
  data.frame(quantity = x$quantity[1], est = qbar, lo = qbar - q * sqrt(t), hi = qbar + q * sqrt(t),
             min_imp = min(x$est), max_imp = max(x$est), n_boot = N_BOOT, n_imp = m,
             p = 2 * pt(-abs(qbar / sqrt(t)), df))
}))
is_mask <- grepl("^log_mask", pooled$quantity)
is_contrast <- grepl("^log_mask_contrast_", pooled$quantity)
pooled$display <- ifelse(is_mask, exp(pooled$est), PERCENT * pooled$est)
pooled$display_lo <- ifelse(is_mask, exp(pooled$lo), PERCENT * pooled$lo)
pooled$display_hi <- ifelse(is_mask, exp(pooled$hi), PERCENT * pooled$hi)
pooled$display_unit <- ifelse(is_contrast, "ratio of masking ratios",
                              ifelse(is_mask, "ratio PR_B0/PR_A", "percent (weighted)"))
write.csv(pooled, OUT_POOLED, row.names = FALSE)
show <- pooled[, c("quantity", "display", "display_lo", "display_hi", "display_unit")]
show[2:4] <- lapply(show[2:4], round, 3)
print(show, row.names = FALSE)
