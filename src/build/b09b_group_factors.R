#!/usr/bin/env Rscript
# Build step 9b: regression route for group-specific secondary factors (route 3).
#
# For every candidate item from b09a (top 10 in any group by SHAP or permutation),
# on each of the 20 imputations, year-aware design, PR scale (quasipoisson):
#   within  : the item's adjusted PR inside each race and sex group, Model B
#             covariates plus the item, subset() domain estimation; covariates
#             constant inside the group are dropped (as b05).
#   contrast: the item x group PR ratio against the reference (Black, Hispanic,
#             Other vs White; Male vs Female), fitted on the pair subset with the
#             grouping variable replaced by a 0/1 indicator (as b05).
# Rubin-pooled (pool.R). Benjamini-Hochberg q across items x contrasts, separately
# for the race family and the sex family.
#
#   OPENBLAS_NUM_THREADS=1 Rscript src/build/b09b_group_factors.R
# Writes reports/build/group_factors_per_imputation.csv and group_factors_pooled.csv

suppressMessages(library(parallel))
source("src/build/design.R")
source("src/build/pool.R")

if (Sys.getenv("OPENBLAS_NUM_THREADS") != "1") stop("run with OPENBLAS_NUM_THREADS=1")
N_IMP <- as.integer(Sys.getenv("B09B_M", "20"))
N_CORES <- as.integer(Sys.getenv("B09B_CORES", max(1, detectCores() - 2)))
IMP_FILES <- sprintf("data/imputed/yrbs2025_imputed_m%02d.csv", seq_len(N_IMP))
FINAL_FILE <- "reports/build/final_items_checked.csv"
SEL_FILE <- "reports/build/lasso_selection_attempt.csv"
CAND_FILE <- "reports/build/group_factor_candidates.csv"
OUT_PER_IMP <- "reports/build/group_factors_per_imputation.csv"
OUT_POOLED <- "reports/build/group_factors_pooled.csv"
RETAIN_PCT <- 80
EXPOSURE <- "sad_qn26"
ATTEMPT <- "suicideattempt_qn29"
DEMO <- c("sex", "race", "grade", "age", "year_f")
GROUPS <- list(white = c("race", "white"), black = c("race", "black"),
               hispanic = c("race", "hispanic"), other = c("race", "other"),
               sex_F = c("sex", "F"), sex_M = c("sex", "M"))
CONTRASTS <- list(`black vs white` = c("race", "black", "white", "race"),
                  `hispanic vs white` = c("race", "hispanic", "white", "race"),
                  `other vs white` = c("race", "other", "white", "race"),
                  `M vs F` = c("sex", "M", "F", "sex"))

final <- read.csv(FINAL_FILE)
included <- final$item[grepl("^included", final$final_status)]
sel <- read.csv(SEL_FILE)
MODEL_B_ITEMS <- intersect(sel$variable[sel$pct >= RETAIN_PCT], included)
candidates <- read.csv(CAND_FILE)$item
if (!all(candidates %in% included)) stop("a candidate is not an included item")

quote_term <- function(v) ifelse(grepl(":", v), v, bt(v))
form <- function(x) as.formula(paste(bt(ATTEMPT), "~", paste(quote_term(x), collapse = " + ")))
plain <- function(x) gsub("`", "", x)

# Coefficient of `term` (backticks ignored) from a quasipoisson survey fit.
fit_term <- function(design, x, term, n_expected, label) {
  m <- suppressWarnings(svyglm(form(x), design = design, family = quasipoisson()))
  check_nobs(m, n_expected, label)
  j <- which(plain(names(coef(m))) == term)
  if (length(j) != 1) stop(label, ": term ", term, " not found once")
  c(est = coef(m)[[j]], var = vcov(m)[j, j], df = degf(design))
}

covariates <- function(item, d) {
  x <- unique(c(EXPOSURE, DEMO, MODEL_B_ITEMS, item))
  x[vapply(x, function(v) length(unique(d[[v]])) > 1, logical(1))]
}

one_imputation <- function(k) {
  d <- read_analytic(IMP_FILES[k])
  des <- year_aware_design(d)
  rows <- list()
  add <- function(item, group, quantity, r) {
    rows[[length(rows) + 1]] <<- data.frame(imp = k, item = item, group = group,
                                            quantity = quantity, est = r[["est"]],
                                            var = r[["var"]], df_design = r[["df"]])
  }
  for (item in candidates) {
    for (g in names(GROUPS)) {
      in_g <- d[[GROUPS[[g]][1]]] == GROUPS[[g]][2]
      add(item, g, "within", fit_term(subset(des, in_g), covariates(item, d[in_g, ]),
                                      item, sum(in_g), paste(item, g)))
    }
    for (cname in names(CONTRASTS)) {
      cs <- CONTRASTS[[cname]]
      pair <- d[[cs[1]]] %in% c(cs[2], cs[3])
      sub <- eval(bquote(update(subset(des, pair), groupf = as.integer(.(as.name(cs[1])) == .(cs[2])))))
      term <- paste0(item, ":groupf")
      x <- c(setdiff(covariates(item, d[pair, ]), cs[4]), "groupf", paste0(bt(item), ":groupf"))
      add(item, cname, "contrast", fit_term(sub, x, term, sum(pair), paste(item, cname)))
    }
  }
  do.call(rbind, rows)
}

per_imp <- do.call(rbind, mclapply(seq_along(IMP_FILES), one_imputation, mc.cores = N_CORES))
write.csv(per_imp, OUT_PER_IMP, row.names = FALSE)

keys <- unique(per_imp[, c("item", "group", "quantity")])
pooled <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
  x <- merge(per_imp, keys[i, ])
  cbind(keys[i, ], rubin(x))
}))
pooled$ratio <- exp(pooled$est)
pooled$ratio_lo <- exp(pooled$lo)
pooled$ratio_hi <- exp(pooled$hi)
pooled$family <- ifelse(pooled$quantity != "contrast", NA,
                        ifelse(pooled$group == "M vs F", "sex", "race"))
pooled$q_bh <- NA_real_
for (f in c("race", "sex")) {
  i <- which(pooled$family == f)
  pooled$q_bh[i] <- p.adjust(pooled$p[i], method = "BH")
}
write.csv(pooled, OUT_POOLED, row.names = FALSE)
cat(sprintf("%d candidates x %d imputations on %d cores\n", length(candidates), N_IMP, N_CORES))
show <- pooled[pooled$quantity == "contrast" & pooled$q_bh < 0.05,
               c("item", "group", "ratio", "ratio_lo", "ratio_hi", "q_bh")]
num <- vapply(show, is.numeric, logical(1)); show[num] <- lapply(show[num], round, 3)
cat("FDR-significant contrasts (q < .05):\n"); print(show, row.names = FALSE)
