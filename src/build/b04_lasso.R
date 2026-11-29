#!/usr/bin/env Rscript
# Build step 4: survey-weighted LASSO stability selection on the 20 imputations.
#
# Same method as src/phase2_regression/lasso_feature_selection.R (glmnet L1,
# binomial, survey weights, lambda.1se, 5 cluster-grouped folds, seed 42,
# stability = share of the 20 imputations selecting an item), with these changes:
#   - candidates are the "candidate" and "partial-cycle" items from b02;
#   - folds group whole year-aware PSUs (psu_y), not recycled codes;
#   - survey year is force-included with sex, race (with Missing), grade
#     and age, unpenalized, because every model adjusts for it.
# Then applies the partial-cycle rule: a partial-cycle item is kept only if selected
# in >= 80% of imputations in either outcome run; otherwise it is excluded.
#
#   Rscript src/build/b04_lasso.R
# Writes reports/build/lasso_selection_attempt.csv, lasso_selection_ideation.csv,
# and final_items.csv (status of every behavioral item after selection)

suppressMessages({ library(glmnet) })
source("src/build/design.R")
set.seed(42)

IMP_FILES <- sprintf("data/imputed/yrbs2025_imputed_m%02d.csv", 1:20)
CAND_FILE <- "reports/build/candidate_items.csv"
OUT_DIR <- "reports/build"
N_FOLDS <- 5
RETAIN_PCT <- 80
PERCENT <- 100
FORCED <- c("sex", "race", "grade", "age", "year_f")
OUTCOMES <- c(attempt = "suicideattempt_qn29", ideation = "thinksuicide_qn27")
EXPECTED_ITEMS <- 48  # 46 fully fielded + qn49 + force_sex_acts, if both are retained

if (!all(file.exists(IMP_FILES))) stop("run b03_impute.R first")
cand <- read.csv(CAND_FILE)
items <- cand$item[cand$status %in% c("candidate", "partial-cycle")]

psu_folds <- function(d) {
  u <- levels(droplevels(d$psu_y))
  fold_of <- setNames(sample(rep(seq_len(N_FOLDS), length.out = length(u))), u)
  as.integer(fold_of[as.character(d$psu_y)])
}

select_one <- function(d, outcome) {
  rhs <- bt(c(FORCED, items))
  mm <- model.matrix(as.formula(paste("~", paste(rhs, collapse = " + "))), data = d)[, -1]
  colnames(mm) <- gsub("`", "", colnames(mm))
  pf <- ifelse(colnames(mm) %in% items, 1, 0)
  cv <- cv.glmnet(mm, d[[outcome]], family = "binomial", weights = d$weight, alpha = 1,
                  penalty.factor = pf, foldid = psu_folds(d), standardize = TRUE)
  co <- as.matrix(coef(cv, s = "lambda.1se"))
  intersect(rownames(co)[co[, 1] != 0], items)
}

counts <- lapply(OUTCOMES, function(o) setNames(integer(length(items)), items))
for (k in seq_along(IMP_FILES)) {
  d <- read_analytic(IMP_FILES[k])
  for (tag in names(OUTCOMES)) {
    sel <- select_one(d, OUTCOMES[[tag]])
    counts[[tag]][sel] <- counts[[tag]][sel] + 1L
  }
  cat(sprintf("imputation %d done\n", k))
}

pct <- list()
for (tag in names(OUTCOMES)) {
  freq <- data.frame(variable = items, selected_in = as.integer(counts[[tag]]),
                     pct = PERCENT * as.integer(counts[[tag]]) / length(IMP_FILES))
  freq <- freq[order(-freq$selected_in, freq$variable), ]
  write.csv(freq, file.path(OUT_DIR, sprintf("lasso_selection_%s.csv", tag)), row.names = FALSE)
  pct[[tag]] <- setNames(freq$pct, freq$variable)
  cat(sprintf("%s: %d items selected in >= %d%% of imputations\n",
              tag, sum(freq$pct >= RETAIN_PCT), RETAIN_PCT))
}

best <- pmax(pct$attempt[cand$item], pct$ideation[cand$item], na.rm = TRUE)
final <- cand
final$max_lasso_pct <- ifelse(is.na(best), NA, best)
final$final_status <- final$status
partial <- final$status == "partial-cycle"
final$final_status[partial] <- ifelse(final$max_lasso_pct[partial] >= RETAIN_PCT,
                                      "included: partial-cycle exception (stability-selected)",
                                      "excluded: partial-cycle, not stability-selected")
final$final_status[final$status == "candidate"] <- "included"
write.csv(final, file.path(OUT_DIR, "final_items.csv"), row.names = FALSE)
n_final <- sum(grepl("^included", final$final_status))
cat(sprintf("final candidate predictors: %d (expected %d if both exceptions retained)\n",
            n_final, EXPECTED_ITEMS))
print(final[partial, c("item", "max_lasso_pct", "final_status")], row.names = FALSE)
