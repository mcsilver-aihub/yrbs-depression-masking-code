#!/usr/bin/env Rscript
# Build step 11a: screening-pathway quantities by group.
#
# On the never-imputed analytic file (depression, ideation, planning and attempt are
# complete for every student), year-aware design, domains by subset() on the full
# design. Seven survey-weighted percentages (svyciprop, logit CI), defined in
# pathways_defs.R:
#   no_ideation_given_attempt      no ideation among attempters
#   attempt_given_ideation         attempt among students reporting ideation
#   attempt_given_no_ideation      attempt among students reporting no ideation
#   attempt_given_neither          attempt among students reporting neither ideation nor depression
#   attempt_given_dep_no_ideation  attempt among students with depression, no ideation
#   no_plan_given_attempt          no plan among attempters
#   dep_given_attempt_no_ideation  depression among attempters reporting no ideation
# for overall, race4 groups, AI/AN (race7, descriptive only), female and male.
# Contrasts per quantity: unadjusted survey-weighted Poisson (quasipoisson) within the
# quantity's conditioning domain; PR for Black, Hispanic, Other vs White and male vs
# female, Holm-adjusted across those four within each quantity (as in b05).
#
#   Rscript src/build/b11a_pathways.R
# Writes reports/build/pathways_prevalence.csv and pathways_contrasts.csv

source("src/build/design.R")
source("src/build/pathways_defs.R")

OUT_PREV <- "reports/build/pathways_prevalence.csv"
OUT_CONTRAST <- "reports/build/pathways_contrasts.csv"

d <- pathways_data()
des <- year_aware_design(d)

prev <- do.call(rbind, lapply(names(QUANTITIES), function(qn) {
  q <- QUANTITIES[[qn]]
  do.call(rbind, lapply(names(GROUPS), function(gn) {
    keep <- eval(q$cond, d) & eval(GROUPS[[gn]], d)
    prevalence_row(d, des, q$y, keep, qn, gn)
  }))
}))
contrasts <- do.call(rbind, lapply(names(QUANTITIES), function(qn) {
  contrast_rows(d, des, qn, eval(QUANTITIES[[qn]]$cond, d))
}))
write.csv(prev, OUT_PREV, row.names = FALSE)
write.csv(contrasts, OUT_CONTRAST, row.names = FALSE)

show <- prev[prev$group %in% c("overall", "white", "black", "hispanic", "other", "female", "male"), ]
show <- reshape(show[, c("quantity", "group", "pct")], idvar = "quantity", timevar = "group",
                direction = "wide")
names(show) <- sub("^pct\\.", "", names(show))
show[-1] <- lapply(show[-1], round, 1)
print(show, row.names = FALSE)
show_c <- contrasts[, c("quantity", "contrast", "pr", "pr_lo", "pr_hi", "p_holm")]
show_c[3:6] <- lapply(show_c[3:6], signif, 3)
print(show_c, row.names = FALSE)
flagged <- prev[prev$few_events, c("quantity", "group", "n_events")]
if (nrow(flagged)) {
  cat("Rows with fewer than", MIN_EVENTS, "events:\n")
  print(flagged, row.names = FALSE)
}
