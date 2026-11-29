# Shared Rubin pooling for the build (Barnard-Rubin df capped by design df).
# Source, do not run. x: data.frame with est, var, df_design (one row per imputation).

POOL_LEVEL <- 0.975

rubin <- function(x) {
  m <- nrow(x); qbar <- mean(x$est); ubar <- mean(x$var)
  b <- if (m > 1) var(x$est) else 0
  t <- ubar + (1 + 1 / m) * b
  df_rubin <- if (b == 0) Inf else (m - 1) * (1 + ubar / ((1 + 1 / m) * b))^2
  df_obs <- min(x$df_design)
  df <- 1 / (1 / df_rubin + 1 / (df_obs * (df_obs + 1) / (df_obs + 3) * ubar / t))
  q <- qt(POOL_LEVEL, df)
  data.frame(est = qbar, se = sqrt(t), lo = qbar - q * sqrt(t), hi = qbar + q * sqrt(t),
             p = 2 * pt(-abs(qbar / sqrt(t)), df), df = df, fmi = (1 + 1 / m) * b / t,
             min_imp = min(x$est), max_imp = max(x$est))
}
