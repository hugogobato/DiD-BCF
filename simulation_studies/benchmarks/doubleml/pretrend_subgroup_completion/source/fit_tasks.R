args <- commandArgs(trailingOnly = TRUE)
options(doubleml.pretrend.source_only = TRUE, doubleml.pretrend.strict = TRUE)
source(args[1])
tasks <- read.csv(args[2], stringsAsFactors = FALSE)
dir.create(args[4], recursive = TRUE, showWarnings = FALSE)
for (i in seq_len(nrow(tasks))) {
  task <- tasks[i, ]
  dest <- file.path(args[4], paste0(task$id, ".csv"))
  if (file.exists(dest)) next
  tic <- proc.time()[3]
  tryCatch({
    d <- read.csv(file.path(args[3], sprintf("%s_d%d_r%d.csv", task$setting, task$degree, task$rep)))
    d$first_treat_period[!is.finite(d$first_treat_period)] <- 0
    tr <- truth_of(d)
    keep <- switch(task$arm, X1hi = d$X_1 > 0.5, X1lo = d$X_1 <= 0.5,
                   X2hi = d$X_2 >= tr$cut[2], X2lo = d$X_2 <= tr$cut[1])
    set.seed(task$seed)
    # Keep the first treatment period so did retains the treatment cohort,
    # and omit later outcomes, which cannot enter a pre-treatment estimand.
    horizon <- min(d$first_treat_period[d$first_treat_period > 0])
    d_fit <- d[keep & d$time <= horizon, ]
    fit <- fit_pre(d_fit, if (startsWith(task$arm, "X1")) XF_NO1 else XF_ALL)
    if (is.null(fit) || length(fit$kk) < 2L || !all(is.finite(fit$V)))
      stop("Missing or invalid pre-period fit")
    # fit_pre and contrast_rows in the original benchmark accept >= 2 valid
    # leads. Keep the covariance columns indexed by the full k=-4,-3,-2 grid.
    covariance <- matrix(NA_real_, nrow = length(fit$kk), ncol = 3L)
    covariance[, match(fit$kk, c(-4L, -3L, -2L))] <- fit$V
    result <- data.frame(id = task$id, setting = task$setting, degree = task$degree,
      rep = task$rep, arm = task$arm, seed = task$seed, k = fit$kk,
      estimate = fit$att, se = fit$se, v1 = covariance[, 1], v2 = covariance[, 2], v3 = covariance[, 3],
      truth = tr$contrast[[substr(task$arm, 1, 2)]], N = length(unique(d$unit_id)),
      n_sub = length(unique(d$unit_id[keep])), seconds = proc.time()[3] - tic,
      fit_profile = "pre_plus_first_treatment", R_version = as.character(getRversion()), did_version = as.character(packageVersion("did")),
      DoubleML_version = as.character(packageVersion("DoubleML")),
      ranger_version = as.character(packageVersion("ranger")))
    write.csv(result, paste0(dest, ".tmp"), row.names = FALSE, na = "")
    file.rename(paste0(dest, ".tmp"), dest)
    cat("DONE", task$id, round(proc.time()[3] - tic, 2), "s\n"); flush.console()
  }, error = function(e) {
    cat("FAILED", task$id, conditionMessage(e), "\n"); flush.console()
    writeLines(conditionMessage(e), file.path(args[4], paste0(task$id, ".error.txt")))
  })
}
