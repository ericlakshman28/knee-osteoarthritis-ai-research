# crosscheck.R - independent re-calculation in R of the main internal-test results.
# Written from scratch in base R; it shares no code with the Python notebooks.
# If the 'irr' package is installed (install.packages("irr")), QWK is also checked with irr::kappa2.
#
# How to run in RStudio:
#   1. Put test_predictions.csv (and python_reference.csv) in one folder with this script.
#   2. Session > Set Working Directory > To Source File Location.
#   3. Click Source.

K <- 5           # KL grades 0..4
B <- 2000        # bootstrap resamples (as in the paper)
set.seed(42)

d <- read.csv("test_predictions.csv")
y <- d$y_true
pat <- d$patient
models <- unique(sub("_p[0-9]$", "", grep("_p[0-9]$", names(d), value = TRUE)))

predict_argmax <- function(name) {
  P <- as.matrix(d[, paste0(name, "_p", 0:(K - 1))])
  max.col(P, ties.method = "first") - 1
}

confusion <- function(y, p) table(factor(y, levels = 0:(K - 1)), factor(p, levels = 0:(K - 1)))

metrics <- function(cm) {
  cm <- unclass(cm); n <- sum(cm); tp <- diag(cm)
  rows <- rowSums(cm); cols <- colSums(cm)
  recall <- ifelse(rows > 0, tp / rows, 0)
  prec <- ifelse(cols > 0, tp / cols, 0)
  f1 <- ifelse(prec + recall > 0, 2 * prec * recall / (prec + recall), 0)
  W <- outer(0:(K - 1), 0:(K - 1), function(i, j) (i - j)^2 / (K - 1)^2)
  E <- outer(rows, cols) / n
  dist <- abs(outer(0:(K - 1), 0:(K - 1), "-"))
  c(qwk = 1 - sum(W * cm) / sum(W * E), accuracy = sum(tp) / n, macro_f1 = mean(f1),
    KL1_recall = unname(recall[2]), mae = sum(dist * cm) / n)
}

# per-patient confusion matrices, so a bootstrap resample of patients is a weighted sum
pids <- sort(unique(pat))
patient_cms <- function(p) lapply(pids, function(i) unclass(confusion(y[pat == i], p[pat == i])))
boot_counts <- t(rmultinom(B, length(pids), rep(1 / length(pids), length(pids))))
weighted_cm <- function(cms, w) Reduce(`+`, Map(`*`, cms, w))

boot_ci <- function(p, metric) {
  cms <- patient_cms(p)
  v <- apply(boot_counts, 1, function(w) metrics(weighted_cm(cms[w > 0], w[w > 0]))[[metric]])
  quantile(v, c(0.025, 0.975), names = FALSE)
}
paired_ci <- function(pa, pb, metric) {
  ca <- patient_cms(pa); cb <- patient_cms(pb)
  v <- apply(boot_counts, 1, function(w) {
    k <- w > 0
    metrics(weighted_cm(cb[k], w[k]))[[metric]] - metrics(weighted_cm(ca[k], w[k]))[[metric]]
  })
  c(quantile(v, c(0.025, 0.975), names = FALSE), p = 2 * min(mean(v <= 0), mean(v >= 0)))
}

out <- data.frame()
preds <- list()
for (m in models) {
  p <- predict_argmax(m); preds[[m]] <- p
  est <- metrics(confusion(y, p))
  for (met in names(est)) {
    ci <- if (met %in% c("qwk", "KL1_recall")) boot_ci(p, met) else c(NA, NA)
    out <- rbind(out, data.frame(model = m, metric = met, estimate = est[[met]], ci_low = ci[1], ci_high = ci[2]))
  }
}
if (all(c("fedavg", "ra_bal") %in% models)) {
  for (met in c("KL1_recall", "qwk")) {
    est <- metrics(confusion(y, preds$ra_bal))[[met]] - metrics(confusion(y, preds$fedavg))[[met]]
    ci <- paired_ci(preds$fedavg, preds$ra_bal, met)
    out <- rbind(out, data.frame(model = "ra_bal_minus_fedavg", metric = met, estimate = est, ci_low = ci[1], ci_high = ci[2]))
  }
}

# optional second implementation of weighted kappa from a published R package
if (requireNamespace("irr", quietly = TRUE)) {
  for (m in models) {
    k <- irr::kappa2(cbind(y, preds[[m]]), weight = "squared")$value
    cat(sprintf("irr::kappa2 QWK for %-12s %.4f\n", m, k))
  }
} else cat("(irr not installed: skipping the package check of QWK)\n")

# compare with the Python results
if (file.exists("python_reference.csv")) {
  ref <- read.csv("python_reference.csv")
  cmp <- merge(out, ref, by = c("model", "metric"), suffixes = c("_R", "_Python"))
  cmp$point_match <- abs(cmp$estimate_R - cmp$estimate_Python) < 1e-6
  cmp$ci_diff <- pmax(abs(cmp$ci_low_R - cmp$ci_low_Python), abs(cmp$ci_high_R - cmp$ci_high_Python))
  show <- cmp[, c("model", "metric", "estimate_R", "estimate_Python", "point_match", "ci_low_R", "ci_high_R", "ci_low_Python", "ci_high_Python")]
  num <- sapply(show, is.numeric); show[num] <- round(show[num], 4)
  print(show, row.names = FALSE)
  cat(sprintf("\nPoint estimates identical: %d of %d\n", sum(cmp$point_match), nrow(cmp)))
  cat(sprintf("Largest CI difference: %.4f (bootstrap CIs differ slightly because R and Python draw different random samples)\n",
              max(cmp$ci_diff, na.rm = TRUE)))
} else print(format(out, digits = 4), row.names = FALSE)
write.csv(out, "r_results.csv", row.names = FALSE)

# confusion matrix of the final ensemble
cm <- unclass(confusion(y, preds[[models[1]]]))
png("r_confusion_matrix.png", width = 900, height = 800, res = 150)
image(0:(K - 1), 0:(K - 1), t(cm[K:1, ]), col = gray.colors(30, start = 1, end = 0.25), axes = FALSE,
      xlab = "Predicted KL grade", ylab = "True KL grade", main = paste("Internal test:", models[1]))
axis(1, 0:(K - 1)); axis(2, 0:(K - 1), labels = (K - 1):0)
for (i in 1:K) for (j in 1:K) text(j - 1, K - i, cm[i, j], col = ifelse(cm[i, j] > max(cm) / 2, "white", "black"))
invisible(dev.off())
cat("\nSaved r_results.csv and r_confusion_matrix.png\n")
