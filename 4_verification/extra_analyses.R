# extra_analyses.R - exploratory analyses of the saved internal-test predictions (base R only).
#   1. Binary OA screening (definite radiographic OA = KL >= 2)
#   2. Calibration of the final ensemble (ECE, Brier score, negative log-likelihood)
#   3. Risk-coverage: does referring the least confident cases remove errors?
# These analyses were added after the final evaluation and use a test set that was already analysed,
# so report them as EXPLORATORY.
#
# How to run in RStudio: put test_predictions.csv in the same folder as this script,
# set that folder as the working directory, then:  source("extra_analyses.R")

K <- 5; B <- 2000; set.seed(42)
d <- read.csv("test_predictions.csv")
y <- d$y_true; pat <- d$patient; n <- length(y)
models <- unique(sub("_p[0-9]$", "", grep("_p[0-9]$", names(d), value = TRUE)))
labels <- c(ensemble = "Swin-T ensemble (final)", central_ref = "Central Swin-T (matched)",
            fedavg = "FedAvg (seed-averaged)", ra_bal = "RA-FL-bal (seed-averaged)")
lab <- function(m) ifelse(m %in% names(labels), labels[m], m)
probs <- function(m) as.matrix(d[, paste0(m, "_p", 0:(K - 1))])

# patient-level bootstrap: resample patients, keep both knees together
pids <- sort(unique(pat)); rows_of <- split(seq_len(n), factor(pat, levels = pids))
boot_idx <- lapply(seq_len(B), function(b) unlist(rows_of[sample.int(length(pids), replace = TRUE)], use.names = FALSE))
ci <- function(f) { v <- vapply(boot_idx, f, numeric(1)); quantile(v, c(.025, .975), names = FALSE, na.rm = TRUE) }
fmt <- function(e, lo, hi) sprintf("%.3f (%.3f-%.3f)", e, lo, hi)

auc <- function(score, lab) {           # Mann-Whitney AUROC, ties counted as half
  r <- rank(score); n1 <- sum(lab); n0 <- sum(!lab)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(r[lab]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
qwk <- function(yt, yp) {
  cm <- table(factor(yt, 0:(K - 1)), factor(yp, 0:(K - 1))); cm <- unclass(cm); nn <- sum(cm)
  W <- outer(0:(K - 1), 0:(K - 1), function(i, j) (i - j)^2 / (K - 1)^2)
  1 - sum(W * cm) / sum(W * outer(rowSums(cm), colSums(cm)) / nn)
}

# =============================================================== 1. binary screening
cat("\n=== 1. Binary screening: definite radiographic OA (KL >= 2) ===\n")
cat("Positive = predicted grade >= 2 (argmax); AUROC uses P(KL >= 2) = p2 + p3 + p4.\n\n")
truth <- y >= 2
screen <- data.frame()
roc_store <- list()
for (m in models) {
  P <- probs(m); pred <- max.col(P, "first") - 1; pos <- pred >= 2; s <- rowSums(P[, 3:K])
  stat <- function(i) {
    t <- truth[i]; p <- pos[i]
    c(sens = mean(p[t]), spec = mean(!p[!t]), ppv = mean(t[p]), npv = mean(!t[!p]),
      fnr = mean(!p[t]), acc = mean(p == t), auroc = auc(s[i], t))
  }
  e <- stat(seq_len(n))
  for (k in names(e)) {
    c <- ci(function(i) stat(i)[[k]])
    screen <- rbind(screen, data.frame(model = lab(m), metric = k, estimate = e[[k]], ci_low = c[1], ci_high = c[2]))
  }
  roc_store[[m]] <- s
}
wide <- reshape(transform(screen, value = fmt(estimate, ci_low, ci_high))[, c("model", "metric", "value")],
                idvar = "model", timevar = "metric", direction = "wide")
names(wide) <- sub("value.", "", names(wide)); print(wide, row.names = FALSE)
cat(sprintf("\nPrevalence of KL >= 2 in the test set: %.1f%% (%d of %d knees)\n", 100 * mean(truth), sum(truth), n))
kl1 <- y == 1; pe <- max.col(probs(models[1]), "first") - 1
cat(sprintf("True KL1 knees called 'definite OA' by %s: %.1f%%\n", lab(models[1]), 100 * mean(pe[kl1] >= 2)))

png("screening_roc.png", width = 1000, height = 950, res = 150)
plot(0:1, 0:1, type = "n", xlab = "1 - specificity", ylab = "Sensitivity", main = "Screening for definite OA (KL >= 2)", asp = 1)
abline(0, 1, lty = 3, col = "grey50")
cols <- c("black", "grey45", "#1f77b4", "#d62728")
for (j in seq_along(models)) {
  s <- roc_store[[models[j]]]; th <- sort(unique(c(-Inf, s, Inf)), decreasing = TRUE)
  tpr <- sapply(th, function(t) mean(s[truth] >= t)); fpr <- sapply(th, function(t) mean(s[!truth] >= t))
  lines(fpr, tpr, col = cols[j], lwd = 2, lty = ifelse(j == 2, 2, 1))
}
a <- subset(screen, metric == "auroc")
legend("bottomright", sprintf("%s, AUROC %.3f", a$model, a$estimate), col = cols[seq_along(models)], lwd = 2, lty = c(1, 2, 1, 1)[seq_along(models)], bty = "n", cex = 0.8)
invisible(dev.off())

# =============================================================== 2. calibration
cat("\n=== 2. Calibration (raw probabilities) ===\n")
calib <- data.frame()
ece_of <- function(conf, correct, bins = 10) {
  b <- cut(conf, seq(0, 1, length.out = bins + 1), include.lowest = TRUE)
  sum(tapply(seq_along(conf), b, function(i) length(i) * abs(mean(correct[i]) - mean(conf[i]))), na.rm = TRUE) / length(conf)
}
for (m in models) {
  P <- probs(m); P <- P / rowSums(P); pred <- max.col(P, "first") - 1
  conf <- apply(P, 1, max); correct <- pred == y
  Y <- matrix(0, n, K); Y[cbind(seq_len(n), y + 1)] <- 1
  stat <- function(i) c(ECE = ece_of(conf[i], correct[i]), Brier = mean(rowSums((P[i, , drop = FALSE] - Y[i, , drop = FALSE])^2)),
                        NLL = -mean(log(pmax(P[cbind(i, y[i] + 1)], 1e-12))), mean_conf = mean(conf[i]), accuracy = mean(correct[i]))
  e <- stat(seq_len(n))
  for (k in names(e)) {
    c <- if (k %in% c("ECE", "Brier", "NLL")) ci(function(i) stat(i)[[k]]) else c(NA, NA)
    calib <- rbind(calib, data.frame(model = lab(m), metric = k, estimate = e[[k]], ci_low = c[1], ci_high = c[2]))
  }
}
cw <- reshape(transform(calib, value = ifelse(is.na(ci_low), sprintf("%.3f", estimate), fmt(estimate, ci_low, ci_high)))[, c("model", "metric", "value")],
              idvar = "model", timevar = "metric", direction = "wide")
names(cw) <- sub("value.", "", names(cw)); print(cw, row.names = FALSE)
cat("ECE: average gap between confidence and accuracy (10 bins). Brier: multiclass, 0 = perfect, 2 = worst.\n")

P <- probs(models[1]); P <- P / rowSums(P); conf <- apply(P, 1, max); correct <- (max.col(P, "first") - 1) == y
b <- cut(conf, seq(0, 1, 0.1), include.lowest = TRUE)
rel <- data.frame(conf = tapply(conf, b, mean), acc = tapply(correct, b, mean), n = as.vector(table(b)))
rel <- rel[!is.na(rel$conf), ]
png("calibration_reliability.png", width = 1000, height = 950, res = 150)
plot(0:1, 0:1, type = "n", xlab = "Mean confidence in bin", ylab = "Accuracy in bin", asp = 1,
     main = paste0("Reliability diagram: ", lab(models[1])))
abline(0, 1, lty = 3, col = "grey50")
lines(rel$conf, rel$acc, type = "b", pch = 19, lwd = 2)
text(rel$conf, rel$acc, rel$n, pos = 3, cex = 0.7, col = "grey30")
legend("topleft", c("Model", "Perfect calibration", "numbers = knees per bin"), lty = c(1, 3, NA), pch = c(19, NA, NA), bty = "n", cex = 0.8)
invisible(dev.off())

# =============================================================== 3. risk-coverage
cat("\n=== 3. Risk-coverage: referring the least confident cases (", lab(models[1]), ") ===\n", sep = "")
pred <- max.col(P, "first") - 1; ord <- order(conf, decreasing = TRUE)
covs <- seq(1, 0.6, by = -0.05)
rc <- do.call(rbind, lapply(covs, function(cv) {
  keep <- ord[seq_len(round(cv * n))]
  data.frame(coverage = cv, referred = 1 - cv, accuracy = mean(pred[keep] == y[keep]), qwk = qwk(y[keep], pred[keep]),
             KL1_recall_kept = mean(pred[keep][y[keep] == 1] == 1), KL1_knees_referred = mean(!(which(y == 1) %in% keep)),
             conf_threshold = min(conf[keep]))
}))
print(format(rc, digits = 3), row.names = FALSE)
err_auc <- auc(-conf, pred != y)
c_err <- ci(function(i) auc(-conf[i], pred[i] != y[i]))
cat(sprintf("\nError detection: AUROC of (low confidence) for spotting a wrong grade = %s\n", fmt(err_auc, c_err[1], c_err[2])))
cat("(0.5 = no better than chance; higher = uncertainty flags errors well)\n")
kl1_share <- mean(y[ord[(round(0.8 * n) + 1):n]] == 1)
cat(sprintf("KL1 knees make up %.0f%% of the test set but %.0f%% of the 20%% least confident cases.\n", 100 * mean(y == 1), 100 * kl1_share))

png("risk_coverage.png", width = 1100, height = 900, res = 150)
plot(100 * rc$coverage, 100 * rc$accuracy, type = "b", pch = 19, lwd = 2, ylim = range(c(100 * rc$accuracy, 100 * rc$qwk)),
     xlim = c(100, 60), xlab = "Coverage: % of knees the model grades (rest referred)", ylab = "Percent",
     main = paste0("Risk-coverage: ", lab(models[1])))
lines(100 * rc$coverage, 100 * rc$qwk, type = "b", pch = 17, lwd = 2, lty = 2, col = "grey40")
abline(h = 100 * rc$accuracy[1], lty = 3, col = "grey60")
legend("topleft", c("Accuracy", "QWK x 100", "Accuracy with random referral"), pch = c(19, 17, NA), lty = c(1, 2, 3),
       col = c("black", "grey40", "grey60"), bty = "n", cex = 0.85)
invisible(dev.off())

write.csv(screen, "extra_screening.csv", row.names = FALSE)
write.csv(calib, "extra_calibration.csv", row.names = FALSE)
write.csv(rc, "extra_risk_coverage.csv", row.names = FALSE)
cat("\nSaved: extra_screening.csv, extra_calibration.csv, extra_risk_coverage.csv,\n       screening_roc.png, calibration_reliability.png, risk_coverage.png\n")
