# figures_ggplot2.R - publication-style figures with ggplot2 for the exploratory reliability analyses
# and the R confusion matrix. Uses the files already in this folder:
#   test_predictions.csv  (from the Colab export)
#   extra_risk_coverage.csv, extra_screening.csv  (from extra_analyses.R)
# Run once first if needed:  install.packages("ggplot2")
# Then:  source("figures_ggplot2.R")

library(ggplot2)
K <- 5
d <- read.csv("test_predictions.csv")
y <- d$y_true
labels <- c(ensemble = "Swin-T ensemble (final)", central_ref = "Central Swin-T (matched)",
            fedavg = "FedAvg (seed-averaged)", ra_bal = "RA-FL-bal (seed-averaged)")
models <- intersect(names(labels), unique(sub("_p[0-9]$", "", grep("_p[0-9]$", names(d), value = TRUE))))
probs <- function(m) { P <- as.matrix(d[, paste0(m, "_p", 0:(K - 1))]); P / rowSums(P) }
cols <- c("Swin-T ensemble (final)" = "#1b1b1b", "Central Swin-T (matched)" = "#7f7f7f",
          "FedAvg (seed-averaged)" = "#2c7fb8", "RA-FL-bal (seed-averaged)" = "#d95f0e")

theme_paper <- theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom", legend.title = element_blank(),
        plot.title = element_text(face = "bold", size = 11), legend.text = element_text(size = 8))

# ---------------------------------------------------------------- 1. ROC for KL >= 2
truth <- y >= 2
auc <- function(s, t) { r <- rank(s); n1 <- sum(t); n0 <- sum(!t); (sum(r[t]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
roc <- do.call(rbind, lapply(models, function(m) {
  s <- rowSums(probs(m)[, 3:K]); th <- sort(unique(c(Inf, s, -Inf)), decreasing = TRUE)
  data.frame(model = sprintf("%s (AUROC %.3f)", labels[m], auc(s, truth)), key = unname(labels[m]),
             fpr = sapply(th, function(t) mean(s[!truth] >= t)), tpr = sapply(th, function(t) mean(s[truth] >= t)))
}))
roc$model <- factor(roc$model, unique(roc$model))
roc_cols <- setNames(cols[unique(roc$key)], unique(as.character(roc$model)))
p1 <- ggplot(roc, aes(fpr, tpr, colour = model)) +
  geom_abline(linetype = "dotted", colour = "grey60") +
  geom_step(linewidth = 0.7, direction = "vh") +
  scale_colour_manual(values = roc_cols) +
  coord_equal() + labs(x = "1 - specificity", y = "Sensitivity", title = "Screening for definite OA (KL 2-4 vs 0-1)") +
  theme_paper + guides(colour = guide_legend(ncol = 1))
ggsave("gg_screening_roc.png", p1, width = 4.2, height = 4.8, dpi = 300)

# ---------------------------------------------------------------- 2. reliability diagram
rel <- do.call(rbind, lapply(models, function(m) {
  P <- probs(m); conf <- apply(P, 1, max); correct <- (max.col(P, "first") - 1) == y
  b <- cut(conf, seq(0, 1, 0.1), include.lowest = TRUE)
  out <- data.frame(model = unname(labels[m]), conf = as.vector(tapply(conf, b, mean)), acc = as.vector(tapply(correct, b, mean)),
                    n = as.vector(table(b)))
  out[out$n > 0, ]
}))
rel$model <- factor(rel$model, unname(labels[models]))
p2 <- ggplot(rel, aes(conf, acc, colour = model)) +
  geom_abline(linetype = "dotted", colour = "grey60") +
  geom_line(linewidth = 0.7) + geom_point(aes(size = n), alpha = 0.85) +
  scale_colour_manual(values = cols) + scale_size_area(max_size = 4, guide = "none") +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "Mean confidence in bin", y = "Accuracy in bin", title = "Calibration (point size = knees per bin)") +
  theme_paper + guides(colour = guide_legend(ncol = 1))
ggsave("gg_calibration.png", p2, width = 4.2, height = 4.8, dpi = 300)

# ---------------------------------------------------------------- 3. risk-coverage
rc <- read.csv("extra_risk_coverage.csv")
rcl <- rbind(data.frame(coverage = rc$coverage, value = rc$accuracy, metric = "Accuracy"),
             data.frame(coverage = rc$coverage, value = rc$qwk, metric = "QWK"),
             data.frame(coverage = rc$coverage, value = rc$KL1_recall_kept, metric = "KL1 recall (kept knees)"))
rcl$metric <- factor(rcl$metric, c("QWK", "Accuracy", "KL1 recall (kept knees)"))
p3 <- ggplot(rcl, aes(100 * (1 - coverage), value, colour = metric, shape = metric)) +
  geom_line(linewidth = 0.7) + geom_point(size = 2) +
  scale_colour_manual(values = c("QWK" = "#1b1b1b", "Accuracy" = "#2c7fb8", "KL1 recall (kept knees)" = "#d95f0e")) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "Least confident knees referred (%)", y = "Value on the knees kept",
       title = "Risk-coverage: Swin-T ensemble (final)") +
  theme_paper
ggsave("gg_risk_coverage.png", p3, width = 4.2, height = 4.8, dpi = 300)

# ---------------------------------------------------------------- 4. confusion matrix (row-normalised)
pred <- max.col(probs("ensemble"), "first") - 1
cm <- as.data.frame(table(true = factor(y, 0:(K - 1)), pred = factor(pred, 0:(K - 1))))
cm$share <- ave(cm$Freq, cm$true, FUN = function(v) v / sum(v))
p4 <- ggplot(cm, aes(pred, true, fill = share)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = sprintf("%d\n%.0f%%", Freq, 100 * share), colour = share > 0.5), size = 3, lineheight = 0.9) +
  scale_colour_manual(values = c(`FALSE` = "black", `TRUE` = "white"), guide = "none") +
  scale_fill_gradient(low = "white", high = "#1b1b1b", limits = c(0, 1), labels = scales::percent, name = "Row %") +
  scale_y_discrete(limits = rev(levels(cm$true))) + coord_equal() +
  labs(x = "Predicted KL grade", y = "True KL grade", title = "Internal test: Swin-T ensemble (final)") +
  theme_paper + theme(legend.position = "right", legend.title = element_text(size = 8), panel.grid = element_blank())
ggsave("gg_confusion_matrix.png", p4, width = 4.6, height = 4.2, dpi = 300)

cat("Saved gg_screening_roc.png, gg_calibration.png, gg_risk_coverage.png, gg_confusion_matrix.png\n")
