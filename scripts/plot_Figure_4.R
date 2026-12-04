#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_4.R (FIG v3.3 — Zero-Forest Patient Distribution Raincloud + Staggered Bento)
# Multi-Cohort External Microarray Evaluation & Within-Panel Relative-Rank Diagnostics
# Dynamically reads exact values & denominators from results/, metadata/mca/, and plot_data/
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
  library(ggdist)
})

source("./fig_primitives/sci_pub_plot_primitives.R")

save_pub_figure <- function(fig_obj, out_stem, width_in, height_in) {
  stem_name <- basename(out_stem)
  save_sci_figure(
    plot_obj = fig_obj,
    tiff_path = file.path("Figure", "All_Figures_TIFF", paste0(stem_name, ".tiff")),
    width_in = width_in,
    height_in = height_in,
    png_path = file.path("Figure", "PNG_Previews", paste0(stem_name, ".png")),
    pdf_path = file.path("Figure", "PDF_Vector", paste0(stem_name, ".pdf")),
    tiff_dpi = 600,
    png_dpi = 300,
    pdf_backend = "native_helvetica"
  )
}

compute_roc_df <- function(y_true, y_score, model_label) {
  ok <- is.finite(y_true) & is.finite(y_score)
  y <- as.integer(y_true[ok])
  s <- as.numeric(y_score[ok])
  ord <- order(s, decreasing = TRUE)
  y <- y[ord]
  s <- s[ord]
  n_pos <- sum(y == 1)
  n_neg <- sum(y == 0)
  tp <- c(0, cumsum(y == 1))
  fp <- c(0, cumsum(y == 0))
  idx <- unique(c(1, which(!duplicated(s, fromLast = TRUE)) + 1, length(tp)))
  data.frame(model = model_label, fpr = fp[idx] / n_neg, tpr = tp[idx] / n_pos, stringsAsFactors = FALSE)
}

fmt_p <- function(p) {
  ifelse(is.na(p), "NA", ifelse(p < 0.001, sprintf("%.2e", p), sprintf("%.4f", p)))
}

or_ext   <- read.delim("results/gate4_adjusted_OR_LRT.tsv", stringsAsFactors = FALSE, check.names = FALSE)
meta_fe  <- read.delim("results/gate4_fixed_effect_independent_centers.tsv", stringsAsFactors = FALSE, check.names = FALSE)
rank_rb  <- read.delim("metadata/mca/platform_rank_readback.tsv", stringsAsFactors = FALSE, check.names = FALSE)
pred_inc <- read.delim("results/gate4_prediction_increment.tsv", stringsAsFactors = FALSE, check.names = FALSE)
prob_ext <- read.delim("plot_data/gate4_patient_probabilities.tsv", stringsAsFactors = FALSE, check.names = FALSE)

# Panel A (Top-Left 1.0): Patient-Level 4-Gene Stromal RNA Score Raincloud Across External Cohorts
coh_order <- c("GSE62254", "GSE13861", "GSE84437")
plat_map  <- c("GSE62254" = "GPL570", "GSE13861" = "GPL6884, Explor. Unpooled", "GSE84437" = "GPL6947")

pat_a <- prob_ext[
  prob_ext$track == "A_frozen_no_refit" &
    prob_ext$stratum == "all_source_pT" &
    prob_ext$cohort %in% coh_order,
  , drop = FALSE
]
pat_a$score_val <- as.numeric(pat_a$Frontier_Crosslink_RNA)
pat_a$nodal_grp <- factor(ifelse(as.integer(pat_a$pN_plus) == 1, "pN+", "pN0"), levels = c("pN0", "pN+"))

coh_lbl_vec <- sapply(coh_order, function(cid) {
  sub_c <- pat_a[pat_a$cohort == cid, , drop = FALSE]
  n0 <- sum(sub_c$nodal_grp == "pN0")
  n1 <- sum(sub_c$nodal_grp == "pN+")
  sprintf("%s (%s)\nn = %d (%d pN0 / %d pN+)", cid, plat_map[[cid]], nrow(sub_c), n0, n1)
})
names(coh_lbl_vec) <- coh_order
pat_a$coh_lbl <- factor(coh_lbl_vec[pat_a$cohort], levels = unname(coh_lbl_vec))

or_badges <- do.call(rbind, lapply(seq_along(coh_order), function(i) {
  cid <- coh_order[i]
  r <- or_ext[or_ext$cohort == cid & or_ext$stratum == "all_source_pT" & or_ext$specification == "main" & or_ext$exposure == "Frontier_Crosslink_RNA", , drop = FALSE]
  txt <- sprintf("Adj. OR = %.2f (%.2f-%.2f)\nP = %s", as.numeric(r$OR[1]), as.numeric(r$OR_ci_low[1]), as.numeric(r$OR_ci_high[1]), fmt_p(r$OR_p[1]))
  if (cid == "GSE62254") {
    r_t2 <- or_ext[or_ext$cohort == "GSE62254" & or_ext$stratum == "source_T2" & or_ext$specification == "main" & or_ext$exposure == "Frontier_Crosslink_RNA", , drop = FALSE]
    txt <- paste0(txt, sprintf(" | T2 OR = %.2f (P = %s)", as.numeric(r_t2$OR[1]), fmt_p(r_t2$OR_p[1])))
  }
  data.frame(x_pos = i, coh_lbl = factor(coh_lbl_vec[[cid]], levels = unname(coh_lbl_vec)), badge = txt, stringsAsFactors = FALSE)
}))

yr_a <- range(pat_a$score_val, na.rm = TRUE)
y_span_a <- diff(yr_a)

sub_a <- sprintf(
  "Two-center pool (GSE62254 + GSE84437, N = %d): OR = %.2f (P = %s; Q = %.2f, I2 = %.1f%%)",
  as.integer(meta_fe$N[1]), as.numeric(meta_fe$OR[1]), fmt_p(meta_fe$P[1]),
  as.numeric(meta_fe$Q[1]), as.numeric(meta_fe$I2[1])
)

pA_raw <- ggplot(pat_a, aes(x = coh_lbl, y = score_val, fill = nodal_grp, colour = nodal_grp)) +
  geom_hline(yintercept = 0, linetype = "dotted", colour = "#64748B", linewidth = 0.45) +
  ggdist::stat_halfeye(
    adjust = 0.85, width = 0.44, .width = 0, justification = -0.22,
    point_colour = NA, alpha = 0.58, colour = NA,
    position = position_dodge(width = 0.60)
  ) +
  geom_boxplot(
    width = 0.18, outlier.shape = NA, alpha = 0.90, colour = "#0F172A", linewidth = 0.44,
    position = position_dodge(width = 0.60), show.legend = FALSE
  ) +
  geom_point(
    position = position_jitterdodge(jitter.width = 0.07, jitter.height = 0, dodge.width = 0.60, seed = 42),
    size = 0.90, alpha = 0.52, shape = 16
  ) +
  geom_text(
    data = or_badges,
    aes(x = coh_lbl, y = yr_a[2] + 0.16 * y_span_a, label = badge),
    inherit.aes = FALSE, size = 2.32, fontface = "bold", colour = "#1E293B", lineheight = 0.95
  ) +
  scale_fill_manual(values = c("pN0" = "#0284C7", "pN+" = "#DC2626"), name = "Nodal Status") +
  scale_colour_manual(values = c("pN0" = "#0284C7", "pN+" = "#DC2626"), name = "Nodal Status") +
  coord_cartesian(ylim = c(yr_a[1] - 0.12 * y_span_a, yr_a[2] + 0.32 * y_span_a)) +
  labs(
    x = NULL,
    y = "Locked 4-Gene Stromal Score (Discovery SD)"
  ) +
  theme_sci_pub(base_size = 9.0, legend_pos = "none") +
  theme_legend_inside("bottomleft", ncol = 2, text_size = 7.5, bg_alpha = 0.92) +
  theme(axis.text.x = element_text(size = 7.9, face = "bold"))

pA <- style_sci_panel(
  pA_raw, "A",
  "External Patient-Level Stromal Score Distributions",
  subtitle_text = sub_a
)

# Panel B (Top-Right Wide 1.42): Single-Gene Multivariable Direction Dot-Heatmap (Dynamic N!)
sg_df <- or_ext[
  or_ext$specification == "predeclared_gene_direction" &
    or_ext$exposure %in% c("PDPN", "FAP", "COL11A1", "LOXL2"),
  , drop = FALSE
]
sg_df$log_or <- log(as.numeric(sg_df$OR))
sg_spec_order <- data.frame(
  cohort  = c("GSE62254", "GSE62254", "GSE84437", "GSE84437", "GSE13861", "GSE13861"),
  stratum = c("source_T2", "all_source_pT", "all_source_pT", "source_pT1_T2", "all_source_pT", "source_pT1_T2"),
  short   = c("T2", "All", "All", "T1-T2", "All", "T1-T2"),
  stringsAsFactors = FALSE
)
sg_spec_order$key <- paste0(sg_spec_order$cohort, "|", sg_spec_order$stratum)
sg_spec_order$col_lbl <- sapply(seq_len(nrow(sg_spec_order)), function(i) {
  k <- sg_spec_order$key[i]
  r_k <- sg_df[paste0(sg_df$cohort, "|", sg_df$stratum) == k, , drop = FALSE]
  sprintf("%s %s (n=%d)", sg_spec_order$cohort[i], sg_spec_order$short[i], as.integer(r_k$N[1]))
})

sg_df$key <- paste0(sg_df$cohort, "|", sg_df$stratum)
sg_df <- sg_df[sg_df$key %in% sg_spec_order$key, , drop = FALSE]
lbl_lookup <- stats::setNames(sg_spec_order$col_lbl, sg_spec_order$key)
sg_df$col_lbl <- factor(lbl_lookup[sg_df$key], levels = sg_spec_order$col_lbl)
sg_df$gene_lbl <- factor(sg_df$exposure, levels = c("LOXL2", "COL11A1", "FAP", "PDPN"))
sg_df$is_nd <- is.na(sg_df$OR_p)

pdpn_84     <- sg_df[sg_df$cohort == "GSE84437" & sg_df$stratum == "all_source_pT" & sg_df$exposure == "PDPN", , drop = FALSE]
pdpn_84_t12 <- sg_df[sg_df$cohort == "GSE84437" & sg_df$stratum == "source_pT1_T2" & sg_df$exposure == "PDPN", , drop = FALSE]
sub_b <- sprintf(
  "GSE84437 single-gene PDPN remains positive: All OR = %.2f (P = %s); T1-T2 OR = %.2f (LRT P = %s)",
  as.numeric(pdpn_84$OR[1]), fmt_p(pdpn_84$OR_p[1]),
  as.numeric(pdpn_84_t12$OR[1]), fmt_p(pdpn_84_t12$LRT_p[1])
)

pB <- plot_effect_dot_heatmap(
  df = sg_df,
  row_col = "gene_lbl",
  col_col = "col_lbl",
  effect_col = "log_or",
  p_col = "OR_p",
  nd_col = "is_nd",
  effect_lim = 0.85,
  effect_name = "log(OR)",
  subtitle = sub_b,
  tag = "B",
  title = "Single-Gene Multivariable Direction Across External Cohorts"
)

# Panel C (Bottom-Left Wide 1.22): Cross-Assay Within-Panel Rank Shift & Dispersion (Discrete Dodged Intervals!)
rk <- rank_rb
rk$plat_lbl <- factor(
  sprintf("%s\n(%s, profiled n=%d)", rk$cohort, rk$assay, rk$n),
  levels = unique(sprintf("%s\n(%s, profiled n=%d)", rk$cohort, rk$assay, rk$n))
)
rk$gene_w <- sprintf("%s (w = %+.3f)", rk$gene, rk$weight)
rk$gene_w <- factor(rk$gene_w, levels = unique(rk$gene_w))
rk$low_r <- pmax(0, rk$mean_rank - rk$sd_rank)
rk$high_r <- pmin(1, rk$mean_rank + rk$sd_rank)

col_tcga <- rk[rk$cohort == "TCGA-STAD" & rk$gene == "COL11A1", , drop = FALSE]
col_62   <- rk[rk$cohort == "GSE62254" & rk$gene == "COL11A1", , drop = FALSE]
col_84   <- rk[rk$cohort == "GSE84437" & rk$gene == "COL11A1", , drop = FALSE]
sub_c <- sprintf(
  "COL11A1 rank SD narrows from %.3f (GPL570) / %.3f (RNA-seq) to %.3f (GPL6947); all profiled tumors",
  col_62$sd_rank[1], col_tcga$sd_rank[1], col_84$sd_rank[1]
)

pd_c <- position_dodge(width = 0.54)
pC_raw <- ggplot(rk, aes(x = plat_lbl, y = mean_rank, colour = gene_w)) +
  geom_hline(yintercept = 0.50, linetype = "dotted", colour = "#94A3B8", linewidth = 0.45) +
  geom_linerange(aes(ymin = low_r, ymax = high_r), position = pd_c, linewidth = 0.85, alpha = 0.88) +
  geom_point(aes(size = sd_rank), position = pd_c, alpha = 0.96) +
  scale_colour_manual(values = get_sci_palette("npg", 4), name = "Locked Gene (Weight)") +
  scale_size_continuous(range = c(2.0, 4.4), guide = "none") +
  coord_cartesian(ylim = c(0, 1.08)) +
  labs(
    x = "Transcriptomic Assay Platform and Cohort (Point Size = Rank SD)",
    y = "Within-10-Gene Relative Rank (Mean +/- 1 SD)"
  ) +
  theme_sci_pub(base_size = 9.2, legend_pos = "none") +
  theme_legend_inside("topleft", ncol = 1, text_size = 7.4, bg_alpha = 0.92) +
  guides(colour = guide_legend(ncol = 2, byrow = TRUE, title.position = "top"))

pC <- style_sci_panel(pC_raw, "C", "Cross-Assay Within-Panel Rank Shift & Dispersion", subtitle_text = sub_c)

# Panel D (Bottom-Right Square 1.0): External Fixed-Parameter ROC
get_ext_inc <- function(coh, strat) {
  r <- pred_inc[pred_inc$cohort == coh & pred_inc$stratum == strat & pred_inc$track == "A_frozen_no_refit", , drop = FALSE]
  list(
    b = as.numeric(r$auc_baseline[1]),
    p = as.numeric(r$auc_plus[1]),
    d = as.numeric(r$delta_auc[1]),
    pv = as.numeric(r$delta_auc_delong_p[1]),
    n = as.integer(r$N[1])
  )
}
i_62  <- get_ext_inc("GSE62254", "source_T2")
i_13a <- get_ext_inc("GSE13861", "all_source_pT")
i_13e <- get_ext_inc("GSE13861", "source_pT1_T2")
i_84  <- get_ext_inc("GSE84437", "all_source_pT")

pr_sub <- function(coh, strat) {
  prob_ext[prob_ext$cohort == coh & prob_ext$stratum == strat & prob_ext$track == "A_frozen_no_refit", , drop = FALSE]
}
d62  <- pr_sub("GSE62254", "source_T2")
d13a <- pr_sub("GSE13861", "all_source_pT")
d13e <- pr_sub("GSE13861", "source_pT1_T2")
d84  <- pr_sub("GSE84437", "all_source_pT")

l1 <- sprintf("GSE62254 T2 +RNA %.3f (Base %.3f)", i_62$p, i_62$b)
l2 <- sprintf("GSE13861 All* +RNA %.3f (Base %.3f)", i_13a$p, i_13a$b)
l3 <- sprintf("GSE13861 T1-T2* +RNA %.3f (Base %.3f)", i_13e$p, i_13e$b)
l4 <- sprintf("GSE84437 All +RNA %.3f (Base %.3f)", i_84$p, i_84$b)

roc_d <- rbind(
  compute_roc_df(d62$pN_plus, d62$probability_plus, l1),
  compute_roc_df(d13a$pN_plus, d13a$probability_plus, l2),
  compute_roc_df(d13e$pN_plus, d13e$probability_plus, l3),
  compute_roc_df(d84$pN_plus, d84$probability_plus, l4)
)
roc_d$model <- factor(roc_d$model, levels = c(l1, l2, l3, l4))

inset_d <- c(
  sprintf("GSE62254 T2 (n=%d): Δ %+.3f (P=%s)", i_62$n, i_62$d, fmt_p(i_62$pv)),
  sprintf("GSE13861 All* (n=%d): Δ %+.3f (P=%s)", i_13a$n, i_13a$d, fmt_p(i_13a$pv)),
  sprintf("GSE13861 T1-T2* (n=%d): Δ %+.3f (P=%s)", i_13e$n, i_13e$d, fmt_p(i_13e$pv)),
  sprintf("GSE84437 All (n=%d): Δ %+.3f (P=%s)", i_84$n, i_84$d, fmt_p(i_84$pv))
)

jco4 <- get_sci_palette("jco", 4)
pD_raw <- ggplot(roc_d, aes(x = fpr, y = tpr, colour = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#94A3B8", linewidth = 0.48) +
  geom_line(linewidth = 0.92, alpha = 0.95) +
  annotate(
    "label",
    x = 0.025, y = 0.975,
    hjust = 0, vjust = 1,
    label = paste(inset_d, collapse = "\n"),
    size = 2.35, fontface = "bold", colour = "#0F172A",
    fill = scales::alpha("#F8FAFC", 0.92),
    label.size = 0.25, lineheight = 0.98
  ) +
  scale_colour_manual(values = stats::setNames(jco4, levels(roc_d$model)), name = NULL) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
  labs(x = "1 - Specificity (False Positive Rate)", y = "Sensitivity (True Positive Rate)") +
  theme_sci_pub(base_size = 9.0, legend_pos = "none") +
  theme_legend_inside("bottomright", ncol = 1, text_size = 6.95, bg_alpha = 0.92)

pD <- style_sci_panel(
  pD_raw, "D",
  "External Fixed-Parameter Augmented ROC",
  subtitle_text = "Locked Discovery Logistic Parameters (*Exploratory Unpooled Yonsei)"
)

# Official v3.3 Staggered Interlock Bento Preset: Top (1 : 1.42) / Bottom (1.22 : 1)
fig4 <- assemble_sci_bento(
  list(pA, pB, pC, pD),
  preset = "asymmetric_quad_4"
)

save_pub_figure(fig4, "Figure/Figure_4", width_in = 17.2, height_in = 11.8)
message("Rendered Figure/Figure_4.png and Figure/Figure_4.pdf (v3.3 Zero-Forest Raincloud + Bento) successfully.")
