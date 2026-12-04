#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_2.R (FIG v3.3 — Unified aspect.ratio=1 Clinical Triad + 2x2 WSI Bento)
# Direct Weakly Supervised H&E (FR-MIL) vs Two-Stage Optical Distillation (StRoMA)
# Dynamically reads exact values & denominators from results/ and plot_data/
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
  data.frame(
    model = model_label,
    fpr = fp[idx] / n_neg,
    tpr = tp[idx] / n_pos,
    stringsAsFactors = FALSE
  )
}

fmt_p <- function(p) {
  ifelse(p < 0.0001, sprintf("%.2e", p), sprintf("%.4f", p))
}

oof_df   <- read.delim("plot_data/gate5_crossmodal_oof_patients.tsv", stringsAsFactors = FALSE, check.names = FALSE)
perf_df  <- read.delim("results/gate5_crossmodal_performance.tsv", stringsAsFactors = FALSE, check.names = FALSE)
inc_df   <- read.delim("results/gate5_crossmodal_increment_inference.tsv", stringsAsFactors = FALSE, check.names = FALSE)
ab_inc   <- read.delim("results/r1_a2_mil_abmil_increment.tsv", stringsAsFactors = FALSE, check.names = FALSE)
h2h_df   <- read.delim("results/r1_a2_mil_head_to_head.tsv", stringsAsFactors = FALSE, check.names = FALSE)
cal_df   <- read.delim("plot_data/gate2_calibration_bins.tsv", stringsAsFactors = FALSE, check.names = FALSE)
dca_df   <- read.delim("plot_data/gate2_dca_points.tsv", stringsAsFactors = FALSE, check.names = FALSE)
tiles_df <- read.delim("plot_data/gate5_wsi_tile_attention_examples.tsv", stringsAsFactors = FALSE, check.names = FALSE)
case_sum <- read.delim("results/gate5_wsi_attention_case_summary.tsv", stringsAsFactors = FALSE, check.names = FALSE)

get_perf <- function(grp, base, strat, mod, col) {
  r <- perf_df[perf_df$grouping == grp & perf_df$baseline == base & perf_df$stratum == strat & perf_df$model == mod, , drop = FALSE]
  as.numeric(r[[col]][1])
}
get_inc <- function(grp, base, strat, mod, st = "delta_auc") {
  src <- if (mod == "clinical_ABMIL") ab_inc else inc_df
  r <- src[src$grouping == grp & src$baseline == base & src$stratum == strat & src$model == mod & src$stat == st, , drop = FALSE]
  list(
    est = as.numeric(r$estimate[1]),
    p = as.numeric(r$cluster_p[1]),
    ov_p = as.numeric(r$train_overlap_p[1])
  )
}
get_h2h <- function(grp, base, strat, ma, mb) {
  r <- h2h_df[h2h_df$grouping == grp & h2h_df$baseline == base & h2h_df$stratum == strat & h2h_df$model_a == ma & h2h_df$model_b == mb, , drop = FALSE]
  list(
    est = as.numeric(r$delta_auc[1]),
    p = as.numeric(r$cluster_p[1]),
    ov_p = as.numeric(r$train_overlap_p[1])
  )
}

pal5 <- c("#475569", "#0284C7", "#16A34A", "#7C3AED", "#DC2626")

build_clean_roc_panel <- function(roc_df, inset_lines, subtitle_txt, tag_txt, title_txt) {
  lvls <- levels(roc_df$model)
  p_raw <- ggplot(roc_df, aes(x = fpr, y = tpr, colour = model)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#94A3B8", linewidth = 0.48) +
    geom_line(linewidth = 0.92, alpha = 0.95) +
    annotate(
      "label",
      x = 0.025, y = 0.975,
      hjust = 0, vjust = 1,
      label = paste(inset_lines, collapse = "\n"),
      size = 2.38, fontface = "bold", colour = "#0F172A",
      fill = scales::alpha("#F8FAFC", 0.92),
      label.size = 0.25, lineheight = 0.98
    ) +
    scale_colour_manual(values = stats::setNames(pal5[seq_along(lvls)], lvls), name = NULL) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    labs(x = "1 - Specificity (False Positive Rate)", y = "Sensitivity (True Positive Rate)") +
    theme_sci_pub(base_size = 9.0, legend_pos = "none") +
    theme_legend_inside("bottomright", ncol = 1, text_size = 7.1, bg_alpha = 0.92)
  style_sci_panel(p_raw, tag_txt, title_txt, subtitle_text = subtitle_txt)
}

# ==============================================================================
# Top Row (Unified 1:1:1 aspect.ratio=1 Clinical Prediction Triad: ROC | Calibration | ΔDCA)
# ==============================================================================

# Panel A: 22-Site Holdout ROC (N = 322, Pre-Staging Grade Baseline)
sub_a <- oof_df[oof_df$grouping == "TSS" & oof_df$baseline == "biopsy_proxy", , drop = FALSE]
n_tss_all <- length(unique(sub_a$TSS))
lbl_a_clin <- sprintf("Pre-Staging Grade (%.3f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical", "AUC"))
lbl_a_rna  <- sprintf("+ Cross-Fit RNA (%.3f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_RNA", "AUC"))
lbl_a_str  <- sprintf("+ StRoMA WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_StRoMA", "AUC"))
lbl_a_abm  <- sprintf("+ ABMIL WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_ABMIL", "AUC"))
lbl_a_frm  <- sprintf("+ FR-MIL WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_FRMIL", "AUC"))

roc_a <- rbind(
  compute_roc_df(sub_a$pN_plus, sub_a$clinical, lbl_a_clin),
  compute_roc_df(sub_a$pN_plus, sub_a$clinical_RNA, lbl_a_rna),
  compute_roc_df(sub_a$pN_plus, sub_a$clinical_StRoMA, lbl_a_str),
  compute_roc_df(sub_a$pN_plus, sub_a$clinical_ABMIL, lbl_a_abm),
  compute_roc_df(sub_a$pN_plus, sub_a$clinical_FRMIL, lbl_a_frm)
)
roc_a$model <- factor(roc_a$model, levels = c(lbl_a_clin, lbl_a_rna, lbl_a_str, lbl_a_abm, lbl_a_frm))

inc_a_frm <- get_inc("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_FRMIL", "delta_auc")
inc_a_abm <- get_inc("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_ABMIL", "delta_auc")
h2h_a_fs  <- get_h2h("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_FRMIL", "clinical_StRoMA")

inset_a <- c(
  sprintf("FR-MIL Δ = %+.3f (clust P=%s; ovlp P=%s)", inc_a_frm$est, fmt_p(inc_a_frm$p), fmt_p(inc_a_frm$ov_p)),
  sprintf("ABMIL Δ = %+.3f (clust P=%s; ovlp P=%s)", inc_a_abm$est, fmt_p(inc_a_abm$p), fmt_p(inc_a_abm$ov_p)),
  sprintf("FR-MIL - StRoMA Δ = %+.3f (clust P=%s)", h2h_a_fs$est, fmt_p(h2h_a_fs$p))
)

pA <- build_clean_roc_panel(
  roc_df = roc_a,
  inset_lines = inset_a,
  subtitle_txt = sprintf("%d-Site Holdout (N = %d, Pre-Staging Grade Baseline)", n_tss_all, nrow(sub_a)),
  tag_txt = "A",
  title_txt = sprintf("%d-Site Holdout ROC Comparison", n_tss_all)
)

# Panel B: 22-Site Holdout Calibration Curve (Full 0-1 Unit Square, 0.10-Width Bins with n >= 10)
cal_sub <- cal_df[
  cal_df$grouping == "TSS" &
    cal_df$baseline == "biopsy_proxy" &
    cal_df$stratum == "all_pT1_T4" &
    !is.na(cal_df$avg_predicted) &
    cal_df$bin_n >= 10,
  , drop = FALSE
]
mod_cal_map <- c(
  "clinical"        = sprintf("Pre-Staging (Slope %.2f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical", "calibration_slope")),
  "clinical_RNA"    = sprintf("+ Cross-Fit RNA (%.2f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_RNA", "calibration_slope")),
  "clinical_StRoMA" = sprintf("+ StRoMA WSI (%.2f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_StRoMA", "calibration_slope")),
  "clinical_ABMIL"  = sprintf("+ ABMIL WSI (%.2f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_ABMIL", "calibration_slope")),
  "clinical_FRMIL"  = sprintf("+ FR-MIL WSI (%.2f)", get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_FRMIL", "calibration_slope"))
)
cal_sub$Model_Cal <- factor(mod_cal_map[cal_sub$model], levels = unname(mod_cal_map))
cal_sub$ci_lo_clean <- ifelse(cal_sub$model == "clinical_FRMIL", cal_sub$obs_ci_low, NA_real_)
cal_sub$ci_hi_clean <- ifelse(cal_sub$model == "clinical_FRMIL", cal_sub$obs_ci_high, NA_real_)
null_brier_all <- get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical", "null_brier")

sub_b <- sprintf(
  "Brier: %.3f (Null %.3f) -> %.3f (+ABMIL) / %.3f (+FR-MIL); Bins n >= 10",
  get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical", "Brier"),
  null_brier_all,
  get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_ABMIL", "Brier"),
  get_perf("TSS", "biopsy_proxy", "all_pT1_T4", "clinical_FRMIL", "Brier")
)

pB_base <- plot_calibration_curve(
  cal_df = cal_sub,
  pred_col = "avg_predicted",
  obs_col = "avg_observed",
  model_col = "Model_Cal",
  low_col = "ci_lo_clean",
  high_col = "ci_hi_clean",
  xlab = "Predicted Nodal Metastasis Probability",
  ylab = "Observed Nodal Metastasis Fraction",
  palette = "lancet"
) +
  scale_colour_manual(values = stats::setNames(pal5, unname(mod_cal_map)), name = NULL) +
  scale_fill_manual(values = stats::setNames(pal5, unname(mod_cal_map)), guide = "none") +
  coord_equal(xlim = c(0.0, 1.0), ylim = c(0.0, 1.0), expand = FALSE) +
  theme_legend_inside("topleft", ncol = 1, text_size = 7.1, bg_alpha = 0.92)

pB <- style_sci_panel(pB_base, "B", sprintf("%d-Site Probability Calibration", n_tss_all), subtitle_text = sub_b)

# Panel C: 22-Site Incremental Decision Curve Analysis (ΔNet Benefit vs Pre-Staging Grade Baseline)
dca_sub <- dca_df[
  dca_df$grouping == "TSS" &
    dca_df$baseline == "biopsy_proxy" &
    dca_df$stratum == "all_pT1_T4" &
    is.finite(dca_df$model_net_benefit),
  , drop = FALSE
]
dca_ref <- dca_sub[dca_sub$model == "clinical", c("threshold", "model_net_benefit"), drop = FALSE]
colnames(dca_ref)[2] <- "base_nb"
dca_m <- merge(dca_sub, dca_ref, by = "threshold")
dca_m$delta_nb <- dca_m$model_net_benefit - dca_m$base_nb

dca_f_win <- dca_m[dca_m$model == "clinical_FRMIL" & dca_m$threshold >= 0.339 & dca_m$threshold <= 0.501, , drop = FALSE]
dca_a_win <- dca_m[dca_m$model == "clinical_ABMIL" & dca_m$threshold >= 0.339 & dca_m$threshold <= 0.501, , drop = FALSE]
n_pos_frm <- sum(dca_f_win$delta_nb > 0)
n_pos_abm <- sum(dca_a_win$delta_nb > 0)
n_tot_nb  <- nrow(dca_f_win)

mod_dca_map <- c(
  "clinical"        = "Pre-Staging Baseline (Ref = 0)",
  "clinical_RNA"    = "+ Cross-Fit 4-Gene RNA",
  "clinical_StRoMA" = "+ StRoMA WSI",
  "clinical_ABMIL"  = "+ ABMIL WSI",
  "clinical_FRMIL"  = "+ FR-MIL WSI"
)
dca_m <- dca_m[dca_m$model %in% names(mod_dca_map), , drop = FALSE]
dca_m$Model_Lbl <- factor(mod_dca_map[dca_m$model], levels = unname(mod_dca_map))

pC_base <- ggplot(dca_m, aes(x = threshold, y = delta_nb, colour = Model_Lbl, linetype = Model_Lbl)) +
  annotate("rect", xmin = 0.34, xmax = 0.50, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.52) +
  geom_line(linewidth = 0.88) +
  scale_colour_manual(values = stats::setNames(pal5, unname(mod_dca_map)), name = NULL) +
  scale_linetype_manual(
    values = stats::setNames(c("dashed", "solid", "solid", "solid", "solid"), unname(mod_dca_map)),
    name = NULL
  ) +
  coord_cartesian(xlim = c(0.01, 0.50), ylim = c(-0.0135, 0.0135), expand = FALSE) +
  labs(
    x = "Decision Threshold Probability (0.01 to 0.50)",
    y = "Incremental Net Benefit vs Baseline (ΔNB)"
  ) +
  theme_sci_pub(base_size = 9.0, legend_pos = "none") +
  theme(aspect.ratio = 1) +
  theme_legend_inside("topleft", ncol = 1, text_size = 7.1, bg_alpha = 0.92)

pC <- style_sci_panel(
  pC_base, "C", sprintf("%d-Site Incremental Decision Curve", n_tss_all),
  subtitle_text = sprintf("0.34-0.50 Window: FR-MIL > 0 at %d/%d, ABMIL at %d/%d Grid Points", n_pos_frm, n_tot_nb, n_pos_abm, n_tot_nb)
)

# ==============================================================================
# Bottom Row (Asymmetric Staggered Row: Superficial T1-T2 ROC D | Wide 2x2 WSI Tile Hero E)
# ==============================================================================

# Panel D: Anatomy-Aligned Superficial T1-T2 Surgical ROC (12-Site Holdout, Zero Overlap)
sub_d <- oof_df[oof_df$grouping == "TSS" & oof_df$baseline == "biopsy_proxy" & oof_df$pT_anatomic <= 2, , drop = FALSE]
lbl_d_clin <- sprintf("Pre-Staging Grade (%.3f)", get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical", "AUC"))
lbl_d_rna  <- sprintf("+ Cross-Fit RNA (%.3f)", get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_RNA", "AUC"))
lbl_d_str  <- sprintf("+ StRoMA WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_StRoMA", "AUC"))
lbl_d_abm  <- sprintf("+ ABMIL WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_ABMIL", "AUC"))
lbl_d_frm  <- sprintf("+ FR-MIL WSI (%.3f)", get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_FRMIL", "AUC"))

roc_d <- rbind(
  compute_roc_df(sub_d$pN_plus, sub_d$clinical, lbl_d_clin),
  compute_roc_df(sub_d$pN_plus, sub_d$clinical_RNA, lbl_d_rna),
  compute_roc_df(sub_d$pN_plus, sub_d$clinical_StRoMA, lbl_d_str),
  compute_roc_df(sub_d$pN_plus, sub_d$clinical_ABMIL, lbl_d_abm),
  compute_roc_df(sub_d$pN_plus, sub_d$clinical_FRMIL, lbl_d_frm)
)
roc_d$model <- factor(roc_d$model, levels = c(lbl_d_clin, lbl_d_rna, lbl_d_str, lbl_d_abm, lbl_d_frm))

inc_d_abm   <- get_inc("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_ABMIL", "delta_auc")
inc_d_frm   <- get_inc("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_FRMIL", "delta_auc")
h2h_d_as    <- get_h2h("TSS", "specimen_ajcc8", "anatomy_pT1_T2", "clinical_ABMIL", "clinical_StRoMA")
n_tss_d     <- as.integer(get_perf("TSS", "biopsy_proxy", "anatomy_pT1_T2", "clinical_FRMIL", "TSS_n"))
auc_pat_frm <- get_perf("patient", "biopsy_proxy", "anatomy_pT1_T2", "clinical_FRMIL", "AUC")
auc_pat_abm <- get_perf("patient", "biopsy_proxy", "anatomy_pT1_T2", "clinical_ABMIL", "AUC")

inset_d <- c(
  sprintf("12-Site ABMIL Δ = %+.3f (clust P=%s)", inc_d_abm$est, fmt_p(inc_d_abm$p)),
  sprintf("12-Site FR-MIL Δ = %+.3f (clust P=%s)", inc_d_frm$est, fmt_p(inc_d_frm$p)),
  sprintf("Patient CV AUC: FR-MIL %.3f | ABMIL %.3f", auc_pat_frm, auc_pat_abm)
)

pD <- build_clean_roc_panel(
  roc_df = roc_d,
  inset_lines = inset_d,
  subtitle_txt = sprintf("Anatomy T1-T2 %d-Site Holdout (N = %d: %d pN0 / %d pN+)", n_tss_d, nrow(sub_d), sum(sub_d$pN_plus == 0), sum(sub_d$pN_plus == 1)),
  tag_txt = "D",
  title_txt = "Superficial T1-T2 Surgical ROC"
)

# Panel E (Wide 2x2 Spatial Hero): Deterministic 128-Tile Equal-Spaced Readback
rep_cases <- c("TCGA-BR-8486", "TCGA-HU-8244", "TCGA-BR-A453", "TCGA-CG-4438")
t_sub <- tiles_df[tiles_df$case_id %in% rep_cases, , drop = FALSE]
n_tss_disp <- length(unique(case_sum$source_TSS[case_sum$case_id %in% rep_cases]))
n_tss_ver  <- length(unique(case_sum$source_TSS))

t_list <- lapply(rep_cases, function(cid) {
  d <- t_sub[t_sub$case_id == cid, , drop = FALSE]
  ci <- case_sum[case_sum$case_id == cid, , drop = FALSE]
  d$x_mm <- (d$grid_x_source_px - min(d$grid_x_source_px)) / 1000.0
  d$y_mm <- (max(d$grid_y_source_px) - d$grid_y_source_px) / 1000.0
  d$att_scaled <- (d$FR_MIL_attention - min(d$FR_MIL_attention)) / (max(d$FR_MIL_attention) - min(d$FR_MIL_attention) + 1e-9)
  grp_txt <- ifelse(ci$example_group[1] == "low_risk", "Low-Risk Held-Out", "High-Risk Held-Out")
  pn_txt <- ifelse(ci$pN_plus[1] == 1, "pN+", "pN0")
  d$facet_lbl <- sprintf("%s (%s, %s)\nHeld-Out Prob = %.2f | Site %s", cid, grp_txt, pn_txt, ci$risk_probability[1], ci$source_TSS[1])
  d
})
t_plot <- do.call(rbind, t_list)
t_plot$facet_lbl <- factor(t_plot$facet_lbl, levels = unique(t_plot$facet_lbl))
t_plot$logit_cap <- pmax(pmin(t_plot$FR_MIL_instance_logit, 9), -9)

pE_raw <- ggplot(t_plot, aes(x = x_mm, y = y_mm)) +
  geom_point(aes(colour = logit_cap, size = att_scaled), shape = 15, alpha = 0.92) +
  geom_point(data = t_plot[as.logical(t_plot$FR_MIL_anchor), , drop = FALSE], shape = 22, fill = NA, colour = "#0F172A", size = 4.0, stroke = 0.85) +
  scale_colour_gradient2(
    low = "#1D4ED8", mid = "#CBD5E1", high = "#B91C1C", midpoint = 0,
    limits = c(-9, 9), name = "FR-MIL Tile Logit"
  ) +
  scale_size_continuous(range = c(1.6, 3.6), name = "Norm. Attention") +
  coord_equal() +
  facet_wrap(~facet_lbl, ncol = 2) +
  labs(
    x = "Relative Source Slide X (10\u00b3 px)",
    y = "Relative Source Y (10\u00b3 px)"
  ) +
  theme_sci_pub(base_size = 9.0, legend_pos = "right") +
  theme(
    panel.background = element_rect(fill = "#F8FAFC", colour = "#CBD5E1", linewidth = 0.45),
    strip.text = element_text(size = 7.5, face = "bold"),
    legend.box.spacing = unit(2.5, "mm")
  )

pE <- style_sci_panel(
  pE_raw, "E",
  "Deterministic 128-Tile Slide Readback (Logits & Attention)",
  subtitle_text = sprintf(
    "%d Displayed Slides / %d Sites (%d Equal-Spaced Tiles; %d Checkpoint Slides / %d Sites / %s Tiles Verified)",
    length(rep_cases), n_tss_disp, nrow(t_plot), nrow(case_sum), n_tss_ver, format(nrow(tiles_df), big.mark = ",")
  )
)

# Unified 1:1:1 Clinical Triad (A | B | C) over Asymmetric Row (Square ROC D | 1.72x Wide 2x2 Spatial Hero E)
top_triad <- (pA | pB | pC) + plot_layout(widths = c(1.0, 1.0, 1.0))
bot_bento <- (pD | pE) + plot_layout(widths = c(1.0, 1.72))

fig2 <- (top_triad / bot_bento) +
  plot_layout(heights = c(1.0, 1.15)) +
  plot_annotation(theme = theme(plot.margin = margin(10, 12, 10, 12)))

save_pub_figure(fig2, "Figure/Figure_2", width_in = 16.6, height_in = 11.8)
message("Rendered Figure/Figure_2.png and Figure/Figure_2.pdf (v3.3 Clinical Triad + Bento) successfully.")
