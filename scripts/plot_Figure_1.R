#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_1.R (FIG v2.2 — 2D Bento Spanning, Specificity Columns & Zero-Stick Audit)
# Smooth-Muscle-Deconfounded Discovery Funnel, Housekeeping Specificity & Optical Readability
# Dynamically reads exact values from results/ and plot_data/ (zero hardcoded stats)
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
  library(ggdist)
  library(ComplexHeatmap)
  library(circlize)
  library(jsonlite)
})

source("scripts/sci_pub_plot_primitives.R")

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

fmt_p <- function(p) {
  ifelse(p < 0.0001, sprintf("%.2e", p), sprintf("%.4f", p))
}

manifest <- read.delim("results/gate2_case_manifest.tsv", stringsAsFactors = FALSE, check.names = FALSE)
oof_pat  <- read.delim("plot_data/gate5_crossmodal_oof_patients.tsv", stringsAsFactors = FALSE, check.names = FALSE)
spec_json <- jsonlite::fromJSON("results/gate2_frozen_score_spec.json")
cfg_json  <- jsonlite::fromJSON("results/gate2_preanalysis_config.json")
c3_df    <- read.delim("results/gate2_C3_specificity.tsv", stringsAsFactors = FALSE, check.names = FALSE)
opt_df   <- read.delim("results/gate2_optical_fidelity.tsv", stringsAsFactors = FALSE, check.names = FALSE)
or_df    <- read.delim("results/gate2_model_based_OR_LRT.tsv", stringsAsFactors = FALSE, check.names = FALSE)

sub_oof <- oof_pat[oof_pat$grouping == "TSS" & oof_pat$baseline == "biopsy_proxy", , drop = FALSE]
m_df <- merge(sub_oof, manifest[, c("case_id", "purity", "grade", "age", "male")], by = "case_id", all.x = TRUE)

m_df$T_group <- ifelse(m_df$pT_anatomic <= 2, "T1-T2", "T3-T4")
m_df$N_group <- ifelse(m_df$pN_plus == 1, "pN+", "pN0")
m_df$Split_group <- factor(
  paste0(m_df$T_group, " | ", m_df$N_group),
  levels = c("T1-T2 | pN0", "T1-T2 | pN+", "T3-T4 | pN0", "T3-T4 | pN+")
)
m_df <- m_df[order(m_df$Split_group, m_df$mol_score), , drop = FALSE]

z_cap <- function(x, lim = 2.4) {
  z <- as.numeric(scale(x))
  pmax(pmin(z, lim), -lim)
}
mat_a <- rbind(
  "4-Gene Stromal RNA Score" = z_cap(m_df$mol_score),
  "StRoMA Optical WSI Score" = z_cap(m_df$stroma_score),
  "ABMIL Raw Bag Logit"      = z_cap(m_df$abmil_logit_raw),
  "FR-MIL Raw Bag Logit"     = z_cap(m_df$frmil_logit_raw),
  "Pre-Staging + RNA Risk"   = z_cap(m_df$clinical_RNA),
  "Pre-Staging + StRoMA"     = z_cap(m_df$clinical_StRoMA),
  "Pre-Staging + ABMIL"      = z_cap(m_df$clinical_ABMIL),
  "Pre-Staging + FR-MIL"     = z_cap(m_df$clinical_FRMIL)
)
colnames(mat_a) <- m_df$case_id

anno_a <- data.frame(
  Nodal = m_df$N_group,
  Depth = m_df$T_group,
  Purity = m_df$purity,
  row.names = m_df$case_id,
  stringsAsFactors = FALSE
)
eff_a <- apply(mat_a, 1, function(v) mean(v[m_df$pN_plus == 1], na.rm = TRUE) - mean(v[m_df$pN_plus == 0], na.rm = TRUE))

col_fun_a <- circlize::colorRamp2(c(-2.2, 0, 2.2), c("#2166AC", "#F8FAFC", "#B2182B"))
vr_pur <- range(anno_a$Purity, na.rm = TRUE)
top_ha_a <- ComplexHeatmap::HeatmapAnnotation(
  df = anno_a,
  col = list(
    Nodal  = c("pN0" = "#0F766E", "pN+" = "#C2410C"),
    Depth  = c("T1-T2" = "#1D4ED8", "T3-T4" = "#7E22CE"),
    Purity = circlize::colorRamp2(c(vr_pur[1], mean(vr_pur), vr_pur[2]), c("#E2E8F0", "#60A5FA", "#1E3A8A"))
  ),
  annotation_name_side = "left",
  annotation_name_gp = gpar(fontsize = 8.0, fontface = "bold"),
  simple_anno_size = unit(3.1, "mm"),
  border = FALSE
)
bar_cols_a <- ifelse(eff_a >= 0, "#B2182B", "#2166AC")
right_ha_a <- ComplexHeatmap::rowAnnotation(
  Effect = ComplexHeatmap::anno_barplot(
    eff_a,
    baseline = 0,
    ylim = c(0, max(0.45, max(eff_a) * 1.15)),
    border = FALSE,
    axis_param = list(side = "bottom", at = c(0, 0.2, 0.4), gp = gpar(fontsize = 7.2)),
    gp = gpar(fill = bar_cols_a, col = NA),
    width = unit(20, "mm")
  ),
  annotation_label = "Effect (dZ)",
  annotation_name_gp = gpar(fontsize = 7.8, fontface = "bold")
)
ht_a <- ComplexHeatmap::Heatmap(
  mat_a,
  name = "Standardized Z",
  col = col_fun_a,
  top_annotation = top_ha_a,
  right_annotation = right_ha_a,
  column_split = m_df$Split_group,
  show_column_names = FALSE,
  row_names_side = "left",
  row_names_gp = gpar(fontsize = 8.2, fontface = "bold"),
  column_title_gp = gpar(fontsize = 8.8, fontface = "bold"),
  cluster_columns = FALSE,
  cluster_rows = FALSE,
  show_row_dend = FALSE,
  show_column_dend = FALSE,
  border = "#334155",
  heatmap_legend_param = list(direction = "horizontal", title_gp = gpar(fontsize = 8, fontface = "bold"), labels_gp = gpar(fontsize = 7.5))
)
old_dev_a <- grDevices::dev.cur()
tmp_pdf_a <- tempfile(fileext = ".pdf")
grDevices::pdf(tmp_pdf_a, width = 15.6, height = 4.3, useDingbats = FALSE, family = "Helvetica")
g_ht_a <- grid::grid.grabExpr(
  ComplexHeatmap::draw(
    ht_a,
    heatmap_legend_side = "bottom",
    annotation_legend_side = "right",
    merge_legend = TRUE,
    background = "transparent"
  )
)
grDevices::dev.off()
unlink(tmp_pdf_a)
if (old_dev_a > 1 && old_dev_a %in% grDevices::dev.list()) grDevices::dev.set(old_dev_a)
pA <- style_sci_panel(
  ggplot() + annotation_custom(g_ht_a) + theme_void(),
  "A",
  sprintf("Matched Multi-Modal Discovery Cohort Landscape (TCGA-STAD, N = %d, %d Sites)", nrow(m_df), length(unique(m_df$TSS))),
  wrap_blackbox = TRUE
)

# Panel B (2-Row Spanning Bento Hero on Bottom-Left): 10-Gene Candidate Optical Readability Funnel
scr <- spec_json$selection$screen
w_map <- unlist(spec_json$signed_weights)
scr$weight <- ifelse(scr$gene %in% names(w_map), as.numeric(w_map[scr$gene]), 0)
scr$status <- ifelse(
  scr$selected & scr$weight > 0, "Locked Positive Weight",
  ifelse(scr$selected & scr$weight < 0, "Locked Negative-Weight Contrast", "Excluded at Optical / Partial Screen")
)
scr$status <- factor(scr$status, levels = c("Locked Positive Weight", "Locked Negative-Weight Contrast", "Excluded at Optical / Partial Screen"))
scr$lbl <- ifelse(
  scr$selected,
  sprintf("%s (w = %+.3f)", scr$gene, scr$weight),
  scr$gene
)
opt_cut <- as.numeric(spec_json$selection$n_single_genes_above_optical_cutoff)
rho_gate <- as.numeric(cfg_json$optical_screen_rho)

pB_raw <- ggplot(scr, aes(x = partial_r_train, y = optical_rho_train_oof, colour = status)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = rho_gate, ymax = Inf, fill = "#F0FDF4", alpha = 0.65) +
  geom_hline(yintercept = rho_gate, linetype = "dashed", colour = "#0F766E", linewidth = 0.52) +
  geom_vline(xintercept = 0, linetype = "dotted", colour = "#64748B", linewidth = 0.45) +
  geom_point(aes(size = ifelse(selected, 3.8, 2.5)), alpha = 0.92) +
  scale_size_identity() +
  scale_colour_manual(
    values = c(
      "Locked Positive Weight" = "#B91C1C",
      "Locked Negative-Weight Contrast" = "#1D4ED8",
      "Excluded at Optical / Partial Screen" = "#64748B"
    ),
    name = NULL
  ) +
  ggrepel::geom_label_repel(
    aes(label = lbl),
    size = 2.75,
    fontface = ifelse(scr$selected, "bold.italic", "italic"),
    fill = scales::alpha("#FFFFFF", 0.92),
    label.size = 0.2,
    box.padding = 0.48,
    point.padding = 0.26,
    max.overlaps = Inf,
    seed = 42,
    show.legend = FALSE
  ) +
  annotate(
    "text",
    x = 0.188,
    y = rho_gate + 0.008,
    hjust = 1, vjust = 0,
    label = sprintf("Optical Gate: rho >= %.2f (%d Pass)", rho_gate, opt_cut),
    size = 2.75, fontface = "bold", colour = "#0F766E"
  ) +
  coord_cartesian(xlim = c(-0.26, 0.195), ylim = c(0.13, 0.47)) +
  labs(
    x = "Deconfounded Partial r with Nodal Metastasis",
    y = "Out-of-Fold H&E Optical Spearman rho"
  ) +
  theme_sci_pub(base_size = 9.5, legend_pos = "none") +
  theme_legend_inside("bottomleft", ncol = 1, text_size = 7.9, bg_alpha = 0.90)

pB <- style_sci_panel(
  pB_raw, "B", "10-Candidate Deconfounded Optical Funnel",
  subtitle_text = "Smooth-Muscle & Purity Adjusted Partial r vs Out-of-Fold Slide Readability"
)

# Panel C (Stacked Upper-Right Satellite): Faceted Solid Specificity Columns (FIG v2.2 Zero-Dumbbell)
c3_sub <- c3_df[
  c3_df$predictor == "mol_score" &
    c3_df$negative_control == "housekeeping_panel" &
    c3_df$stratum %in% c("all_pT1_T4", "source_pT1_T2", "anatomy_pT1_T2"),
  , drop = FALSE
]
r_tss_all <- c3_sub[c3_sub$grouping == "TSS" & c3_sub$stratum == "all_pT1_T4", , drop = FALSE]
r_pat_all <- c3_sub[c3_sub$grouping == "patient" & c3_sub$stratum == "all_pT1_T4", , drop = FALSE]
r_tss_src <- c3_sub[c3_sub$grouping == "TSS" & c3_sub$stratum == "source_pT1_T2", , drop = FALSE]
r_pat_src <- c3_sub[c3_sub$grouping == "patient" & c3_sub$stratum == "source_pT1_T2", , drop = FALSE]
r_tss_t12 <- c3_sub[c3_sub$grouping == "TSS" & c3_sub$stratum == "anatomy_pT1_T2", , drop = FALSE]
r_pat_t12 <- c3_sub[c3_sub$grouping == "patient" & c3_sub$stratum == "anatomy_pT1_T2", , drop = FALSE]
or_ajcc <- or_df[or_df$grouping == "TSS" & or_df$baseline == "specimen_ajcc8" & or_df$stratum == "all_pT1_T4" & or_df$model == "clinical_RNA", , drop = FALSE]

mk_facet_rows <- function(r_tss, r_pat, facet_lbl, n_sites) {
  data.frame(
    stratum_facet = facet_lbl,
    module_lbl = c(
      "4-Gene\n(Site CV)",
      "4-Gene\n(Pat. CV)",
      "Housekeeping\nControl"
    ),
    abs_r = c(
      abs(r_tss$target_partial_r[1]),
      abs(r_pat$target_partial_r[1]),
      abs(r_tss$control_partial_r[1])
    ),
    bar_note = c(
      sprintf("r=%+.3f\n(P=%s)", r_tss$target_partial_r[1], fmt_p(r_tss$p_diff_cluster[1])),
      sprintf("r=%+.3f\n(P=%s)", r_pat$target_partial_r[1], fmt_p(r_pat$p_diff_cluster[1])),
      sprintf("r=%+.3f\n(Ctrl)", r_tss$control_partial_r[1])
    ),
    stringsAsFactors = FALSE
  )
}

spec_col_df <- rbind(
  mk_facet_rows(r_tss_all, r_pat_all, sprintf("All T1-T4\n(22 Sites, n=%d)", r_tss_all$N[1]), 22),
  mk_facet_rows(r_tss_src, r_pat_src, sprintf("Reported T1-T2\n(14 Sites, n=%d)", r_tss_src$N[1]), 14),
  mk_facet_rows(r_tss_t12, r_pat_t12, sprintf("Anatomy T1-T2\n(12 Sites, n=%d)", r_tss_t12$N[1]), 12)
)
spec_col_df$stratum_facet <- factor(spec_col_df$stratum_facet, levels = unique(spec_col_df$stratum_facet))
spec_col_df$module_lbl <- factor(spec_col_df$module_lbl, levels = c("4-Gene\n(Site CV)", "4-Gene\n(Pat. CV)", "Housekeeping\nControl"))

sub_c_txt <- sprintf(
  "All-stage 22-site Δ|r| = %+.3f (P = %s; T1-T2 r = %+.3f); AJCC8 OR = %.2f (P = %s)",
  r_tss_all$delta_absolute_r[1], fmt_p(r_tss_all$p_diff_cluster[1]),
  r_tss_t12$target_partial_r[1],
  or_ajcc$adjusted_OR[1], fmt_p(or_ajcc$OR_p[1])
)

pC_base <- plot_specificity_columns(
  df = spec_col_df,
  module_col = "module_lbl",
  effect_col = "abs_r",
  note_col = "bar_note",
  facet_col = "stratum_facet",
  target_level = "4-Gene\n(Site CV)",
  xlab = NULL,
  ylab = "Adjusted Partial Correlation |r|"
) +
  scale_fill_manual(
    values = c(
      "4-Gene\n(Site CV)" = "#B91C1C",
      "4-Gene\n(Pat. CV)" = "#EA580C",
      "Housekeeping\nControl" = "#64748B"
    ),
    guide = "none"
  ) +
  theme(
    strip.background = element_rect(fill = "#F1F5F9", colour = "#CBD5E1", linewidth = 0.4),
    strip.text = element_text(face = "bold", size = 7.8, colour = "#0F172A"),
    axis.text.x = element_text(face = "bold", size = 7.3, lineheight = 0.92),
    panel.spacing = unit(0.6, "lines")
  )

pC <- style_sci_panel(
  pC_base, "C", "Orthogonal Specificity Against Housekeeping Control",
  subtitle_text = sub_c_txt
)

# Panel D (Stacked Lower-Right Satellite): Out-of-Fold Optical StRoMA Score Raincloud
opt_pat_t12 <- opt_df[opt_df$grouping == "patient" & opt_df$baseline == "specimen_ajcc8" & opt_df$stratum == "anatomy_pT1_T2", , drop = FALSE]
opt_tss_all <- opt_df[opt_df$grouping == "TSS" & opt_df$baseline == "specimen_ajcc8" & opt_df$stratum == "all_pT1_T4", , drop = FALSE]

rc_df <- m_df
rc_df$Stratum <- factor(
  paste0(rc_df$T_group, " | ", rc_df$N_group),
  levels = c("T1-T2 | pN0", "T1-T2 | pN+", "T3-T4 | pN0", "T3-T4 | pN+")
)
note_d <- sprintf(
  "RNA-to-WSI Spearman rho: T1-T2 = %.3f (P = %s) | 22-site = %.3f (P = %s)",
  opt_pat_t12$RNA_StRoMA_spearman_rho[1], fmt_p(opt_pat_t12$rho_cluster_p[1]),
  opt_tss_all$RNA_StRoMA_spearman_rho[1], fmt_p(opt_tss_all$rho_cluster_p[1])
)

pD_base <- plot_raincloud_box(
  df = rc_df,
  x_col = "Stratum",
  y_col = "stroma_score",
  xlab = "Anatomic Depth and Nodal Metastasis Stratum",
  ylab = "Out-of-Fold StRoMA Score (SD)",
  palette = "lancet"
)
pD <- style_sci_panel(
  pD_base, "D", "Cross-Fitted H&E Optical Distillation Score",
  subtitle_text = note_d
)

# 2D Bento Composition: Panoramic ComplexHeatmap Hero A over 2-Row Spanning Funnel B | Stacked (C / D)
bento_lower <- assemble_sci_bento(
  list(pB, patchwork::wrap_elements(full = .sci_sanitize_plot_for_winansi(pC)), pD),
  preset = "hero_left_3",
  figure_margin = margin(0, 0, 0, 0),
  balance_left_axes = FALSE
)
fig1 <- (pA / bento_lower) +
  plot_layout(heights = c(0.92, 1.54)) +
  plot_annotation(theme = theme(plot.margin = margin(10, 12, 10, 12)))

save_pub_figure(fig1, "Figure/Figure 1", width_in = 16.4, height_in = 13.0)
message("Rendered Figure 1 (FIG v2.2 Bento + Specificity Columns) successfully.")
