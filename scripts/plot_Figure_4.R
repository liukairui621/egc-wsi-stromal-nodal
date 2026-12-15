#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_4.R (FIG v3.3 — 2D Spanning Bento `bento_5_hero_tl` & Inside Legends)
# Primary Gastric Tumor 10x Visium Interface Colocalization, Donor-Paired scRNA-seq,
# and Bulk Total-Proteome Boundary
# Dynamically reads exact values from results/ and plot_data/ (zero hardcoded stats)
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
  library(ggdist)
  library(ggrastr)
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

fmt_p <- function(p) {
  ifelse(is.na(p), "NA", ifelse(p < 0.001, sprintf("%.2e", p), sprintf("%.4f", p)))
}

spots_df <- read.delim("plot_data/gate3_visium_interface_spots.tsv", stringsAsFactors = FALSE, check.names = FALSE)
vis_don  <- read.delim("plot_data/gate3_visium_donor_summary.tsv", stringsAsFactors = FALSE, check.names = FALSE)
vis_test <- read.delim("results/gate3_visium_donor_tests.tsv", stringsAsFactors = FALSE, check.names = FALSE)
vas_don  <- read.delim("plot_data/r1_a2_visium_donors.tsv", stringsAsFactors = FALSE, check.names = FALSE)
vas_test <- read.delim("results/r1_a2_visium_vascular_tests.tsv", stringsAsFactors = FALSE, check.names = FALSE)
spat_den <- read.delim("metadata/mca/spatial_denominator_readback.tsv", stringsAsFactors = FALSE, check.names = FALSE)
sc_cont  <- read.delim("results/gate3_scrna_paired_contrasts.tsv", stringsAsFactors = FALSE, check.names = FALSE)
cptac_pt <- read.delim("plot_data/gate3_cptac_protein_patients.tsv", stringsAsFactors = FALSE, check.names = FALSE)
cptac_df <- read.delim("results/gate3_cptac_protein_pN.tsv", stringsAsFactors = FALSE, check.names = FALSE)

prim_row <- spat_den[spat_den$population == "Primary tumor", , drop = FALSE]
n_prim_donors <- as.integer(prim_row$donors[1])
n_prim_tissue <- as.integer(prim_row$tissue_spots[1])
n_prim_interf <- as.integer(prim_row$interface_spots[1])

# Panel A (2-Subrow Top-Left Bento Hero): Primary Tumor 55 μm Visium Spatial Zones (GC1 over GC2)
vis_rep <- spots_df[spots_df$lesion == "primary" & spots_df$donor_id %in% c("GC1", "GC2"), , drop = FALSE]
rep_list <- lapply(c("GC1", "GC2"), function(did) {
  d <- vis_rep[vis_rep$donor_id == did, , drop = FALSE]
  d$x_au <- (d$px_x - min(d$px_x)) / 1000.0
  d$y_au <- (max(d$px_y) - d$px_y) / 1000.0
  d$slice_lbl <- sprintf("%s (%s, Primary Tumor)\n%s Interface Spots", did, d$sample_id[1], format(sum(as.logical(d$interface_spot)), big.mark = ","))
  d
})
vis_sub <- do.call(rbind, rep_list)
vis_sub$band_clean <- gsub("_", " ", vis_sub$band)
vis_sub$band_clean <- factor(vis_sub$band_clean, levels = unique(vis_sub$band_clean))

pA_raw <- ggplot(vis_sub, aes(x = x_au, y = y_au, colour = band_clean)) +
  ggrastr::geom_point_rast(size = 0.85, alpha = 0.90, raster.dpi = 300) +
  scale_colour_manual(values = get_sci_palette("teal_coral", length(levels(vis_sub$band_clean))), name = "Spatial Zone") +
  coord_equal() +
  facet_wrap(~slice_lbl, ncol = 1) +
  labs(x = "Tissue X Coordinate (55 μm Spot Grid, a.u.)", y = "Tissue Y Coordinate (a.u.)") +
  theme_sci_pub(base_size = 9.0, legend_pos = "bottom") +
  theme(strip.text = element_text(size = 8.0, face = "bold")) +
  guides(colour = guide_legend(nrow = 2, override.aes = list(size = 2.8)))

pA <- style_sci_panel(
  pA_raw, "A",
  "Primary Tumor 55 μm Visium Interface Zones",
  subtitle_text = sprintf("%d Primary Donors (%s Interface / %s Tissue Spots)",
                          n_prim_donors, format(n_prim_interf, big.mark = ","), format(n_prim_tissue, big.mark = ","))
)

# Panel B (Stacked Top-Right Upper): GC1 Interface Co-Expression Map
gc1_if <- vis_sub[vis_sub$donor_id == "GC1", , drop = FALSE]
b_long <- rbind(
  data.frame(
    x_au = gc1_if$x_au, y_au = gc1_if$y_au,
    is_if = as.logical(gc1_if$interface_spot),
    val = as.numeric(scale(gc1_if$Frontier_Crosslink_RNA)),
    readout = "Locked 4-Gene Stromal\nRemodeling Score",
    stringsAsFactors = FALSE
  ),
  data.frame(
    x_au = gc1_if$x_au, y_au = gc1_if$y_au,
    is_if = as.logical(gc1_if$interface_spot),
    val = as.numeric(scale(gc1_if$lymphatic_4_marker_rank_mean)),
    readout = "4-Gene Lymphangiogenic Score\n(LYVE1 / PROX1 / VEGFC / FLT4)",
    stringsAsFactors = FALSE
  )
)
b_long$val_cap <- pmax(pmin(b_long$val, 2.2), -2.2)
b_long$readout <- factor(b_long$readout, levels = unique(b_long$readout))

pB_raw <- ggplot(b_long, aes(x = x_au, y = y_au)) +
  ggrastr::geom_point_rast(data = b_long[!b_long$is_if, , drop = FALSE], aes(x = x_au, y = y_au), colour = "#E2E8F0", size = 0.58, raster.dpi = 300) +
  ggrastr::geom_point_rast(data = b_long[b_long$is_if, , drop = FALSE], aes(x = x_au, y = y_au, colour = val_cap), size = 0.82, raster.dpi = 300) +
  scale_colour_gradient2(low = "#1D4ED8", mid = "#F8FAFC", high = "#B91C1C", midpoint = 0, limits = c(-2.2, 2.2), name = "Interface Z") +
  coord_equal() +
  facet_wrap(~readout, nrow = 1) +
  labs(x = "GC1 Primary Slice X (55 μm Grid, a.u.)", y = "GC1 Slice Y (a.u.)") +
  theme_sci_pub(base_size = 8.8, legend_pos = "right") +
  theme(strip.text = element_text(size = 8.1, face = "bold"))

pB <- style_sci_panel(
  pB_raw, "B",
  "Spatial Interface Stromal & Lymphatic Co-Expression",
  subtitle_text = "Representative Primary Tumor Donor GC1 (GSM7990473)"
)

# Panel C (Stacked Top-Right Lower): 9 Independent Primary Donors Partial-Rank Distributions (+ Pan-Vascular Control)
keep_c <- c(
  "axis_vs_PROX1",
  "axis_vs_FLT4",
  "axis_vs_lymphatic4",
  "axis_vs_vascular3",
  "FAP_vs_COL11A1",
  "axis_vs_VEGFC",
  "axis_vs_StiffCalc",
  "axis_vs_LYVE1"
)
lbl_c_map <- c(
  "axis_vs_PROX1"      = "Score vs PROX1",
  "axis_vs_FLT4"       = "Score vs FLT4",
  "axis_vs_lymphatic4" = "Score vs Lymphatic-4",
  "axis_vs_vascular3"  = "Score vs Vascular-3",
  "FAP_vs_COL11A1"     = "FAP-COL11A1 Coupling",
  "axis_vs_VEGFC"      = "Score vs VEGFC",
  "axis_vs_StiffCalc"  = "Score vs StiffCalc Ref.",
  "axis_vs_LYVE1"      = "Score vs LYVE1"
)
vd_orig <- vis_don[vis_don$lesion == "primary" & vis_don$contrast %in% keep_c, c("donor_id", "contrast", "effect"), drop = FALSE]
vd_vas  <- vas_don[vas_don$lesion == "primary" & vas_don$contrast == "axis_vs_vascular3", c("donor_id", "contrast", "effect"), drop = FALSE]
vd_sub  <- rbind(vd_orig, vd_vas)
vd_sub$eff_num <- as.numeric(vd_sub$effect)
vd_sub$dir_grp <- ifelse(vd_sub$eff_num > 0, "Positive Donor (> 0)", "Zero / Negative (<= 0)")
vd_sub$label_clean <- factor(lbl_c_map[vd_sub$contrast], levels = rev(unname(lbl_c_map[keep_c])))

vt_orig <- vis_test[vis_test$contrast %in% keep_c, c("contrast", "positive", "N_independent", "p_value", "p_holm"), drop = FALSE]
vt_vas_row <- vas_test[vas_test$contrast == "axis_vs_vascular3", , drop = FALSE]
vt_diff_row <- vas_test[vas_test$contrast == "lymphatic4_minus_vascular3", , drop = FALSE]
vt_vas <- data.frame(
  contrast = "axis_vs_vascular3",
  positive = vt_vas_row$positive[1],
  N_independent = vt_vas_row$N_independent[1],
  p_value = vt_vas_row$p_value[1],
  p_holm = NA_real_,
  stringsAsFactors = FALSE
)
vt_all <- rbind(vt_orig, vt_vas)
vt_sub <- vt_all[match(keep_c, vt_all$contrast), , drop = FALSE]
vt_sub$label_clean <- factor(lbl_c_map[vt_sub$contrast], levels = levels(vd_sub$label_clean))
vt_sub$stat_badge <- ifelse(
  is.na(vt_sub$p_holm),
  sprintf("%d/%d+  P=%s (Δ vs Lym P=%s)", as.integer(vt_sub$positive), as.integer(vt_sub$N_independent), fmt_p(vt_sub$p_value), fmt_p(vt_diff_row$p_value[1])),
  sprintf("%d/%d+  P=%s (Holm %s)", as.integer(vt_sub$positive), as.integer(vt_sub$N_independent), fmt_p(vt_sub$p_value), fmt_p(vt_sub$p_holm))
)
xmax_c <- max(vd_sub$eff_num, na.rm = TRUE)
xmin_c <- min(vd_sub$eff_num, na.rm = TRUE)

pC_raw <- ggplot(vd_sub, aes(x = eff_num, y = label_clean)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.5) +
  geom_boxplot(
    width = 0.38, outlier.shape = NA, fill = "#F8FAFC", colour = "#0F172A",
    linewidth = 0.48
  ) +
  geom_jitter(
    aes(colour = dir_grp), height = 0.12, width = 0, size = 2.25, alpha = 0.92
  ) +
  geom_text(
    data = vt_sub,
    aes(x = xmax_c + 0.020, y = label_clean, label = stat_badge),
    inherit.aes = FALSE, hjust = 0, vjust = 0.5, size = 2.28, fontface = "bold", colour = "#1E293B"
  ) +
  scale_colour_manual(
    values = c("Positive Donor (> 0)" = "#B91C1C", "Zero / Negative (<= 0)" = "#64748B"),
    name = NULL
  ) +
  coord_cartesian(xlim = c(xmin_c - 0.015, xmax_c + 0.195), clip = "on") +
  labs(
    x = sprintf("Within-Donor Interface Partial-Rank Correlation (%d Primary Donors)", n_prim_donors),
    y = NULL
  ) +
  theme_sci_pub(base_size = 8.8, legend_pos = "none") +
  theme_legend_inside("topleft", ncol = 1, text_size = 7.2, bg_alpha = 0.88) +
  theme(axis.text.y = element_text(face = "bold", size = 8.0))

pC <- style_sci_panel(
  pC_raw, "C",
  "Primary Donor Spatial Partial-Rank & Vascular Control",
  subtitle_text = "GSE251950 (Lymphatic-4 plus PECAM1/CD34/VWF Vascular-3 Control)"
)

# Panel D (Bottom-Left Wide 1.28): Donor-Paired Single-Cell Compartment Enrichment Dot-Heatmap
sc_sub <- sc_cont[
  sc_cont$minimum_cells == 10 &
    sc_cont$comparison_set == "all_available_pairwise" &
    sc_cont$estimand %in% c("Frontier_Crosslink_RNA", "COL11A1", "FAP", "PDPN", "LOXL2") &
    sc_cont$contrast %in% c("CAF_minus_Tumor_source_epithelium", "CAF_minus_SMC_marker_proxy", "CAF_minus_SMC"),
  , drop = FALSE
]
sc_sub$col_lbl <- ifelse(
  sc_sub$source == "GSE183904" & sc_sub$contrast == "CAF_minus_Tumor_source_epithelium",
  sprintf("GSE183904 CAF vs Epi (N=%d)", sc_sub$N_independent),
  ifelse(
    sc_sub$source == "GSE183904",
    sprintf("GSE183904 CAF vs SMC (N=%d)", sc_sub$N_independent),
    ifelse(
      sc_sub$source == "GSE206785" & sc_sub$contrast == "CAF_minus_Tumor_source_epithelium",
      sprintf("GSE206785 CAF vs Epi (N=%d)", sc_sub$N_independent),
      sprintf("GSE206785 CAF vs SMC (N=%d)", sc_sub$N_independent)
    )
  )
)
est_map <- c(
  "Frontier_Crosslink_RNA" = "4-Gene Stromal Score",
  "FAP" = "FAP",
  "PDPN" = "PDPN",
  "LOXL2" = "LOXL2",
  "COL11A1" = "COL11A1"
)
sc_sub$row_lbl <- factor(est_map[sc_sub$estimand], levels = rev(unname(est_map)))
sc_sub$col_lbl <- factor(sc_sub$col_lbl, levels = unique(sc_sub$col_lbl))
sc_sub$is_nd <- is.na(sc_sub$p_holm)

pD <- plot_effect_dot_heatmap(
  df = sc_sub,
  row_col = "row_lbl",
  col_col = "col_lbl",
  effect_col = "effect",
  p_col = "p_holm",
  nd_col = "is_nd",
  effect_lim = 5.5,
  effect_name = "Median ΔExpr",
  subtitle = "Donor-Paired Pseudobulk Median Δlog1p(CPM) (>= 10 Cells/Comp.; Holm P)",
  tag = "D",
  title = "Donor-Paired Single-Cell Compartment Enrichment"
)

# Panel E (Bottom-Right 1.0): CPTAC-GC Bulk Total-Proteome Patient Distribution (N = 65: 11 pN0 vs 54 pN+)
cp_cc <- cptac_pt[tolower(as.character(cptac_pt$primary_model_complete_case)) == "true", , drop = FALSE]
cp_cc$pN_num <- as.numeric(cp_cc$pN_plus)
cp_cc$protein_Z <- as.numeric(cp_cc$protein_signed_weighted_Z)
n_pn0 <- sum(cp_cc$pN_num == 0, na.rm = TRUE)
n_pn1 <- sum(cp_cc$pN_num == 1, na.rm = TRUE)
cp_cc$Nodal_Group <- factor(
  ifelse(cp_cc$pN_num == 1, sprintf("pN+ (n = %d)", n_pn1), sprintf("pN0 (n = %d)", n_pn0)),
  levels = c(sprintf("pN0 (n = %d)", n_pn0), sprintf("pN+ (n = %d)", n_pn1))
)

cp_pt_row <- cptac_df[cptac_df$stratum == "all_definite_pT" & cptac_df$model == "pT" & cptac_df$exposure == "protein_signed_weighted_Z", , drop = FALSE]
cp_sm_row <- cptac_df[cptac_df$stratum == "all_definite_pT" & cptac_df$model == "pT_plus_SMC" & cptac_df$exposure == "protein_signed_weighted_Z", , drop = FALSE]
note_e <- sprintf(
  "pT-adj OR = %.2f (95%% CI %.2f-%.2f, P = %s)\n+SMC OR = %.2f (P = %s)",
  as.numeric(cp_pt_row$OR_per_protein_SD[1]),
  as.numeric(cp_pt_row$ci_low[1]),
  as.numeric(cp_pt_row$ci_high[1]),
  fmt_p(cp_pt_row$p_value[1]),
  as.numeric(cp_sm_row$OR_per_protein_SD[1]),
  fmt_p(cp_sm_row$p_value[1])
)

pE_raw <- ggplot(cp_cc, aes(x = Nodal_Group, y = protein_Z, colour = Nodal_Group, fill = Nodal_Group)) +
  geom_hline(yintercept = 0, linetype = "dotted", colour = "#64748B", linewidth = 0.45) +
  geom_boxplot(width = 0.38, outlier.shape = NA, alpha = 0.22, colour = "#0F172A", linewidth = 0.52) +
  geom_jitter(width = 0.11, height = 0, size = 2.25, alpha = 0.88) +
  scale_colour_manual(values = get_sci_palette("teal_coral", 2), guide = "none") +
  scale_fill_manual(values = get_sci_palette("teal_coral", 2), guide = "none") +
  annotate(
    "text", x = 1.5, y = max(cp_cc$protein_Z, na.rm = TRUE) + 0.22,
    hjust = 0.5, vjust = 1, label = note_e, size = 2.65, fontface = "italic", colour = "#1E293B"
  ) +
  coord_cartesian(ylim = c(min(cp_cc$protein_Z, na.rm = TRUE) - 0.08, max(cp_cc$protein_Z, na.rm = TRUE) + 0.30)) +
  labs(
    x = sprintf("Pathologic Nodal Status (CPTAC-GC, N = %d)", nrow(cp_cc)),
    y = "Signed Weighted 4-Protein Z-Sum"
  ) +
  theme_sci_pub(base_size = 9.0, legend_pos = "none")

pE <- style_sci_panel(pE_raw, "E", "Bulk Total-Proteome Boundary", subtitle_text = "PDC000614 Homogenate TMT Proteome")

# Official v3.3 2D Cross-Row Spanning Bento: Hero A spanning 2 sub-rows | (B / C) over (Wide D | E)
top_bento3 <- (pA | (pB / pC)) + plot_layout(widths = c(0.84, 1.34))
bot_bento3 <- assemble_sci_bento(list(pD, pE), preset = "pair_asymmetric", figure_margin = margin(0, 0, 0, 0))
fig3 <- (top_bento3 / bot_bento3) +
  plot_layout(heights = c(1.80, 1.04)) +
  plot_annotation(theme = theme(plot.margin = margin(10, 12, 10, 12)))

save_pub_figure(fig3, "Figure/Figure_4", width_in = 17.2, height_in = 13.8)
message("Rendered Figure/Figure_4.png and Figure/Figure_4.pdf (v3.3 bento_5_hero_tl) successfully.")
