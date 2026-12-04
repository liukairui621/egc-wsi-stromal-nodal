#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_5.R (FIG v3.3 — 2D Spanning `hero_left_3` Bento & Inside Legends)
# Exact Binomial Event-Count & Archive-Size Targets for Archived eCuraC-2 ESD Validation
# Dynamically reads exact values from plot_data/gate5_inhouse_esd_power_grid.tsv
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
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

esd <- read.delim("plot_data/gate5_inhouse_esd_power_grid.tsv", stringsAsFactors = FALSE, check.names = FALSE)

esd$prev_pct <- sprintf("%.0f%%", 100 * esd$assumed_pN_positive_prevalence)
esd$prev_pct <- factor(esd$prev_pct, levels = c("8%", "10%", "12%", "15%", "20%"))
esd$sens_pair <- sprintf("S1 = %.2f vs S0 = %.2f", esd$true_sensitivity_S1, esd$lower_sensitivity_limit_S0)
sens_order <- c(
  "S1 = 0.95 vs S0 = 0.80",
  "S1 = 0.92 vs S0 = 0.80",
  "S1 = 0.90 vs S0 = 0.80",
  "S1 = 0.95 vs S0 = 0.85",
  "S1 = 0.92 vs S0 = 0.85",
  "S1 = 0.90 vs S0 = 0.85"
)
esd$sens_pair <- factor(esd$sens_pair, levels = rev(sens_order))
esd$power_lbl <- factor(
  sprintf("Target Statistical Power = %.0f%% (One-Sided Alpha = %.2f)", 100 * esd$desired_power, esd$one_sided_alpha),
  levels = unique(sprintf("Target Statistical Power = %.0f%% (One-Sided Alpha = %.2f)", 100 * esd$desired_power, esd$one_sided_alpha))
)

# Panel A (Left 2-Row Spanning Bento Hero): 60-Scenario Sample-Size Grid Stacked by 80% / 90% Power
esd$txt_col <- ifelse(esd$archival_total_joint_count_assurance > 1400, "white", "#0F172A")

pA_raw <- ggplot(esd, aes(x = prev_pct, y = sens_pair, fill = log10(archival_total_joint_count_assurance))) +
  geom_tile(colour = "white", linewidth = 0.75) +
  geom_text(
    aes(label = format(archival_total_joint_count_assurance, big.mark = ","), colour = txt_col),
    size = 3.2, fontface = "bold", show.legend = FALSE
  ) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c("#ECFEFF", "#67E8F9", "#0284C7", "#1E3A8A", "#7F1D1D"),
    breaks = log10(c(200, 400, 800, 1600, 3200)),
    labels = c("200", "400", "800", "1,600", "3,200"),
    name = "Required Archived Salvage Cases (N)"
  ) +
  facet_wrap(~power_lbl, ncol = 1) +
  labs(
    x = "Assumed Occult Nodal Metastasis (pN+) Prevalence in Archived eCuraC-2 ESD Cohort",
    y = "Sensitivity Hypothesis (Target S1 vs Lower Bound S0)"
  ) +
  theme_sci_pub(base_size = 9.4, legend_pos = "bottom") +
  guides(fill = guide_colorbar(barwidth = unit(52, "mm"), barheight = unit(3.8, "mm"), title.position = "top", title.hjust = 0.5)) +
  theme(panel.grid.major.y = element_blank(), strip.text = element_text(size = 9.0, face = "bold"))

pA <- style_sci_panel(
  pA_raw, "A",
  "60-Scenario Exact Binomial Sample-Size Grid",
  subtitle_text = sprintf("Archived eCuraC-2 Salvage Gastrectomies (%.0f%% Slide Evaluability; Joint Count Assurance)", 100 * esd$evaluable_proportion[1])
)

# Panel B (Stacked Right Upper): Prevalence-Stratified Archive-Size Curves (Inside Legend!)
esd_80 <- esd[abs(esd$desired_power - 0.80) < 1e-6, , drop = FALSE]
esd_80$sens_top <- factor(as.character(esd_80$sens_pair), levels = sens_order)

r_exp10 <- esd_80[abs(esd_80$assumed_pN_positive_prevalence - 0.10) < 1e-6 & abs(esd_80$true_sensitivity_S1 - 0.95) < 1e-6 & abs(esd_80$lower_sensitivity_limit_S0 - 0.80) < 1e-6, , drop = FALSE]
r_exp15 <- esd_80[abs(esd_80$assumed_pN_positive_prevalence - 0.15) < 1e-6 & abs(esd_80$true_sensitivity_S1 - 0.95) < 1e-6 & abs(esd_80$lower_sensitivity_limit_S0 - 0.80) < 1e-6, , drop = FALSE]
r_cnf10 <- esd_80[abs(esd_80$assumed_pN_positive_prevalence - 0.10) < 1e-6 & abs(esd_80$true_sensitivity_S1 - 0.92) < 1e-6 & abs(esd_80$lower_sensitivity_limit_S0 - 0.80) < 1e-6, , drop = FALSE]
r_cnf15 <- esd_80[abs(esd_80$assumed_pN_positive_prevalence - 0.15) < 1e-6 & abs(esd_80$true_sensitivity_S1 - 0.92) < 1e-6 & abs(esd_80$lower_sensitivity_limit_S0 - 0.80) < 1e-6, , drop = FALSE]

sub_b <- sprintf(
  "10%%-15%% pN+ targets: 0.95 vs 0.80 = %d pN+ (%d-%d cases) | 0.92 vs 0.80 = %d pN+ (%d-%d cases)",
  r_exp15$pN_positive_min[1], r_exp15$archival_total_joint_count_assurance[1], r_exp10$archival_total_joint_count_assurance[1],
  r_cnf15$pN_positive_min[1], r_cnf15$archival_total_joint_count_assurance[1], r_cnf10$archival_total_joint_count_assurance[1]
)

pB_raw <- ggplot(esd_80, aes(x = 100 * assumed_pN_positive_prevalence, y = archival_total_joint_count_assurance, colour = sens_top)) +
  annotate("rect", xmin = 10, xmax = 15, ymin = 160, ymax = 6200, fill = "#FEF3C7", alpha = 0.45) +
  geom_line(linewidth = 0.90) +
  geom_point(size = 2.45) +
  scale_colour_manual(values = get_sci_palette("lancet", 6), name = NULL) +
  scale_y_log10(breaks = c(200, 300, 500, 800, 1200, 2000, 3200, 5000)) +
  scale_x_continuous(breaks = c(8, 10, 12, 15, 20), labels = function(x) paste0(x, "%")) +
  coord_cartesian(ylim = c(170, 5800)) +
  labs(
    x = "Occult Nodal Metastasis (pN+) Prevalence (%)",
    y = "Required Archived Salvage Cases (Log Scale)"
  ) +
  theme_sci_pub(base_size = 9.0, legend_pos = "none") +
  theme_legend_inside("topright", ncol = 1, text_size = 7.5, bg_alpha = 0.90)

pB <- style_sci_panel(pB_raw, "B", "Prevalence-Stratified Archive-Size Curves (80% Power)", subtitle_text = sub_b)

# Panel C (Stacked Right Lower): Stacked Exact Binomial Event-Budget Composition (Inside Legend!)
ev_df <- unique(esd[, c("sens_pair", "desired_power", "pN_positive_min", "min_true_positives_to_pass", "attained_exact_power")])
ev_df$max_fn_margin <- ev_df$pN_positive_min - ev_df$min_true_positives_to_pass
ev_df$design_lbl <- sprintf(
  "%s (%.0f%%; Pwr=%.3f)",
  ev_df$sens_pair,
  100 * ev_df$desired_power,
  ev_df$attained_exact_power
)
ev_df <- ev_df[order(ev_df$pN_positive_min, decreasing = FALSE), , drop = FALSE]
ev_df$design_lbl <- factor(ev_df$design_lbl, levels = ev_df$design_lbl)
ev_df$ratio_lbl <- sprintf("%d/%d TP", ev_df$min_true_positives_to_pass, ev_df$pN_positive_min)

ev_long <- rbind(
  data.frame(
    design_lbl = ev_df$design_lbl,
    comp = "Minimum Passing True Positives",
    cnt = ev_df$min_true_positives_to_pass,
    stringsAsFactors = FALSE
  ),
  data.frame(
    design_lbl = ev_df$design_lbl,
    comp = "Allowable False-Negative Margin",
    cnt = ev_df$max_fn_margin,
    stringsAsFactors = FALSE
  )
)
ev_long$comp <- factor(ev_long$comp, levels = c("Allowable False-Negative Margin", "Minimum Passing True Positives"))

sub_c <- sprintf(
  "Specificity precision floor: pN0 = %d-%d evaluable slides (95%% CI half-width <= %.2f-%.2f)",
  min(esd$pN0_min_for_specificity), max(esd$pN0_min_for_specificity),
  min(esd$specificity_CI_halfwidth_target), max(esd$specificity_CI_halfwidth_target)
)
xmax_c5 <- max(ev_df$pN_positive_min)

pC_raw <- ggplot(ev_long, aes(x = cnt, y = design_lbl, fill = comp)) +
  geom_col(width = 0.66, colour = "#FFFFFF", linewidth = 0.35) +
  geom_text(
    data = ev_df,
    aes(x = pN_positive_min + 3.0, y = design_lbl, label = ratio_lbl),
    inherit.aes = FALSE, hjust = 0, vjust = 0.5, size = 2.6, fontface = "bold", colour = "#0F172A"
  ) +
  scale_fill_manual(
    values = c(
      "Minimum Passing True Positives" = "#0F766E",
      "Allowable False-Negative Margin" = "#F59E0B"
    ),
    breaks = c("Minimum Passing True Positives", "Allowable False-Negative Margin"),
    name = NULL
  ) +
  coord_cartesian(xlim = c(0, xmax_c5 + 78)) +
  labs(
    x = "Minimum Evaluable Surgical pN+ Events (Stacked Passing TP + Max FN Margin)",
    y = NULL
  ) +
  theme_sci_pub(base_size = 8.8, legend_pos = "none") +
  theme_legend_inside("bottomright", ncol = 1, text_size = 7.7, bg_alpha = 0.92) +
  theme(axis.text.y = element_text(face = "bold", size = 8.0), panel.grid.major.y = element_blank())

pC <- style_sci_panel(
  pC_raw, "C",
  "Exact Binomial Event Composition & Passing Thresholds",
  subtitle_text = sub_c
)

# Official v3.3 2D Cross-Row Spanning Bento Preset: Left 2-Row Hero A | Stacked (B / C)
fig5 <- assemble_sci_bento(
  list(pA, pB, pC),
  preset = "hero_left_3"
)

save_pub_figure(fig5, "Figure/Figure_5", width_in = 16.8, height_in = 12.2)
message("Rendered Figure/Figure_5.png and Figure/Figure_5.pdf (v3.3 hero_left_3) successfully.")
