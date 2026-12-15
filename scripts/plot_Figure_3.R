#!/usr/bin/env Rscript
# ==============================================================================
# plot_Figure_3.R (FIG v2.2 — Same-Architecture ABMIL Privileged RNA Ablation
# & pT-Stratified Depth-Confounding Audit; Zero Banned Sticks, Native Helvetica)
# Dynamically reads exact Path 1 tables from Code/path1_ablation_data/
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
})

source("/Users/liukr/.gemini/config/skills/fig/scripts/sci_pub_plot_primitives.R")

args <- commandArgs(trailingOnly = TRUE)
proj_dir <- if (length(args) >= 1) args[1] else "/Volumes/LKR/BioWorkstation/projects/胃肠预测/胃癌早期预测/胃癌早期预测_CSBJ_Submission"
p1_dir   <- file.path(proj_dir, "Code", "path1_ablation_data")

oof_df  <- read.delim(file.path(p1_dir, "ablation_oof.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
summ_df <- read.delim(file.path(p1_dir, "ablation_summary.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
pair_df <- read.delim(file.path(p1_dir, "ablation_paired_deltas.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
pt_df   <- read.delim(file.path(p1_dir, "pt_stratified_diagnostic.tsv"), stringsAsFactors = FALSE, check.names = FALSE)

compute_auc_vec <- function(y, p) {
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(p)[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# ==============================================================================
# Panel A: Same-Architecture ABMIL 11-Arm Benchmark (All 3 Seeds + Mean Bars + RNA Ceilings)
# ==============================================================================
arm_order <- c(
  "A_HE_only",
  "D1_distill_4gene", "D2_distill_txwide",
  "B1_aux_4gene_L025", "C1_shuf_4gene_L025",
  "B1_aux_4gene_L050", "C1_shuf_4gene_L050",
  "B2_aux_txwide_L025", "C2_shuf_txwide_L025",
  "B2_aux_txwide_L050", "C2_shuf_txwide_L050"
)
arm_labels <- c(
  "A_HE_only"           = "Direct pN\n(Arm A)",
  "D1_distill_4gene"    = "Distill 4G\n(D1)",
  "D2_distill_txwide"   = "Distill Tx\n(D2)",
  "B1_aux_4gene_L025"   = "4G Aux\n0.25 (B1)",
  "C1_shuf_4gene_L025"  = "4G Shuf\n0.25 (C1)",
  "B1_aux_4gene_L050"   = "4G Aux\n0.50 (B1)",
  "C1_shuf_4gene_L050"  = "4G Shuf\n0.50 (C1)",
  "B2_aux_txwide_L025"  = "Tx Aux\n0.25 (B2)",
  "C2_shuf_txwide_L025" = "Tx Shuf\n0.25 (C2)",
  "B2_aux_txwide_L050"  = "Tx Aux\n0.50 (B2)",
  "C2_shuf_txwide_L050" = "Tx Shuf\n0.50 (C2)"
)
arm_family <- c(
  "A_HE_only"           = "Direct H&E pN (A)",
  "D1_distill_4gene"    = "Pure RNA Distillation (D1/D2)",
  "D2_distill_txwide"   = "Pure RNA Distillation (D1/D2)",
  "B1_aux_4gene_L025"   = "Privileged Real RNA Aux (B1/B2)",
  "C1_shuf_4gene_L025"  = "Shuffled Negative Control (C1/C2)",
  "B1_aux_4gene_L050"   = "Privileged Real RNA Aux (B1/B2)",
  "C1_shuf_4gene_L050"  = "Shuffled Negative Control (C1/C2)",
  "B2_aux_txwide_L025"  = "Privileged Real RNA Aux (B1/B2)",
  "C2_shuf_txwide_L025" = "Shuffled Negative Control (C1/C2)",
  "B2_aux_txwide_L050"  = "Privileged Real RNA Aux (B1/B2)",
  "C2_shuf_txwide_L050" = "Shuffled Negative Control (C1/C2)"
)

seed_pts <- do.call(rbind, lapply(c("TSS", "patient"), function(grp) {
  do.call(rbind, lapply(arm_order, function(arm_nm) {
    sub <- oof_df[oof_df$grouping == grp & oof_df$arm == arm_nm, , drop = FALSE]
    do.call(rbind, lapply(sort(unique(sub$seed)), function(sd) {
      q <- sub[sub$seed == sd, , drop = FALSE]
      data.frame(
        grouping = grp,
        arm = arm_nm,
        seed = sd,
        auc = compute_auc_vec(q$pN_plus, q$standalone_prob),
        stringsAsFactors = FALSE
      )
    }))
  }))
}))

seed_max <- aggregate(auc ~ grouping + arm, data = seed_pts, FUN = max)
names(seed_max)[3] <- "seed_auc_max"

bar_a <- summ_df[summ_df$stratum == "all_pT1_T4" & summ_df$arm %in% arm_order, , drop = FALSE]
bar_a <- merge(bar_a, seed_max, by = c("grouping", "arm"), all.x = TRUE)
bar_a$lbl_y <- pmax(bar_a$auc_he_cal_mean3 + bar_a$auc_he_cal_sd3, bar_a$seed_auc_max) + 0.011

bar_a$grp_lbl <- ifelse(bar_a$grouping == "TSS", "22-Site Holdout (N = 322)", "Patient Holdout (N = 322)")
seed_pts$grp_lbl <- ifelse(seed_pts$grouping == "TSS", "22-Site Holdout (N = 322)", "Patient Holdout (N = 322)")

bar_a$grp_lbl <- factor(bar_a$grp_lbl, levels = c("22-Site Holdout (N = 322)", "Patient Holdout (N = 322)"))
seed_pts$grp_lbl <- factor(seed_pts$grp_lbl, levels = c("22-Site Holdout (N = 322)", "Patient Holdout (N = 322)"))

bar_a$arm_lbl <- factor(arm_labels[bar_a$arm], levels = unname(arm_labels[arm_order]))
seed_pts$arm_lbl <- factor(arm_labels[seed_pts$arm], levels = unname(arm_labels[arm_order]))
bar_a$family <- factor(
  arm_family[bar_a$arm],
  levels = c(
    "Direct H&E pN (A)",
    "Pure RNA Distillation (D1/D2)",
    "Privileged Real RNA Aux (B1/B2)",
    "Shuffled Negative Control (C1/C2)"
  )
)

ref_lines <- do.call(rbind, lapply(c("TSS", "patient"), function(grp) {
  r4  <- summ_df[summ_df$grouping == grp & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "REF_RNA_4gene_only", "auc_he_cal_main"][1]
  rtx <- summ_df[summ_df$grouping == grp & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "REF_RNA_txwide_only", "auc_he_cal_main"][1]
  ra  <- summ_df[summ_df$grouping == grp & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "A_HE_only", "auc_he_cal_mean3"][1]
  gl  <- ifelse(grp == "TSS", "22-Site Holdout (N = 322)", "Patient Holdout (N = 322)")
  data.frame(
    grp_lbl = factor(rep(gl, 3), levels = c("22-Site Holdout (N = 322)", "Patient Holdout (N = 322)")),
    yint = c(ra, r4, rtx),
    ref_type = c("Arm A mean", "4-Gene RNA OOF", "Tx-Wide RNA OOF"),
    lbl = c(
      sprintf("Arm A %.3f", ra),
      sprintf("4G RNA %.3f", r4),
      sprintf("Tx RNA %.3f", rtx)
    ),
    y_txt = c(ra + 0.008, r4 + 0.005, rtx - 0.006),
    col_hex = c("#1D4ED8", "#B45309", "#6D28D9"),
    stringsAsFactors = FALSE
  )
}))

fam_cols <- c(
  "Direct H&E pN (A)"                 = "#1D4ED8",
  "Pure RNA Distillation (D1/D2)"     = "#64748B",
  "Privileged Real RNA Aux (B1/B2)"   = "#0F766E",
  "Shuffled Negative Control (C1/C2)" = "#CBD5E1"
)

tss_r4 <- summ_df[summ_df$grouping == "TSS" & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "REF_RNA_4gene_only", "auc_he_cal_main"][1]
tss_rtx <- summ_df[summ_df$grouping == "TSS" & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "REF_RNA_txwide_only", "auc_he_cal_main"][1]
tss_a <- summ_df[summ_df$grouping == "TSS" & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "A_HE_only", "auc_he_cal_mean3"][1]

bar_a$x_num <- as.numeric(bar_a$arm_lbl)
seed_pts$x_num <- as.numeric(seed_pts$arm_lbl)
# Avoid label colliding with 4G RNA dashed line on Patient D1
bar_a$lbl_y <- ifelse(
  bar_a$grouping == "patient" & bar_a$arm == "D1_distill_4gene",
  bar_a$lbl_y + 0.011,
  bar_a$lbl_y
)

pA_base <- ggplot(bar_a, aes(x = x_num, y = auc_he_cal_mean3, fill = family)) +
  geom_rect(
    aes(xmin = x_num - 0.33, xmax = x_num + 0.33, ymin = 0.45, ymax = auc_he_cal_mean3),
    colour = "#0F172A", linewidth = 0.35, alpha = 0.86
  ) +
  geom_errorbar(
    aes(ymin = auc_he_cal_mean3 - auc_he_cal_sd3, ymax = auc_he_cal_mean3 + auc_he_cal_sd3),
    width = 0.20, linewidth = 0.42, colour = "#0F172A"
  ) +
  geom_point(
    data = seed_pts,
    aes(x = x_num, y = auc),
    inherit.aes = FALSE,
    position = position_jitter(width = 0.13, height = 0, seed = 42),
    size = 1.60, shape = 21, fill = "#FFFFFF", colour = "#0F172A", stroke = 0.52
  ) +
  geom_text(
    aes(y = lbl_y, label = sprintf("%.3f", auc_he_cal_mean3)),
    size = 2.25, fontface = "bold", colour = "#0F172A", vjust = 0
  ) +
  geom_hline(
    data = ref_lines,
    aes(yintercept = yint, colour = col_hex),
    linetype = rep(c("dotted", "dashed", "dotdash"), 2),
    linewidth = 0.50, show.legend = FALSE
  ) +
  geom_label(
    data = ref_lines[ref_lines$ref_type != "Arm A mean", ],
    aes(x = 11.55, y = y_txt, label = lbl, colour = col_hex),
    inherit.aes = FALSE, size = 2.10, fontface = "bold", hjust = 0,
    fill = "#FFFFFF", label.size = 0, label.padding = unit(0.8, "pt"), show.legend = FALSE
  ) +
  scale_x_continuous(
    breaks = seq_along(arm_order),
    labels = unname(arm_labels[arm_order]),
    expand = expansion(add = c(0.50, 1.85))
  ) +
  scale_fill_manual(values = fam_cols, name = NULL) +
  scale_colour_identity() +
  facet_wrap(~grp_lbl, ncol = 1) +
  coord_cartesian(ylim = c(0.45, 0.728), clip = "on") +
  scale_y_continuous(breaks = seq(0.45, 0.70, by = 0.05), expand = expansion(mult = c(0.0, 0.03))) +
  labs(x = NULL, y = "Standalone H&E Out-of-Fold AUC") +
  theme_sci_pub(base_size = 8.4) +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 7.2, face = "bold"),
    legend.key.size = unit(3.1, "mm"),
    legend.margin = margin(2, 0, 0, 0),
    strip.background = element_rect(fill = "#F1F5F9", colour = "#CBD5E1", linewidth = 0.4),
    strip.text = element_text(face = "bold", size = 8.1, colour = "#0F172A"),
    axis.text.x = element_text(size = 7.0, face = "bold", lineheight = 0.92),
    panel.spacing = unit(0.65, "lines"),
    plot.margin = margin(4, 6, 4, 4)
  )

sub_a <- sprintf(
  "Fixed AttentionMIL (3 seeds, dots); 22-site bulk RNA ceilings (4G %.3f, Tx %.3f) stay below direct H&E (%.3f)",
  tss_r4, tss_rtx, tss_a
)
pA <- style_sci_panel(
  pA_base, "A", "Same-Architecture ABMIL 11-Arm Benchmark (H&E-Only Inference)",
  subtitle_text = sub_a
)

# ==============================================================================
# Panel B: Per-Fold Paired Delta-AUC Matrix (22-Site TSS, 5 Outer Folds + 3-Seed Ens.)
# ==============================================================================
key_c <- c(
  "A_HE_only - D1_distill_4gene",
  "A_HE_only - D2_distill_txwide",
  "B2_aux_txwide_L025 - A_HE_only",
  "C2_shuf_txwide_L025 - A_HE_only",
  "B2_aux_txwide_L025 - C2_shuf_txwide_L025",
  "B1_aux_4gene_L050 - C1_shuf_4gene_L050",
  "B1_aux_4gene_L025 - C1_shuf_4gene_L025"
)
c_lbls <- c(
  "A_HE_only - D1_distill_4gene"            = "Direct A - Distill 4G (D1)",
  "A_HE_only - D2_distill_txwide"           = "Direct A - Distill Tx (D2)",
  "B2_aux_txwide_L025 - A_HE_only"          = "Tx Aux 0.25 (B2) - Direct A",
  "C2_shuf_txwide_L025 - A_HE_only"         = "Tx Shuf 0.25 (C2) - Direct A",
  "B2_aux_txwide_L025 - C2_shuf_txwide_L025"= "Net Tx Gain (B2 - C2, 0.25)",
  "B1_aux_4gene_L050 - C1_shuf_4gene_L050"  = "Net 4G Gain (B1 - C1, 0.50)",
  "B1_aux_4gene_L025 - C1_shuf_4gene_L025"  = "Net 4G Gain (B1 - C1, 0.25)"
)

p_tss <- pair_df[pair_df$grouping == "TSS" & pair_df$stratum == "all_pT1_T4" & pair_df$eval_mode == "standalone_HE_cal" & pair_df$contrast %in% key_c, , drop = FALSE]
mat_b_rows <- do.call(rbind, lapply(key_c, function(cn) {
  r <- p_tss[p_tss$contrast == cn, , drop = FALSE][1, ]
  fvals <- as.numeric(strsplit(r$fold_deltas_3ens, ",")[[1]])
  ens_v <- r$delta_3seed_ens
  ov_p  <- r$overlap_p_3ens
  pf    <- r$pos_folds_3ens
  ens_txt <- if (!is.na(ov_p) && ov_p < 0.05) {
    sprintf("%+.3f*\n(%d/5; P=%.3f)", ens_v, pf, ov_p)
  } else {
    sprintf("%+.3f\n(%d/5; P=%.2f)", ens_v, pf, ov_p)
  }
  data.frame(
    contrast = rep(cn, 6),
    row_lbl = rep(unname(c_lbls[cn]), 6),
    col_lbl = c("Fold 1\n(n=104)", "Fold 2\n(n=72)", "Fold 3\n(n=52)", "Fold 4\n(n=51)", "Fold 5\n(n=43)", "3-Seed Ens.\n(Overlap P)"),
    val = c(fvals, ens_v),
    txt = c(sprintf("%+.3f", fvals), ens_txt),
    is_ens = c(rep(FALSE, 5), TRUE),
    stringsAsFactors = FALSE
  )
}))
mat_b_rows$row_lbl <- factor(mat_b_rows$row_lbl, levels = rev(unname(c_lbls[key_c])))
mat_b_rows$col_lbl <- factor(
  mat_b_rows$col_lbl,
  levels = c("Fold 1\n(n=104)", "Fold 2\n(n=72)", "Fold 3\n(n=52)", "Fold 4\n(n=51)", "Fold 5\n(n=43)", "3-Seed Ens.\n(Overlap P)")
)
mat_b_rows$val_cap <- pmax(pmin(mat_b_rows$val, 0.22), -0.22)
mat_b_rows$txt_col <- ifelse(abs(mat_b_rows$val_cap) > 0.13, "#FFFFFF", "#0F172A")

r_ad1 <- p_tss[p_tss$contrast == "A_HE_only - D1_distill_4gene", , drop = FALSE][1, ]
r_b2c2 <- p_tss[p_tss$contrast == "B2_aux_txwide_L025 - C2_shuf_txwide_L025", , drop = FALSE][1, ]
sub_b <- sprintf(
  "Direct A vs D1: %+.3f (%d/5 folds, overlap P = %.3f*); Net B2-C2: %+.3f (P = %.2f)",
  r_ad1$delta_3seed_ens, r_ad1$pos_folds_3ens, r_ad1$overlap_p_3ens,
  r_b2c2$delta_3seed_ens, r_b2c2$overlap_p_3ens
)

pB_base <- ggplot(mat_b_rows, aes(x = col_lbl, y = row_lbl, fill = val_cap)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.85) +
  geom_tile(data = mat_b_rows[mat_b_rows$is_ens, ], colour = "#0F172A", linewidth = 0.78, fill = NA) +
  geom_text(aes(label = txt, colour = txt_col, fontface = ifelse(is_ens, "bold", "plain")), size = 2.38, lineheight = 0.90) +
  scale_fill_gradient2(
    low = "#2166AC", mid = "#F8FAFC", high = "#B2182B",
    midpoint = 0, limits = c(-0.22, 0.22),
    name = "Paired Delta AUC"
  ) +
  scale_colour_identity() +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme_sci_pub(base_size = 8.4) +
  theme(
    legend.position = "bottom",
    legend.key.width = unit(22, "mm"),
    legend.key.height = unit(2.8, "mm"),
    legend.title = element_text(size = 7.4, face = "bold"),
    legend.text = element_text(size = 6.9),
    axis.text.x = element_text(size = 7.1, face = "bold", lineheight = 0.92),
    axis.text.y = element_text(size = 7.4, face = "bold"),
    panel.grid = element_blank(),
    axis.line = element_blank(),
    axis.ticks = element_blank()
  )

pB <- style_sci_panel(
  pB_base, "B", "Per-Fold Paired Delta-AUC Matrix (22-Site TSS)",
  subtitle_text = sub_b
)

# ==============================================================================
# Panel C: Auxiliary Visual RNA Fidelity (rho) vs Net Standalone H&E Delta-AUC
# ==============================================================================
sc_rows <- do.call(rbind, lapply(c("TSS", "patient"), function(grp) {
  a_mean <- summ_df[summ_df$grouping == grp & summ_df$stratum == "all_pT1_T4" & summ_df$arm == "A_HE_only", "auc_he_cal_mean3"][1]
  sub <- summ_df[summ_df$grouping == grp & summ_df$stratum == "all_pT1_T4" & summ_df$arm %in% setdiff(arm_order, "A_HE_only"), , drop = FALSE]
  data.frame(
    grouping = ifelse(grp == "TSS", "22-Site TSS", "Patient CV"),
    arm = sub$arm,
    short_lbl = unname(c(
      "D1_distill_4gene"    = "D1 (4G)",
      "D2_distill_txwide"   = "D2 (Tx)",
      "B1_aux_4gene_L025"   = "B1 0.25",
      "B1_aux_4gene_L050"   = "B1 0.50",
      "C1_shuf_4gene_L025"  = "C1 0.25",
      "C1_shuf_4gene_L050"  = "C1 0.50",
      "B2_aux_txwide_L025"  = "B2 0.25",
      "B2_aux_txwide_L050"  = "B2 0.50",
      "C2_shuf_txwide_L025" = "C2 0.25",
      "C2_shuf_txwide_L050" = "C2 0.50"
    )[sub$arm]),
    family = unname(arm_family[sub$arm]),
    rho = sub$aux_rna_rho_mean3,
    delta_vs_a = sub$auc_he_cal_mean3 - a_mean,
    stringsAsFactors = FALSE
  )
}))
sc_rows$family <- factor(
  sc_rows$family,
  levels = c(
    "Pure RNA Distillation (D1/D2)",
    "Privileged Real RNA Aux (B1/B2)",
    "Shuffled Negative Control (C1/C2)"
  )
)
sc_rows$grouping <- factor(sc_rows$grouping, levels = c("22-Site TSS", "Patient CV"))

real_aux_sc <- sc_rows[sc_rows$family == "Privileged Real RNA Aux (B1/B2)", ]
sub_c <- sprintf(
  "Real RNA heads learn visual correlates (rho %.2f to %.2f) yet stay near zero alongside shuffled controls",
  min(real_aux_sc$rho), max(real_aux_sc$rho)
)

pC_base <- ggplot(sc_rows, aes(x = rho, y = delta_vs_a, fill = family, shape = grouping)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -0.025, ymax = 0.025, fill = "#F1F5F9", alpha = 0.85) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.45) +
  geom_vline(xintercept = 0, linetype = "dotted", colour = "#64748B", linewidth = 0.45) +
  geom_point(size = 3.0, colour = "#0F172A", stroke = 0.55, alpha = 0.92) +
  ggrepel::geom_text_repel(
    aes(label = paste0(short_lbl, ifelse(grouping == "22-Site TSS", "", " (P)"))),
    size = 2.15, fontface = "bold", colour = "#1E293B",
    box.padding = 0.36, point.padding = 0.24, force = 3.8, force_pull = 0.4,
    min.segment.length = 0.12, segment.size = 0.28, segment.colour = "#64748B",
    max.overlaps = 40, seed = 202612
  ) +
  scale_fill_manual(
    values = c(
      "Pure RNA Distillation (D1/D2)"     = "#64748B",
      "Privileged Real RNA Aux (B1/B2)"   = "#0F766E",
      "Shuffled Negative Control (C1/C2)" = "#CBD5E1"
    ),
    name = NULL
  ) +
  scale_shape_manual(values = c("22-Site TSS" = 21, "Patient CV" = 24), name = NULL) +
  guides(
    fill = guide_legend(override.aes = list(shape = 21, size = 2.8), nrow = 1),
    shape = guide_legend(override.aes = list(fill = "#475569", size = 2.8), nrow = 1)
  ) +
  coord_cartesian(xlim = c(-0.10, 0.52), ylim = c(-0.14, 0.048)) +
  labs(
    x = "Held-Out Visual RNA Fidelity (Spearman rho: Aux/Distill vs True RNA)",
    y = "Standalone H&E Delta AUC vs Direct Arm A"
  ) +
  theme_sci_pub(base_size = 8.4) +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = unit(1.0, "mm"),
    legend.text = element_text(size = 7.0, face = "bold"),
    legend.margin = margin(0, 0, 0, 0)
  )

pC <- style_sci_panel(
  pC_base, "C", "Visual RNA Learning Does Not Yield Biological Gain",
  subtitle_text = sub_c
)

# ==============================================================================
# Panel D: pT-Stratified & Within-pT Concordance Depth-Confounding Audit (22-Site TSS)
# ==============================================================================
pt_keep <- c(
  "archived_FRMIL_standalone",
  "B2_aux_txwide_L025_3ens",
  "A_HE_only_3ens",
  "RNA_4gene_standalone",
  "RNA_txwide_standalone",
  "D1_distill_4gene_3ens",
  "clinical_biopsy_proxy",
  "clinical_specimen_ajcc8"
)
pt_short <- c(
  "archived_FRMIL_standalone" = "FR-MIL H&E",
  "B2_aux_txwide_L025_3ens"   = "ABMIL B2 (3-ens)",
  "A_HE_only_3ens"            = "ABMIL A (3-ens)",
  "RNA_4gene_standalone"      = "4-Gene RNA",
  "RNA_txwide_standalone"     = "Tx-Wide RNA",
  "D1_distill_4gene_3ens"     = "Distill D1 (3-ens)",
  "clinical_biopsy_proxy"     = "Clin. Grade",
  "clinical_specimen_ajcc8"   = "Clin. AJCC8 (+pT)"
)

pt_tss <- pt_df[pt_df$grouping == "TSS" & pt_df$model %in% pt_keep, , drop = FALSE]
pt_tss <- pt_tss[match(pt_keep, pt_tss$model), , drop = FALSE]

row_lbl_d <- sprintf("%s\n(rho pT = %+.3f)", unname(pt_short[pt_tss$model]), pt_tss$spearman_rho_with_pT)
col_specs_d <- list(
  c("AUC_all_322",         "All pT1-T4\n(N=322)"),
  c("AUC_within_pT",       "Within-pT\n(7,431 pairs)"),
  c("AUC_pT1_n13_4pos",    "pT1\n(9/4)"),
  c("AUC_pT2_n52_27pos",   "pT2\n(25/27)"),
  c("AUC_pT3_n164_118pos", "pT3\n(46/118)"),
  c("AUC_pT4_n93_76pos",   "pT4\n(17/76)")
)

mat_d <- do.call(rbind, lapply(seq_len(nrow(pt_tss)), function(i) {
  r <- pt_tss[i, ]
  do.call(rbind, lapply(col_specs_d, function(cs) {
    v <- as.numeric(r[[cs[1]]])
    is_wp <- (cs[1] == "AUC_within_pT")
    wp_p <- as.numeric(r$within_pT_p_vs_05)
    lbl <- if (is_wp && !is.na(wp_p) && wp_p < 0.05) sprintf("%.3f*", v) else sprintf("%.3f", v)
    data.frame(
      row_lbl = row_lbl_d[i],
      col_lbl = cs[2],
      val = v,
      txt = lbl,
      is_wp = is_wp,
      stringsAsFactors = FALSE
    )
  }))
}))
mat_d$row_lbl <- factor(mat_d$row_lbl, levels = rev(row_lbl_d))
mat_d$col_lbl <- factor(mat_d$col_lbl, levels = sapply(col_specs_d, `[`, 2))
mat_d$val_cap <- pmax(pmin(mat_d$val, 0.80), 0.35)
mat_d$txt_col <- ifelse(mat_d$val_cap >= 0.70 | mat_d$val_cap <= 0.40, "#FFFFFF", "#0F172A")

r_aj <- pt_tss[pt_tss$model == "clinical_specimen_ajcc8", ][1, ]
r_fr <- pt_tss[pt_tss$model == "archived_FRMIL_standalone", ][1, ]
r_ab <- pt_tss[pt_tss$model == "A_HE_only_3ens", ][1, ]
sub_d <- sprintf(
  "AJCC8 drops within pT (%.3f, rho=%+.3f); H&E retains within-pT AUC (FR-MIL %.3f*, ABMIL %.3f*)",
  r_aj$AUC_within_pT, r_aj$spearman_rho_with_pT, r_fr$AUC_within_pT, r_ab$AUC_within_pT
)

pD_base <- ggplot(mat_d, aes(x = col_lbl, y = row_lbl, fill = val_cap)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.85) +
  geom_tile(data = mat_d[mat_d$is_wp, ], colour = "#0F172A", linewidth = 0.80, fill = NA) +
  geom_text(aes(label = txt, colour = txt_col, fontface = ifelse(is_wp, "bold", "plain")), size = 2.45) +
  scale_fill_gradient2(
    low = "#2166AC", mid = "#F8FAFC", high = "#B2182B",
    midpoint = 0.50, limits = c(0.35, 0.80),
    name = "ROC AUC / Within-pT Concordance"
  ) +
  scale_colour_identity() +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme_sci_pub(base_size = 8.4) +
  theme(
    legend.position = "bottom",
    legend.key.width = unit(24, "mm"),
    legend.key.height = unit(2.8, "mm"),
    legend.title = element_text(size = 7.4, face = "bold"),
    legend.text = element_text(size = 6.9),
    axis.text.x = element_text(size = 7.2, face = "bold", lineheight = 0.92),
    axis.text.y = element_text(size = 7.1, face = "bold", lineheight = 0.90),
    panel.grid = element_blank(),
    axis.line = element_blank(),
    axis.ticks = element_blank()
  )

pD <- style_sci_panel(
  pD_base, "D", "pT-Stratified & Within-pT Depth Audit (22-Site TSS)",
  subtitle_text = sub_d
)

top_row <- (patchwork::wrap_elements(full = .sci_sanitize_plot_for_winansi(pA)) |
            patchwork::wrap_elements(full = .sci_sanitize_plot_for_winansi(pC))) +
  plot_layout(widths = c(0.60, 0.40))

bot_row <- (patchwork::wrap_elements(full = .sci_sanitize_plot_for_winansi(pB)) |
            patchwork::wrap_elements(full = .sci_sanitize_plot_for_winansi(pD))) +
  plot_layout(widths = c(0.50, 0.50))

fig3 <- (top_row / bot_row) +
  plot_layout(heights = c(1.10, 0.90)) +
  plot_annotation(theme = theme(plot.margin = margin(8, 10, 8, 10)))

save_sci_figure(
  plot_obj = fig3,
  tiff_path = file.path(proj_dir, "Figure", "All_Figures_TIFF", "Figure 3_raw600.tiff"),
  width_in = 16.4,
  height_in = 13.2,
  png_path = file.path(proj_dir, "Figure", "PNG_Previews", "Figure 3.png"),
  pdf_path = file.path(proj_dir, "Figure", "PDF_Vector", "Figure 3.pdf"),
  tiff_dpi = 600,
  png_dpi = 300,
  pdf_backend = "native_helvetica"
)
message("Rendered polished CSBJ Figure 3 successfully.")
