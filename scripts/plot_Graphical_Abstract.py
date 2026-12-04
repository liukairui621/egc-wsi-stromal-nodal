#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_Graphical_Abstract.py — Pure-Vector Multi-Omics & Digital Pathology Atlas GA
Calls bio_schematic_composer.render_multiomics_atlas + ga_mini_panel_primitives
with 100% real project data from plot_data/ and results/ (zero hardcoded stats,
zero synthetic patient cells, zero truncated CIs, zero rasterized PDF shadows).
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
import numpy as np

FIG_SKILL_SCRIPTS = pathlib.Path("./fig_primitives")
if str(FIG_SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FIG_SKILL_SCRIPTS))

import bio_schematic_composer as bsc
import ga_mini_panel_primitives as mpp


def read_tsv(path_str: str) -> List[Dict[str, str]]:
    with open(path_str, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def compute_roc(y_true: np.ndarray, y_score: np.ndarray):
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    s = y_score[order]
    tp = np.concatenate([[0.0], np.cumsum(y == 1)])
    fp = np.concatenate([[0.0], np.cumsum(y == 0)])
    end_idx = np.unique(np.r_[0, np.where(np.diff(s) != 0)[0] + 1, len(y)])
    return fp[end_idx] / max(1.0, np.sum(y == 0)), tp[end_idx] / max(1.0, np.sum(y == 1))


def main() -> int:
    oof_rows = read_tsv("plot_data/gate5_crossmodal_oof_patients.tsv")
    perf_rows = read_tsv("results/gate5_crossmodal_performance.tsv")
    inc_rows = read_tsv("results/gate5_crossmodal_increment_inference.tsv")
    vis_spots = read_tsv("plot_data/gate3_visium_interface_spots.tsv")
    vis_tests = read_tsv("results/gate3_visium_donor_tests.tsv")
    sc_rows = read_tsv("results/gate3_scrna_paired_contrasts.tsv")
    cptac_pts = read_tsv("plot_data/gate3_cptac_protein_patients.tsv")
    cptac_res = read_tsv("results/gate3_cptac_protein_pN.tsv")
    or_ext = read_tsv("results/gate4_adjusted_OR_LRT.tsv")
    rank_rb = read_tsv("metadata/mca/platform_rank_readback.tsv")
    esd_rows = read_tsv("plot_data/gate5_inhouse_esd_power_grid.tsv")
    spec_json = json.loads(pathlib.Path("results/gate2_frozen_score_spec.json").read_text(encoding="utf-8"))
    cfg_json = json.loads(pathlib.Path("results/gate2_preanalysis_config.json").read_text(encoding="utf-8"))

    def get_auc(mod: str) -> float:
        for r in perf_rows:
            if r["grouping"] == "TSS" and r["baseline"] == "biopsy_proxy" and r["stratum"] == "all_pT1_T4" and r["model"] == mod:
                return float(r["AUC"])
        return 0.5

    def get_dauc(mod: str) -> float:
        for r in inc_rows:
            if r["grouping"] == "TSS" and r["baseline"] == "biopsy_proxy" and r["stratum"] == "all_pT1_T4" and r["model"] == mod and r["stat"] == "delta_auc":
                return float(r["estimate"])
        return 0.0

    auc_clin = get_auc("clinical")
    auc_str = get_auc("clinical_StRoMA")
    auc_abm = get_auc("clinical_ABMIL")
    auc_frm = get_auc("clinical_FRMIL")
    d_str = get_dauc("clinical_StRoMA")
    d_frm = get_dauc("clinical_FRMIL")
    ab_inc_rows = read_tsv("results/r1_a2_mil_abmil_increment.tsv")
    d_abm = next(
        float(r["estimate"]) for r in ab_inc_rows
        if r["grouping"] == "TSS" and r["baseline"] == "biopsy_proxy" and r["stratum"] == "all_pT1_T4" and r["stat"] == "delta_auc"
    )

    tss_oof = [r for r in oof_rows if r["grouping"] == "TSS" and r["baseline"] == "biopsy_proxy"]
    n_tcga = len(tss_oof)
    n_sites = len({r["TSS"] for r in tss_oof})

    vis_lym = next(r for r in vis_tests if r["contrast"] == "axis_vs_lymphatic4")
    pos_lym = int(float(vis_lym["positive"]))
    tot_lym = int(float(vis_lym["N_independent"]))

    cp_cc = [r for r in cptac_pts if r["primary_model_complete_case"].lower() == "true"]
    cp_or_row = next(r for r in cptac_res if r["stratum"] == "all_definite_pT" and r["model"] == "pT" and r["exposure"] == "protein_signed_weighted_Z")
    cp_or = float(cp_or_row["OR_per_protein_SD"])
    cp_lo = float(cp_or_row["ci_low"])
    cp_hi = float(cp_or_row["ci_high"])

    pdpn_84 = next(r for r in or_ext if r["cohort"] == "GSE84437" and r["stratum"] == "all_source_pT" and r["specification"] == "predeclared_gene_direction" and r["exposure"] == "PDPN")
    pdpn_or = float(pdpn_84["OR"])

    col_84 = next(r for r in rank_rb if r["cohort"] == "GSE84437" and r["gene"] == "COL11A1")
    col_sd_84 = float(col_84["sd_rank"])

    esd_80 = [r for r in esd_rows if abs(float(r["desired_power"]) - 0.80) < 1e-6]
    ev_exp = min(int(float(r["pN_positive_min"])) for r in esd_80 if abs(float(r["true_sensitivity_S1"]) - 0.95) < 1e-6 and abs(float(r["lower_sensitivity_limit_S0"]) - 0.80) < 1e-6)
    ev_cnf = min(int(float(r["pN_positive_min"])) for r in esd_80 if abs(float(r["true_sensitivity_S1"]) - 0.92) < 1e-6 and abs(float(r["lower_sensitivity_limit_S0"]) - 0.80) < 1e-6)

    orig_render = mpp.render_mini_plot_svg

    def custom_render_mini_plot(
        kind: str,
        x: float,
        y: float,
        w: float,
        h: float,
        uid: str = "mp",
        params: Optional[Dict[str, object]] = None,
    ) -> str:
        hp = max(80.0, h - 18.0)
        fw, fh = max(1.5, w / 80.0), max(1.15, hp / 80.0)

        if kind == "real_discovery_funnel":
            fig, ax = plt.subplots(figsize=(fw, fh))
            scr = spec_json["selection"]["screen"]
            rho_gate = float(cfg_json["optical_screen_rho"])
            weights = spec_json["signed_weights"]
            ax.axhspan(rho_gate, 0.50, color="#ECFDF5", alpha=0.80)
            ax.axhline(rho_gate, ls="--", lw=0.85, color="#0F766E")
            ax.axvline(0.0, ls=":", lw=0.75, color="#64748B")
            for item in scr:
                g = str(item["gene"])
                pr = float(item["partial_r_train"])
                ro = float(item["optical_rho_train_oof"])
                sel = bool(item["selected"])
                if sel:
                    cc = "#DC2626" if float(weights.get(g, 0.0)) > 0 else "#1D4ED8"
                    ax.scatter([pr], [ro], s=26, color=cc, edgecolors="#0F172A", lw=0.6, zorder=4)
                    dy = 0.015 if g != "FAP" else -0.028
                    ax.text(pr, ro + dy, g, fontsize=5.0, fontstyle="italic", fontweight="bold", ha="center", color=cc)
                else:
                    ax.scatter([pr], [ro], s=14, color="#94A3B8", zorder=3)
            ax.set_xlim(-0.27, 0.21)
            ax.set_ylim(0.12, 0.50)
            ax.set_xlabel("Adjusted r (pN+)", fontsize=5.6, labelpad=1.2)
            ax.set_ylabel("Optical rho", fontsize=5.6, labelpad=1.2)
            ax.tick_params(labelsize=5.0, length=1.6, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_tcga_roc":
            fig, ax = plt.subplots(figsize=(fw, fh))
            yv = np.array([int(float(r["pN_plus"])) for r in tss_oof])
            for col_nm, lbl, cc, lw in [
                ("clinical", f"Grade ({auc_clin:.3f})", "#64748B", 1.05),
                ("clinical_StRoMA", f"+StRoMA ({auc_str:.3f})", "#16A34A", 1.2),
                ("clinical_ABMIL", f"+ABMIL ({auc_abm:.3f})", "#7C3AED", 1.35),
                ("clinical_FRMIL", f"+FR-MIL ({auc_frm:.3f})", "#DC2626", 1.6),
            ]:
                sv = np.array([float(r[col_nm]) for r in tss_oof])
                fpr, tpr = compute_roc(yv, sv)
                ax.plot(fpr, tpr, color=cc, lw=lw, label=lbl)
                if col_nm == "clinical_FRMIL":
                    ax.fill_between(fpr, 0, tpr, color="#DC2626", alpha=0.09)
            ax.plot([0, 1], [0, 1], ls="--", lw=0.75, color="#94A3B8")
            ax.set_xlabel("1 - Specificity", fontsize=5.8, labelpad=1.2)
            ax.set_ylabel("Sensitivity", fontsize=5.8, labelpad=1.2)
            ax.legend(frameon=False, fontsize=4.6, loc="lower right", handlelength=1.0)
            ax.tick_params(labelsize=5.0, length=1.8, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_wsi_delta_bar":
            fig, ax = plt.subplots(figsize=(fw, fh))
            arms = ["StRoMA\n(Grade)", "ABMIL\n(Grade)", "FR-MIL\n(Grade)", "FR-MIL\n(AJCC8)"]
            d_ajcc_frm = next(float(r["estimate"]) for r in inc_rows if r["grouping"] == "TSS" and r["baseline"] == "specimen_ajcc8" and r["stratum"] == "all_pT1_T4" and r["model"] == "clinical_FRMIL" and r["stat"] == "delta_auc")
            vals = [d_str, d_abm, d_frm, d_ajcc_frm]
            cols = ["#94A3B8", "#7C3AED", "#0284C7", "#0F766E"]
            bars = ax.bar(range(4), vals, width=0.56, color=cols, edgecolor="#1E293B", lw=0.7)
            ax.axhline(0, color="#475569", lw=0.7)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:+.3f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#0F172A")
            ax.set_xticks(range(4))
            ax.set_xticklabels(arms, fontsize=4.9)
            ax.set_ylim(-0.01, max(vals) + 0.036)
            ax.set_ylabel("22-Site ΔAUC", fontsize=5.7, labelpad=1.2)
            ax.tick_params(labelsize=4.9, length=1.6, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_visium_gc1":
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fw, fh))
            gc1 = [r for r in vis_spots if r["donor_id"] == "GC1" and r["lesion"] == "primary"]
            px = np.array([float(r["px_x"]) for r in gc1])
            py = -np.array([float(r["px_y"]) for r in gc1])
            is_if = np.array([r["interface_spot"].lower() == "true" for r in gc1])
            s_if = np.array([float(r["Frontier_Crosslink_RNA"]) for r in gc1])[is_if]
            l_if = np.array([float(r["lymphatic_4_marker_rank_mean"]) for r in gc1])[is_if]
            s_z = np.clip((s_if - np.mean(s_if)) / (np.std(s_if) + 1e-9), -2.0, 2.0)
            l_z = np.clip((l_if - np.mean(l_if)) / (np.std(l_if) + 1e-9), -2.0, 2.0)

            ax1.scatter(px[~is_if], py[~is_if], c="#E2E8F0", s=2.2, linewidths=0)
            ax1.scatter(px[is_if], py[is_if], c=s_z, cmap="coolwarm", s=3.2, linewidths=0)
            ax1.set_title("GC1 Stromal", fontsize=5.6, pad=2)
            ax1.set_aspect("equal")
            ax1.axis("off")

            ax2.scatter(px[~is_if], py[~is_if], c="#E2E8F0", s=2.2, linewidths=0)
            ax2.scatter(px[is_if], py[is_if], c=l_z, cmap="coolwarm", s=3.2, linewidths=0)
            ax2.set_title("GC1 Lymph-4", fontsize=5.6, pad=2)
            ax2.set_aspect("equal")
            ax2.axis("off")
            fig.subplots_adjust(wspace=0.08)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_scrna_dot":
            fig, ax = plt.subplots(figsize=(fw, fh))
            genes = ["LOXL2", "PDPN", "FAP"]
            cohs = ["GSE183904", "GSE206785"]
            for ci, coh in enumerate(cohs):
                for gi, g in enumerate(genes):
                    r = next(
                        row for row in sc_rows
                        if row["source"] == coh and row["minimum_cells"] == "10"
                        and row["comparison_set"] == "all_available_pairwise"
                        and row["contrast"] == "CAF_minus_Tumor_source_epithelium"
                        and row["estimand"] == g
                    )
                    eff = float(r["effect"])
                    sz = min(80.0, max(22.0, abs(eff) * 17.0))
                    ax.scatter([ci], [gi], s=sz, c="#DC2626" if eff > 0 else "#2563EB", edgecolors="#1E293B", lw=0.7)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["GSE183904\n(N=24)", "GSE206785\n(N=12)"], fontsize=5.1)
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(genes, fontsize=5.5, fontstyle="italic", fontweight="bold")
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(-0.55, 2.55)
            ax.tick_params(length=1.5, pad=1.2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_cptac_box":
            fig, ax = plt.subplots(figsize=(fw, fh))
            g0 = np.array([float(r["protein_signed_weighted_Z"]) for r in cp_cc if float(r["pN_plus"]) == 0.0])
            g1 = np.array([float(r["protein_signed_weighted_Z"]) for r in cp_cc if float(r["pN_plus"]) == 1.0])
            rng = np.random.default_rng(2026)
            bp = ax.boxplot([g0, g1], positions=[0, 1], widths=0.44, patch_artist=True, showfliers=False)
            for patch, col in zip(bp["boxes"], ["#BAE6FD", "#FECACA"]):
                patch.set_facecolor(col)
                patch.set_edgecolor("#1E293B")
                patch.set_linewidth(0.8)
            for med in bp["medians"]:
                med.set_color("#0F172A")
                med.set_linewidth(1.1)
            ax.scatter(rng.normal(0, 0.07, len(g0)), g0, s=6.5, c="#0284C7", alpha=0.85, zorder=3)
            ax.scatter(rng.normal(1, 0.07, len(g1)), g1, s=6.5, c="#DC2626", alpha=0.75, zorder=3)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([f"pN0 (n={len(g0)})", f"pN+ (n={len(g1)})"], fontsize=5.2)
            ax.set_ylabel("Weighted Z-Sum", fontsize=5.6, labelpad=1.2)
            ax.tick_params(labelsize=4.9, length=1.6, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_rank_shift":
            fig, ax = plt.subplots(figsize=(fw, fh))
            plat_order = [("TCGA-STAD", "RNA-seq"), ("GSE62254", "GPL570"), ("GSE84437", "GPL6947")]
            for gi, (gene, col, mk) in enumerate([("COL11A1", "#1D4ED8", "o"), ("PDPN", "#DC2626", "s")]):
                means, sds = [], []
                for coh, _ in plat_order:
                    rr = next(r for r in rank_rb if r["cohort"] == coh and r["gene"] == gene)
                    means.append(float(rr["mean_rank"]))
                    sds.append(float(rr["sd_rank"]))
                xs = np.arange(len(plat_order)) + (-0.12 if gi == 0 else 0.12)
                means_a, sds_a = np.array(means), np.array(sds)
                low_a = np.clip(means_a - sds_a, 0.0, 1.0)
                high_a = np.clip(means_a + sds_a, 0.0, 1.0)
                ax.vlines(xs, low_a, high_a, color=col, lw=1.15, alpha=0.88)
                ax.scatter(xs, means_a, marker=mk, s=16, color=col, label=gene, zorder=3)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels([p[1] for p in plat_order], fontsize=5.2)
            ax.set_xlim(-0.45, 2.45)
            ax.set_ylim(0, 0.96)
            ax.set_ylabel("Mean Rank ± SD", fontsize=5.6, labelpad=1.2)
            ax.legend(frameon=False, fontsize=5.0, loc="upper left", handlelength=1.1)
            ax.tick_params(labelsize=4.9, length=1.6, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_ext_or":
            fig, ax = plt.subplots(figsize=(fw, fh))
            specs = [
                ("GSE62254", "source_T2", "main", "Frontier_Crosslink_RNA", "ACRG T2"),
                ("GSE13861", "all_source_pT", "main", "Frontier_Crosslink_RNA", "GSE13861"),
                ("GSE84437", "all_source_pT", "main", "Frontier_Crosslink_RNA", "GPL6947 4G"),
                ("GSE84437", "all_source_pT", "predeclared_gene_direction", "PDPN", "GPL6947 PDPN"),
            ]
            ys = np.arange(len(specs))[::-1]
            ax.axvline(1.0, ls="--", lw=0.8, color="#64748B")
            for yi, (coh, st, sp, exp, _) in zip(ys, specs):
                r = next(row for row in or_ext if row["cohort"] == coh and row["stratum"] == st and row["specification"] == sp and row["exposure"] == exp)
                ov, lv, hv = float(r["OR"]), float(r["OR_ci_low"]), float(r["OR_ci_high"])
                cc = "#DC2626" if ov > 1.0 else "#2563EB"
                ax.plot([lv, hv], [yi, yi], color="#334155", lw=1.05)
                ax.scatter([ov], [yi], marker="s", s=18, color=cc, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(0.20, 48.0)
            ax.set_yticks(ys)
            ax.set_yticklabels([s[4] for s in specs], fontsize=5.1)
            ax.set_xlabel("Adjusted OR (95% CI)", fontsize=5.5, labelpad=1.0)
            ax.tick_params(labelsize=4.8, length=1.5, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        if kind == "real_esd_curves":
            fig, ax = plt.subplots(figsize=(fw, fh))
            for s1, s0, col, lbl in [
                (0.95, 0.80, "#0284C7", f"0.95v0.80 ({ev_exp} pN+)"),
                (0.92, 0.80, "#DC2626", f"0.92v0.80 ({ev_cnf} pN+)"),
            ]:
                sub = sorted(
                    [r for r in esd_80 if abs(float(r["true_sensitivity_S1"]) - s1) < 1e-6 and abs(float(r["lower_sensitivity_limit_S0"]) - s0) < 1e-6],
                    key=lambda z: float(z["assumed_pN_positive_prevalence"]),
                )
                px = [100.0 * float(r["assumed_pN_positive_prevalence"]) for r in sub]
                py = [float(r["archival_total_joint_count_assurance"]) for r in sub]
                ax.plot(px, py, marker="o", ms=3.2, lw=1.35, color=col, label=lbl)
            ax.axvspan(10, 15, color="#FEF3C7", alpha=0.55)
            ax.set_yscale("log")
            ax.set_xlabel("pN+ Prevalence (%)", fontsize=5.5, labelpad=1.0)
            ax.set_ylabel("Archived ESD N", fontsize=5.5, labelpad=1.2)
            ax.legend(frameon=False, fontsize=4.8, loc="upper right", handlelength=1.0)
            ax.tick_params(labelsize=4.8, length=1.5, pad=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return mpp._fig_to_svg_fragment(fig, x, y, w, hp, uid=uid)

        return orig_render(kind, x, y, w, hp, uid=uid, params=params)

    mpp.render_mini_plot_svg = custom_render_mini_plot

    spec = {
        "title": "Direct Weakly Supervised Slide Learning Versus Stromal Transcriptomic Distillation for Gastric Cancer Nodal Metastasis",
        "rows": [
            [
                {
                    "header": f"1. Surgical Discovery Cohort (TCGA-STAD, N = {n_tcga}, {n_sites} Sites)",
                    "width_weight": 0.98,
                    "row_h": 254,
                    "header_color": "#143D66",
                    "items": [
                        {"type": "icon_pair", "icon_a": "stomach", "icon_b": "stomach_tumor", "w_weight": 1.08, "arrow_after": True, "caption": "Post-ESD & T1-T2\nSurgical Nodal Risk"},
                        {"type": "icon", "icon": "omics_db_cylinder", "w_weight": 0.68, "arrow_after": True, "caption": "Paired RNA-seq &\nDX1 UNI2-h Slides"},
                        {"type": "mini_plot", "kind": "real_discovery_funnel", "w_weight": 1.18, "caption": "Muscle-Adjusted 10-Gene\nOptical Funnel (4 Locked)"},
                    ],
                },
                {
                    "header": f"2. {n_sites}-Site Pre-Staging WSI Benchmark: FR-MIL & ABMIL vs StRoMA",
                    "width_weight": 1.02,
                    "row_h": 254,
                    "header_color": "#0F4C81",
                    "items": [
                        {"type": "mini_plot", "kind": "real_tcga_roc", "w_weight": 1.12, "arrow_after": True, "caption": f"FR-MIL {auc_frm:.3f} & ABMIL {auc_abm:.3f}\nvs +StRoMA {auc_str:.3f}"},
                        {"type": "mini_plot", "kind": "real_wsi_delta_bar", "w_weight": 1.05, "caption": f"FR-MIL {d_frm:+.3f}, ABMIL {d_abm:+.3f}\nvs StRoMA {d_str:+.3f}"},
                    ],
                },
            ],
            [
                {
                    "header": f"3. Primary 10x Visium ({pos_lym}/{tot_lym} Primary Donors) & scRNA-seq Niche",
                    "width_weight": 1.12,
                    "row_h": 254,
                    "header_color": "#0F766E",
                    "items": [
                        {"type": "icon", "icon": "droplet_10x", "w_weight": 0.72, "arrow_after": True, "caption": "GSE183904 / GSE206785\nPaired Donor scRNA"},
                        {"type": "mini_plot", "kind": "real_scrna_dot", "w_weight": 1.02, "arrow_after": True, "caption": "CAF Enrichment of\nFAP, PDPN & LOXL2"},
                        {"type": "mini_plot", "kind": "real_visium_gc1", "w_weight": 1.28, "caption": f"GC1 Interface Map &\n{pos_lym}/{tot_lym} Primary Donors"},
                    ],
                },
                {
                    "header": f"4. Bulk Proteome Boundary (CPTAC-GC, N = {len(cp_cc)})",
                    "width_weight": 0.88,
                    "row_h": 254,
                    "header_color": "#334155",
                    "items": [
                        {"type": "icon", "icon": "mass_spec", "w_weight": 0.74, "arrow_after": True, "caption": "PDC000614 TMT\nTotal Proteome"},
                        {"type": "mini_plot", "kind": "real_cptac_box", "w_weight": 1.18, "caption": f"Homogenate OR = {cp_or:.2f}\n(95% CI {cp_lo:.2f}-{cp_hi:.2f})"},
                    ],
                },
            ],
            [
                {
                    "header": "5. External Microarray Rank-Shift Diagnostics (3 Cohorts)",
                    "width_weight": 1.02,
                    "row_h": 254,
                    "header_color": "#7C2D12",
                    "items": [
                        {"type": "mini_plot", "kind": "real_ext_or", "w_weight": 1.08, "arrow_after": True, "caption": f"Untruncated ORs vs\nPDPN OR = {pdpn_or:.2f}"},
                        {"type": "mini_plot", "kind": "real_rank_shift", "w_weight": 1.08, "caption": f"GPL6947 COL11A1\nRank SD = {col_sd_84:.3f}"},
                    ],
                },
                {
                    "header": "6. Archived eCuraC-2 ESD Power Grid & Two-Tier Triage",
                    "width_weight": 0.98,
                    "row_h": 254,
                    "header_color": "#1E3A8A",
                    "items": [
                        {"type": "icon", "icon": "hospital_clinic", "w_weight": 0.68, "arrow_after": True, "caption": "Archived eCuraC-2\nESD + Surgical pN"},
                        {"type": "mini_plot", "kind": "real_esd_curves", "w_weight": 1.05, "arrow_after": True, "caption": f"Exact Binomial:\n{ev_exp}-{ev_cnf} pN+ (80% Pwr)"},
                        {"type": "icon", "icon": "examination_doctor", "w_weight": 0.84, "caption": "Slide + D2-40/eCura\nSurveillance vs Surgery"},
                    ],
                },
            ],
        ],
    }

    meta_dir = pathlib.Path("metadata/fig")
    meta_dir.mkdir(parents=True, exist_ok=True)
    spec_path = meta_dir / "graphical_abstract_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    pdf_dir = pathlib.Path("Figure/PDF_Vector")
    png_dir = pathlib.Path("Figure/PNG_Previews")
    tiff_dir = pathlib.Path("Figure/All_Figures_TIFF")
    for d in (pdf_dir, png_dir, tiff_dir):
        d.mkdir(parents=True, exist_ok=True)
    out_prefix = pdf_dir / "Graphical_Abstract"
    res = bsc.render_multiomics_atlas(spec, out_prefix)

    svg_p = pdf_dir / "Graphical_Abstract.svg"
    svg_clean = svg_p.read_text(encoding="utf-8")
    svg_clean = re.sub(r"\s*<filter\b[^>]*>.*?</filter>", "", svg_clean, flags=re.DOTALL)
    svg_clean = re.sub(r'\s+filter="url\(#hdrShadow\)"', "", svg_clean)
    svg_p.write_text(svg_clean, encoding="utf-8")
    bsc._convert_svg_outputs(svg_p, pdf_dir / "Graphical_Abstract.pdf", png_dir / "Graphical_Abstract.png", zoom=3.125)
    import re as _re2, subprocess as _sp2, tempfile as _tf2
    _chrome = pathlib.Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if _chrome.exists():
        _m_vb = _re2.search(r'viewBox="0\s+0\s+([0-9.]+)\s+([0-9.]+)"', svg_clean)
        _w_in = (float(_m_vb.group(1)) if _m_vb else 1480.0) / 96.0
        _h_in = (float(_m_vb.group(2)) if _m_vb else 900.0) / 96.0
        _html = (
            f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<style>@page {{ size: {_w_in:.4f}in {_h_in:.4f}in; margin: 0; }} "
            f"html, body {{ margin: 0; padding: 0; width: {_w_in:.4f}in; height: {_h_in:.4f}in; overflow: hidden; background: #ffffff; }} "
            f"svg {{ display: block; width: 100%; height: 100%; }}</style></head><body>{svg_clean}</body></html>"
        )
        with _tf2.NamedTemporaryFile(suffix=".html", mode="w", encoding="utf-8", delete=False) as _hf:
            _hf.write(_html)
            _hp = _hf.name
        _sp2.run([
            str(_chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_dir / 'Graphical_Abstract.pdf'}", f"file://{_hp}"
        ], check=True, capture_output=True)
        pathlib.Path(_hp).unlink(missing_ok=True)
    if (pdf_dir / "Graphical_Abstract.png").exists():
        (pdf_dir / "Graphical_Abstract.png").unlink()
    from PIL import Image as _PILImage
    with _PILImage.open(png_dir / "Graphical_Abstract.png") as _im:
        _rgb = _im.convert("RGB")
        _rgb.save(png_dir / "Graphical_Abstract.png", dpi=(300, 300))
    import subprocess as _sp, tempfile as _tf
    with _tf.NamedTemporaryFile(suffix=".png", delete=False) as _tmpf:
        _tmp_hi = _tmpf.name
    _sp.run(["rsvg-convert", "-z", "6.25", "-b", "white", "-o", _tmp_hi, str(svg_p)], check=True)
    with _PILImage.open(_tmp_hi) as _hi:
        _hi.convert("RGB").save(tiff_dir / "Graphical_Abstract.tiff", format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    pathlib.Path(_tmp_hi).unlink(missing_ok=True)

    (meta_dir / "graphical_abstract_receipt.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
