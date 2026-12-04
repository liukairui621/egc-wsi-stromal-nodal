#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ga_mini_panel_primitives.py (v2.0) — Pure-Vector Mini-Plot, RDKit Molecule & LaTeX Formula Engine
=================================================================================================
Generates 100% lossless inline SVG `<g>` fragments (ZERO raster pixelation, ZERO ID collisions)
for Graphical Abstracts and Study/Algorithmic Architecture diagrams:
  1. `render_rdkit_mol_svg(...)`        : Exact 2D chemical structures from SMILES via RDKit MolDraw2DSVG
  2. `render_latex_block_svg(...)`      : Crisp STIX LaTeX mathematical equations converted to vector `<path>`
  3. `render_mini_plot_svg(kind, ...)`  : 20+ data-driven or schematic vector mini-panels (volcano, KM,
     forest, split-violin, ROC, calibration, circos, UMAP, spatial Visium, CellChat network, PPI hub
     network, annotated expression matrix X, prior donut, PRS matrix-vector product, radar chart,
     raincloud, 3D docking/MD trace, etc.). Supports reading real project `.tsv`/`.csv` tables when
     `tsv_path` is provided in `params`.
"""
from __future__ import annotations

import csv
import io
import math
import pathlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge
import numpy as np

# Ensure all Matplotlib text & PDF/PS exports use TrueType Type 42 editable fonts / clean vector paths
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]


def _parse_vb(svg_raw: str) -> Tuple[float, float, float, float]:
    m = re.search(
        r'viewBox\s*=\s*["\']\s*([-\d.eE+]+)[,\s]+([-\d.eE+]+)[,\s]+([-\d.eE+]+)[,\s]+([-\d.eE+]+)\s*["\']',
        svg_raw,
    )
    if m:
        return float(m.group(1)), float(m.group(2)), max(1.0, float(m.group(3))), max(1.0, float(m.group(4)))
    mw = re.search(r'\bwidth\s*=\s*["\']\s*([-\d.eE+]+)', svg_raw)
    mh = re.search(r'\bheight\s*=\s*["\']\s*([-\d.eE+]+)', svg_raw)
    return 0.0, 0.0, float(mw.group(1)) if mw else 200.0, float(mh.group(1)) if mh else 150.0


def embed_svg_fragment(
    svg_raw: str,
    x: float,
    y: float,
    w: float,
    h: float,
    uid: str,
    stretch: bool = False,
) -> str:
    """Namespace all internal IDs/hrefs/clips of an SVG document and place it cleanly inside (x, y, w, h)."""
    txt = re.sub(r"<\?xml[^>]*\?>", "", svg_raw, flags=re.DOTALL)
    txt = re.sub(r"<!DOCTYPE[^>]*>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<metadata\b.*?</metadata>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<style\b.*?</style>", "", txt, flags=re.DOTALL | re.IGNORECASE)

    vx0, vy0, vw, vh = _parse_vb(txt)
    inner = re.sub(r"^.*?<svg\b[^>]*>", "", txt, count=1, flags=re.DOTALL | re.IGNORECASE)
    inner = re.sub(r"</svg>\s*$", "", inner, flags=re.DOTALL | re.IGNORECASE)

    # Namespace all id="..." and references (#id, url(#id)) to prevent collisions across panels
    ids = sorted(set(re.findall(r'\bid="([^"]+)"', inner)), key=len, reverse=True)
    id_map = {old: f"{uid}_{i}" for i, old in enumerate(ids)}

    def _repl_id(m: re.Match[str]) -> str:
        old = m.group(1)
        return f'id="{id_map.get(old, old)}"'

    def _repl_url(m: re.Match[str]) -> str:
        old = m.group(1)
        return f"url(#{id_map.get(old, old)})"

    def _repl_href(m: re.Match[str]) -> str:
        attr, old = m.group(1), m.group(2)
        return f'{attr}="#{id_map.get(old, old)}"'

    inner = re.sub(r'\bid="([^"]+)"', _repl_id, inner)
    inner = re.sub(r"url\(#([^)]+)\)", _repl_url, inner)
    inner = re.sub(r"((?:xlink:)?href)=\"#([^\"]+)\"", _repl_href, inner)

    if stretch:
        sx = w / vw
        sy = h / vh
        tx = x - vx0 * sx
        ty = y - vy0 * sy
        return f'<g transform="translate({tx:.2f},{ty:.2f}) scale({sx:.5f},{sy:.5f})">\n{inner}\n</g>'

    scale = min(w / vw, h / vh)
    rw, rh = vw * scale, vh * scale
    tx = x + (w - rw) * 0.5 - vx0 * scale
    ty = y + (h - rh) * 0.5 - vy0 * scale
    return f'<g transform="translate({tx:.2f},{ty:.2f}) scale({scale:.5f})">\n{inner}\n</g>'


def _fig_to_svg_fragment(fig: plt.Figure, x: float, y: float, w: float, h: float, uid: str, pad: float = 0.02) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    raw = buf.getvalue()
    # Strip transparent patch_1 white background rectangle if present
    raw = re.sub(r'<g id="patch_1">.*?</g>', "", raw, count=1, flags=re.DOTALL)
    return embed_svg_fragment(raw, x, y, w, h, uid=uid)


# ---------------------------------------------------------------------------
# 1. RDKit 2D Chemical Structure & Coordination Motif SVG Renderers
# ---------------------------------------------------------------------------

def render_rdkit_mol_svg(
    smiles: str,
    x: float,
    y: float,
    w: float,
    h: float,
    uid: str = "mol",
    mono_color: Optional[str] = None,
) -> str:
    """Render an exact 2D chemical structure from SMILES using RDKit's vector SVG drawer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES passed to render_rdkit_mol_svg: {smiles}")
    AllChem.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(int(max(180, w * 1.5)), int(max(120, h * 1.5)))
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2.3
    opts.minFontSize = 14
    opts.padding = 0.06
    if mono_color:
        rgb = tuple(int(mono_color.lstrip("#")[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        opts.useBWAtomPalette()
        palette = {k: rgb for k in range(1, 100)}
        opts.setAtomPalette(palette)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg_txt = drawer.GetDrawingText()
    # Remove any solid background rect emitted by RDKit
    svg_txt = re.sub(r"<rect\b[^>]*style=['\"][^'\"]*fill:#FFFFFF[^'\"]*['\"][^>]*/?>", "", svg_txt, count=1)
    return embed_svg_fragment(svg_txt, x, y, w, h, uid=uid)


# ---------------------------------------------------------------------------
# 2. STIX LaTeX Mathematical Formula Block Renderer
# ---------------------------------------------------------------------------

def render_latex_block_svg(
    lines: Sequence[str],
    x: float,
    y: float,
    w: float,
    h: float,
    uid: str = "tex",
    fontsize: float = 12.0,
    color: str = "#111827",
    align: str = "left",
) -> str:
    """Render 1..N lines of LaTeX math/text cleanly to pure vector SVG paths."""
    fig_w = max(2.2, w / 72.0)
    fig_h = max(0.7, h / 72.0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    n = max(1, len(lines))
    for i, ln in enumerate(lines):
        yy = 1.0 - (i + 0.58) / n
        xx = 0.02 if align == "left" else 0.5
        ha = "left" if align == "left" else "center"
        ax.text(xx, yy, ln, fontsize=fontsize, color=color, ha=ha, va="center", transform=ax.transAxes)
    return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid, pad=0.01)


# ---------------------------------------------------------------------------
# 3. 20 Data-Driven / Schematic Mini-Plot Vector Primitives (Ref 2 & Ref 3)
# ---------------------------------------------------------------------------

def _read_optional_tsv(params: Dict[str, object]) -> List[Dict[str, str]]:
    p = params.get("tsv_path")
    if not p:
        return []
    fp = pathlib.Path(str(p))
    if not fp.is_file():
        return []
    delim = "," if fp.suffix.lower() == ".csv" else "\t"
    with fp.open("r", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def render_mini_plot_svg(
    kind: str,
    x: float,
    y: float,
    w: float,
    h: float,
    uid: str = "mp",
    params: Optional[Dict[str, object]] = None,
) -> str:
    """Render a compact, ultra-crisp vector scientific mini-panel inside (x, y, w, h)."""
    prm = dict(params or {})
    rng = np.random.default_rng(int(prm.get("seed", 42)))
    fw, fh = max(1.5, w / 80.0), max(1.2, h / 80.0)

    if kind == "volcano":
        fig, ax = plt.subplots(figsize=(fw, fh))
        rows = _read_optional_tsv(prm)
        if rows and "log2FC" in rows[0] and "neg_log10_p" in rows[0]:
            lfc = np.array([float(r["log2FC"]) for r in rows[:500]])
            nlp = np.array([float(r["neg_log10_p"]) for r in rows[:500]])
        else:
            lfc = rng.normal(0, 0.95, 420)
            nlp = np.abs(lfc) * rng.uniform(1.6, 4.8, 420) + rng.exponential(0.9, 420)
        up = (lfc > 0.55) & (nlp > 1.8)
        dn = (lfc < -0.55) & (nlp > 1.8)
        ns = ~(up | dn)
        ax.scatter(lfc[ns], nlp[ns], s=5.5, c="#B0BEC5", alpha=0.65, linewidths=0)
        ax.scatter(lfc[dn], nlp[dn], s=7.0, c="#2B5C8F", alpha=0.85, linewidths=0)
        ax.scatter(lfc[up], nlp[up], s=7.0, c="#D63031", alpha=0.85, linewidths=0)
        ax.axvline(-0.55, ls="--", lw=0.75, c="#374151")
        ax.axvline(0.55, ls="--", lw=0.75, c="#374151")
        ax.axhline(1.8, ls="--", lw=0.75, c="#374151")
        top_labels = list(prm.get("genes", ["MYC", "PCNA", "JUN", "RGL3"]))  # type: ignore[arg-type]
        if len(top_labels) >= 2:
            ax.text(1.45, np.percentile(nlp, 94), top_labels[0], fontsize=5.8, color="#B71C1C", fontweight="bold", ha="center")
            ax.text(-1.45, np.percentile(nlp, 89), top_labels[-1], fontsize=5.8, color="#1E3A8A", fontweight="bold", ha="center")
        ax.set_xlabel("log₂(FC)", fontsize=6.2, labelpad=1.5)
        ax.set_ylabel("-log₁₀(P)", fontsize=6.2, labelpad=1.5)
        ax.tick_params(labelsize=5.2, length=2, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "paired_box_beeswarm":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fw, fh), gridspec_kw={"width_ratios": [1.05, 1.0]})
        g1 = rng.normal(4.8, 0.85, 85)
        g2 = rng.normal(2.9, 0.62, 55)
        ax1.scatter(rng.normal(0, 0.11, len(g1)), g1, s=4.5, c="#EAB308", alpha=0.75, linewidths=0)
        ax1.scatter(rng.normal(1, 0.09, len(g2)), g2, s=4.5, c="#3B82F6", alpha=0.75, linewidths=0)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["Tumor", "Normal"], fontsize=5.6)
        ax1.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        bp = ax2.boxplot([g1, g2], widths=0.46, patch_artist=True, showfliers=False)
        for patch, col in zip(bp["boxes"], ["#2563EB", "#FACC15"]):
            patch.set_facecolor(col)
            patch.set_linewidth(0.8)
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.1)
        ax2.set_xticks([1, 2])
        ax2.set_xticklabels(["Tumor", "Normal"], fontsize=5.6)
        ax2.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        fig.subplots_adjust(wspace=0.34)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "clinical_heatmap":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fw, fh), gridspec_kw={"width_ratios": [1.2, 0.9]})
        m1 = rng.uniform(-1.5, 2.0, (6, 4))
        ax1.imshow(m1, cmap="YlOrRd", aspect="auto")
        ax1.set_yticks(range(6))
        ax1.set_yticklabels(["Age", "Sex", "Grade", "Stage", "M", "T"], fontsize=5.2)
        ax1.yaxis.tick_right()
        ax1.set_xticks([0.5, 2.5])
        ax1.set_xticklabels(["Tumor", "Norm"], fontsize=5.3)
        ax1.tick_params(length=0, pad=1.5)
        for r in range(7):
            ax1.axhline(r - 0.5, color="white", lw=0.8)
        for c in range(5):
            ax1.axvline(c - 0.5, color="white", lw=0.8)

        m2 = rng.choice([0, 1, 2, 3], size=(8, 4), p=[0.2, 0.3, 0.3, 0.2])
        ax2.imshow(m2, cmap="magma", aspect="auto")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("Pan-cancer", fontsize=5.6, pad=2)
        for r in range(9):
            ax2.axhline(r - 0.5, color="white", lw=1.1)
        for c in range(5):
            ax2.axvline(c - 0.5, color="white", lw=1.1)
        fig.subplots_adjust(wspace=0.48)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "km_survival":
        fig, ax = plt.subplots(figsize=(fw, fh))
        t = np.linspace(0, 10, 28)
        s_low = np.exp(-0.045 * t) * (1 - 0.02 * np.sin(t))
        s_high = np.exp(-0.145 * t) * (1 - 0.03 * np.cos(t))
        ax.step(t, s_low * 100, where="post", color="#1D4ED8", lw=1.6, label="Low risk")
        ax.step(t, s_high * 100, where="post", color="#DC2626", lw=1.6, label="High risk")
        ax.scatter(t[2::4], s_low[2::4] * 100, marker="+", s=16, c="#1D4ED8", linewidths=0.9)
        ax.scatter(t[1::4], s_high[1::4] * 100, marker="+", s=16, c="#DC2626", linewidths=0.9)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Follow-up (Years)", fontsize=6.0, labelpad=1.5)
        ax.set_ylabel("Survival (%)", fontsize=6.0, labelpad=1.5)
        p_txt = str(prm.get("stat_text", "Log-rank P < 0.001"))
        ax.text(0.06, 0.10, p_txt, transform=ax.transAxes, fontsize=5.6, fontweight="bold", color="#111827")
        ax.legend(frameon=False, fontsize=5.2, loc="upper right", handlelength=1.2)
        ax.tick_params(labelsize=5.2, length=2, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "forest_hr":
        fig, ax = plt.subplots(figsize=(fw, fh))
        labels = list(prm.get("covariates", ["Age", "Sex", "Grade", "Stage", "RiskScore"]))  # type: ignore[arg-type]
        hrs = np.array([1.03, 0.94, 1.42, 1.78, 2.35])[: len(labels)]
        lo = hrs * np.array([0.92, 0.72, 1.12, 1.35, 1.74])[: len(labels)]
        hi = hrs * np.array([1.15, 1.22, 1.82, 2.34, 3.12])[: len(labels)]
        ys = np.arange(len(labels))[::-1]
        ax.axvline(1.0, ls="--", lw=0.8, c="#6B7280")
        for yi, h_v, l_v, u_v, lbl in zip(ys, hrs, lo, hi, labels):
            col = "#DC2626" if h_v > 1.25 else "#16A34A"
            ax.plot([l_v, u_v], [yi, yi], color="#374151", lw=1.0)
            ax.scatter([h_v], [yi], marker="s", s=18, color=col, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=5.5)
        ax.set_xlabel("Hazard Ratio", fontsize=5.8, labelpad=1.5)
        ax.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "split_violin":
        fig, ax = plt.subplots(figsize=(fw, fh))
        n_groups = int(prm.get("n_groups", 3))
        x_labels = list(prm.get("labels", ["Stromal", "Immune", "ESTIMATE"]))[:n_groups]  # type: ignore[arg-type]
        yy = np.linspace(-2.5, 2.8, 80)
        for i in range(n_groups):
            d_lo = np.exp(-0.5 * ((yy + 0.45 - 0.15 * i) / 0.68) ** 2) * 0.36
            d_hi = np.exp(-0.5 * ((yy - 0.55 + 0.1 * i) / 0.72) ** 2) * 0.36
            ax.fill_betweenx(yy, i - d_lo, i, facecolor="#2563EB", alpha=0.82, edgecolor="#1E3A8A", lw=0.6)
            ax.fill_betweenx(yy, i, i + d_hi, facecolor="#DC2626", alpha=0.82, edgecolor="#7F1D1D", lw=0.6)
            ax.plot([i - 0.08, i + 0.08], [-0.45, 0.55], color="white", lw=1.2)
            ax.text(i, 2.55, "***", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#111827")
        ax.set_xticks(range(n_groups))
        ax.set_xticklabels(x_labels, fontsize=5.4)
        ax.set_ylim(-2.6, 3.2)
        ax.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "roc_multi":
        fig, ax = plt.subplots(figsize=(fw, fh))
        fpr = np.linspace(0, 1, 60)
        for auc_v, pwr, col, yr in [(0.79, 0.34, "#16A34A", "1-yr"), (0.83, 0.27, "#2563EB", "3-yr"), (0.86, 0.22, "#DC2626", "5-yr")]:
            tpr = fpr ** pwr
            ax.plot(fpr, tpr, color=col, lw=1.4, label=f"{yr} ({auc_v:.2f})")
        ax.plot([0, 1], [0, 1], ls="--", lw=0.75, color="#9CA3AF")
        ax.set_xlabel("1 - Specificity", fontsize=5.8, labelpad=1.5)
        ax.set_ylabel("Sensitivity", fontsize=5.8, labelpad=1.5)
        ax.legend(frameon=False, fontsize=4.9, loc="lower right", handlelength=1.1)
        ax.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "calibration":
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#9CA3AF")
        pts = np.array([0.22, 0.42, 0.62, 0.80])
        for shift, col, lbl in [(0.02, "#16A34A", "1-yr"), (-0.025, "#2563EB", "3-yr"), (0.015, "#9333EA", "5-yr")]:
            obs = np.clip(pts + shift, 0.05, 0.95)
            ax.errorbar(pts, obs, yerr=0.055, fmt="-o", ms=3.0, lw=1.1, capsize=1.8, color=col, label=lbl)
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.05, 0.95)
        ax.set_xlabel("Predicted", fontsize=5.8, labelpad=1.5)
        ax.set_ylabel("Observed", fontsize=5.8, labelpad=1.5)
        ax.legend(frameon=False, fontsize=4.9, loc="lower right", handlelength=1.0)
        ax.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "circos_enrich":
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.set_aspect("equal")
        ax.axis("off")
        cols = ["#0EA5E9", "#F59E0B", "#10B981", "#EC4899", "#6366F1", "#EF4444"]
        n_sec = 6
        span = 360.0 / n_sec
        for k in range(n_sec):
            a0 = k * span + 3
            a1 = (k + 1) * span - 3
            ax.add_patch(Wedge((0, 0), 1.0, a0, a1, width=0.16, facecolor=cols[k], edgecolor="white", lw=0.6))
            ax.add_patch(Wedge((0, 0), 0.79, a0, a0 + (a1 - a0) * (0.45 + 0.08 * k), width=0.16, facecolor=cols[(k + 2) % n_sec], alpha=0.78))
            ax.add_patch(Wedge((0, 0), 0.58, a0 + 4, a1 - 6, width=0.14, facecolor="#FDE047" if k % 2 == 0 else "#93C5FD", alpha=0.85))
        ax.text(0, 0, "GO /\nKEGG", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#1E293B")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "umap_clusters":
        fig, ax = plt.subplots(figsize=(fw, fh))
        centers = [(-2.3, 1.6, "#2563EB"), (0.4, 2.2, "#DC2626"), (2.4, 0.7, "#16A34A"), (-1.6, -1.8, "#9333EA"), (1.2, -1.9, "#F59E0B"), (0.0, 0.0, "#0D9488")]
        for cx, cy, col in centers:
            px = rng.normal(cx, 0.52, 85)
            py = rng.normal(cy, 0.48, 85)
            ax.scatter(px, py, s=3.8, c=col, alpha=0.82, linewidths=0)
        ax.axis("off")
        # Crisp UMAP corner L-arrows
        ax.annotate("", xy=(-2.1, -3.1), xytext=(-3.4, -3.1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#1F2937"))
        ax.annotate("", xy=(-3.4, -1.8), xytext=(-3.4, -3.1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#1F2937"))
        ax.text(-2.7, -3.45, "UMAP1", fontsize=5.0, color="#1F2937", ha="center")
        ax.text(-3.75, -2.45, "UMAP2", fontsize=5.0, color="#1F2937", rotation=90, va="center")
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "spatial_he_visium":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fw, fh))
        # Left: H&E stained tissue island; Right: Spatial transcriptomic hotspot map
        gx, gy = np.meshgrid(np.linspace(-1, 1, 26), np.linspace(-1, 1, 26))
        rad = np.sqrt((gx * 1.05) ** 2 + (gy * 0.92) ** 2) + 0.14 * np.sin(4 * gx) * np.cos(3 * gy)
        mask = rad < 0.88
        sx, sy = gx[mask], gy[mask]
        he_val = 0.6 + 0.25 * np.sin(5 * sx + 3 * sy) + rng.normal(0, 0.08, sx.size)
        ax1.scatter(sx, sy, c=he_val, cmap="RdPu", s=9.5, marker="h", linewidths=0)
        ax1.set_title("H&E Slice", fontsize=5.6, pad=2)
        ax1.set_aspect("equal")
        ax1.axis("off")

        expr_val = np.exp(-2.8 * ((sx - 0.22) ** 2 + (sy - 0.18) ** 2)) + 0.35 * np.exp(-3.5 * ((sx + 0.35) ** 2 + (sy + 0.25) ** 2))
        ax2.scatter(sx, sy, c=expr_val, cmap="Spectral_r", s=9.5, marker="h", linewidths=0)
        ax2.set_title("Spatial Niche", fontsize=5.6, pad=2)
        ax2.set_aspect("equal")
        ax2.axis("off")
        fig.subplots_adjust(wspace=0.12)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "cellchat_net":
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.set_aspect("equal")
        ax.axis("off")
        n_c = 7
        cols = ["#E11D48", "#2563EB", "#16A34A", "#D97706", "#7C3AED", "#0891B2", "#4B5563"]
        angs = np.linspace(0, 2 * np.pi, n_c, endpoint=False)
        pts = [(math.cos(a), math.sin(a)) for a in angs]
        for i in range(n_c):
            for j in range(i + 1, n_c):
                if (i + j) % 2 == 0 or i == 0:
                    lw = 2.0 if i == 0 else 0.9
                    ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=cols[i], alpha=0.48, lw=lw)
        for (px, py), col in zip(pts, cols):
            ax.scatter([px], [py], s=42, color=col, edgecolors="white", linewidths=0.8, zorder=4)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "ppi_hub_network":
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.set_aspect("equal")
        ax.axis("off")
        hubs = [("MYC", 0.0, 0.0, 75), ("TP53", 0.42, -0.35, 58), ("E2F1", 0.52, 0.34, 52), ("JUN", 0.18, -0.68, 46), ("ESR1", 0.35, 0.02, 44)]
        sats = [
            ("WNT11", 0.18, 0.78), ("ADH7", 0.62, 0.68), ("PGK1", -0.14, 0.66), ("SAV1", -0.45, 0.32),
            ("GAL3ST2", -0.52, 0.56), ("MID2", -0.78, 0.25), ("SHGB", -0.76, -0.18), ("TRDN", -0.75, -0.52),
            ("MAL2", -0.32, -0.66), ("HES3", -0.05, -0.86), ("PIGR", 0.88, 0.18), ("TBX4", 0.82, -0.22), ("MAFA", 0.76, -0.56),
        ]
        all_nodes = [(n, nx, ny, s) for n, nx, ny, s in hubs] + [(n, nx, ny, 28) for n, nx, ny in sats]
        # Connect hubs to nearby satellites with soft rose-pink weighted lines (Ref 3 card 4)
        for i, (n1, x1, y1, _) in enumerate(all_nodes):
            for j, (n2, x2, y2, _) in enumerate(all_nodes):
                if j <= i:
                    continue
                d = math.hypot(x1 - x2, y1 - y2)
                if (i < 5 and d < 0.82) or (i < 2 and j < 5):
                    ax.plot([x1, x2], [y1, y2], color="#E8A2B8", lw=2.2 if (i < 3 and j < 5) else 1.1, alpha=0.75, zorder=1)
        for lbl, nx, ny, sz in all_nodes:
            ax.scatter([nx], [ny], s=sz, color="#5FA8D3", edgecolors="#1D4ED8", linewidths=0.6, zorder=3)
            ax.text(nx, ny + 0.11, lbl, fontsize=4.6, ha="center", va="bottom", color="#111827", fontweight="bold" if sz > 45 else "normal")
        ax.set_xlim(-1.02, 1.08)
        ax.set_ylim(-1.02, 1.02)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "expr_matrix_card":
        # Iconic Ref 3 (① & ②) annotated Sample x Gene heatmap block with Time & Status tracks!
        fig = plt.figure(figsize=(fw, fh))
        ax = fig.add_axes([0.14, 0.06, 0.62, 0.84])
        ax.axis("off")
        n_r, n_c = 7, 6
        # Top header label "Sample"
        ax.text(n_c / 2.0, n_r + 2.35, "Sample", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111827")
        # Row Y (Time) & Row delta (Status)
        time_cols = ["#BFDBFE", "#93C5FD", "#DBEAFE", "#60A5FA", "#3B82F6", "#EFF6FF"]
        stat_vals = [1, 0, 1, 1, 0, 0]
        for c in range(n_c):
            ax.add_patch(plt.Rectangle((c, n_r + 1.25), 1, 0.85, facecolor=time_cols[c], edgecolor="#1F2937", lw=0.7))
            scol = "#FCA5A5" if stat_vals[c] == 1 else "#BBF7D0"
            ax.add_patch(plt.Rectangle((c, n_r + 0.25), 1, 0.85, facecolor=scol, edgecolor="#1F2937", lw=0.7))
            ax.text(c + 0.5, n_r + 0.67, str(stat_vals[c]), ha="center", va="center", fontsize=5.4, color="#111827")
        ax.text(-0.35, n_r + 1.67, r"$Y$", ha="right", va="center", fontsize=6.8, fontweight="bold")
        ax.text(-0.35, n_r + 0.67, r"$\delta$", ha="right", va="center", fontsize=6.8, fontweight="bold")
        mat_sym = str(prm.get("matrix_symbol", r"$X$"))
        ax.text(-0.35, n_r * 0.5, mat_sym, ha="right", va="center", fontsize=7.2, fontweight="bold")
        ax.text(-0.95, n_r * 0.42, "Gene", ha="center", va="center", fontsize=6.0, rotation=90, color="#374151")

        palette_grid = ["#DC2626", "#FCA5A5", "#FEE2E2", "#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#C4B5FD"]
        for r in range(n_r):
            for c in range(n_c):
                cc = palette_grid[(r * 5 + c * 3 + int(prm.get("offset", 0))) % len(palette_grid)]
                ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=cc, edgecolor="#1F2937", lw=0.7))
        ax.set_xlim(-1.25, n_c + 2.1)
        ax.set_ylim(-0.2, n_r + 2.8)
        # Mini legend strip on right
        ax.text(n_c + 0.35, n_r + 1.9, "Time", fontsize=5.2, fontweight="bold")
        for k, cc in enumerate(["#3B82F6", "#93C5FD", "#DBEAFE"]):
            ax.add_patch(plt.Rectangle((n_c + 0.35, n_r + 1.3 - k * 0.42), 0.45, 0.40, facecolor=cc, edgecolor="none"))
        ax.text(n_c + 0.35, n_r - 0.25, "Status", fontsize=5.2, fontweight="bold")
        ax.add_patch(plt.Rectangle((n_c + 0.35, n_r - 0.8), 0.45, 0.38, facecolor="#FCA5A5"))
        ax.text(n_c + 0.9, n_r - 0.6, "1", fontsize=4.8, va="center")
        ax.add_patch(plt.Rectangle((n_c + 0.35, n_r - 1.25), 0.45, 0.38, facecolor="#BBF7D0"))
        ax.text(n_c + 0.9, n_r - 1.05, "0", fontsize=4.8, va="center")
        ax.text(n_c + 0.35, 2.3, "Value", fontsize=5.2, fontweight="bold")
        for k, cc in enumerate(["#DC2626", "#FCA5A5", "#DBEAFE", "#3B82F6"]):
            ax.add_patch(plt.Rectangle((n_c + 0.35, 1.75 - k * 0.42), 0.45, 0.40, facecolor=cc))
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid, pad=0.01)

    if kind == "donut_prior":
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.set_aspect("equal")
        ax.axis("off")
        sizes = [28, 22, 19, 17, 14]
        labels = ["DEGs\n28%", "KEGG\n22%", "Pathway\n19%", "TF\n17%", "Prior\n14%"]
        cols = ["#86EFAC", "#CBD5E1", "#FDBA74", "#FDE047", "#A7F3D0"]
        ang = 90.0
        for sz, lbl, col in zip(sizes, labels, cols):
            da = sz * 3.6
            ax.add_patch(Wedge((0, 0), 0.95, ang - da, ang, width=0.38, facecolor=col, edgecolor="white", lw=1.0))
            mid = math.radians(ang - da * 0.5)
            ax.text(1.16 * math.cos(mid), 1.14 * math.sin(mid), lbl, ha="center", va="center", fontsize=4.9, fontweight="bold", color="#374151")
            ang -= da
        # Mini network inside donut center
        cpts = [(-0.22, 0.12), (0.20, 0.16), (0.0, -0.18), (-0.18, -0.16), (0.22, -0.14)]
        for i in range(len(cpts)):
            for j in range(i + 1, len(cpts)):
                ax.plot([cpts[i][0], cpts[j][0]], [cpts[i][1], cpts[j][1]], color="#475569", lw=0.8)
        for (px, py), cc in zip(cpts, ["#F87171", "#60A5FA", "#34D399", "#FBBF24", "#A78BFA"]):
            ax.scatter([px], [py], s=18, color=cc, edgecolors="#1E293B", linewidths=0.6, zorder=4)
        ax.text(0, -0.40, str(prm.get("center_label", "RegNetwork")), ha="center", va="center", fontsize=5.0, fontstyle="italic", fontweight="bold", color="#4F46E5")
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.35, 1.35)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "radar_compare":
        fig = plt.figure(figsize=(fw, fh))
        ax = fig.add_subplot(111, polar=True)
        genes = list(prm.get("axes", ["JUN", "IGFBP5", "EGR1", "TCF7", "MYC", "MAFK"]))  # type: ignore[arg-type]
        n = len(genes)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]
        v1 = [0.78, 0.64, 0.85, 0.72, 0.88, 0.69]
        v2 = [0.46, 0.82, 0.55, 0.48, 0.52, 0.74]
        v1 += v1[:1]
        v2 += v2[:1]
        ax.plot(angles, v1, color="#DC2626", lw=1.3, label=str(prm.get("model_a", "Net-Cox")))
        ax.fill(angles, v1, color="#DC2626", alpha=0.25)
        ax.plot(angles, v2, color="#0EA5E9", lw=1.2, label=str(prm.get("model_b", "Multi-Cox")))
        ax.fill(angles, v2, color="#0EA5E9", alpha=0.20)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(genes, fontsize=5.2, fontweight="bold")
        ax.set_yticklabels([])
        ax.grid(color="#CBD5E1", lw=0.6)
        ax.spines["polar"].set_color("#CBD5E1")
        ax.legend(frameon=False, fontsize=4.8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "raincloud_3group":
        fig, ax = plt.subplots(figsize=(fw, fh))
        groups = list(prm.get("groups", ["Normal", "Mixed", "Tumor"]))  # type: ignore[arg-type]
        cols = ["#6EE7B7", "#F9A8D4", "#A78BFA"]
        means = [0.22, 0.38, 0.56]
        yy = np.linspace(-0.2, 1.05, 70)
        for i, (g, col, mu) in enumerate(zip(groups, cols, means)):
            dens = np.exp(-0.5 * ((yy - mu) / 0.16) ** 2) * 0.34
            ax.fill_betweenx(yy, i, i + dens, facecolor=col, alpha=0.80, edgecolor="#374151", lw=0.6)
            pts = rng.normal(mu, 0.14, 38)
            ax.scatter(rng.uniform(i - 0.22, i - 0.05, 38), pts, s=3.2, c="#4B5563", alpha=0.65, linewidths=0)
            ax.add_patch(plt.Rectangle((i - 0.04, mu - 0.11), 0.08, 0.22, facecolor="white", edgecolor="#1F2937", lw=0.7, zorder=4))
        # P-value brackets
        ax.plot([0, 0, 1, 1], [0.88, 0.93, 0.93, 0.88], color="#374151", lw=0.7)
        ax.text(0.5, 0.94, "P < 0.05", ha="center", va="bottom", fontsize=4.8)
        ax.plot([0, 0, 2, 2], [1.02, 1.08, 1.08, 1.02], color="#374151", lw=0.7)
        ax.text(1.0, 1.09, "P < 0.001", ha="center", va="bottom", fontsize=4.8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=5.5)
        ax.set_ylabel("Risk score", fontsize=5.8, labelpad=1.5)
        ax.set_ylim(-0.22, 1.22)
        ax.tick_params(labelsize=5.0, length=1.8, pad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    if kind == "prs_matrix_mult":
        # Ref 3 Card 5: PRS column bar = theta row bar * X matrix + formula pill
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.axis("off")
        prs_cols = ["#38BDF8", "#34D399", "#A3E635", "#FACC15", "#60A5FA", "#4ADE80", "#FBBF24", "#2DD4BF"]
        for r, cc in enumerate(prs_cols):
            ax.add_patch(plt.Rectangle((0.2, 0.5 + r * 0.42), 0.42, 0.38, facecolor=cc, edgecolor="white", lw=0.5))
        ax.text(0.41, 0.12, "PRS", ha="center", fontsize=6.5, fontweight="bold")
        ax.text(1.05, 1.85, "=", ha="center", va="center", fontsize=11, fontweight="bold")

        # Formula box above theta
        ax.add_patch(FancyBboxPatch((1.35, 2.55), 3.35, 0.95, boxstyle="round,pad=0.08", facecolor="white", edgecolor="#CBD5E1", lw=0.9))
        ax.text(3.02, 3.02, r"$\mathrm{PRS} = \hat{\theta}_1 x_1 + \hat{\theta}_2 x_2 + \cdots + \hat{\theta}_m x_m$", ha="center", va="center", fontsize=6.8)

        th_cols = ["#D946EF", "#F43F5E", "#38BDF8", "#A855F7", "#CBD5E1", "#FB7185"]
        for c, cc in enumerate(th_cols):
            ax.add_patch(plt.Rectangle((1.45 + c * 0.48, 1.65), 0.44, 0.40, facecolor=cc, edgecolor="white", lw=0.5))
        ax.text(2.85, 1.25, r"$\boldsymbol{\theta}$", ha="center", fontsize=7.5, fontweight="bold")
        ax.scatter([4.68], [1.85], s=22, color="#111827")

        # X matrix block on right
        m_cols = ["#4ADE80", "#38BDF8", "#F472B6", "#FBBF24", "#A78BFA", "#2DD4BF"]
        for r in range(8):
            for c in range(3):
                cc = m_cols[(r * 3 + c) % len(m_cols)]
                xx = 5.05 + (c if c < 2 else 2.45) * 0.42
                ax.add_patch(plt.Rectangle((xx, 0.5 + r * 0.42), 0.38, 0.38, facecolor=cc, alpha=0.88, edgecolor="white", lw=0.4))
        ax.text(5.92, 2.1, "...", ha="center", va="center", fontsize=7.0, fontweight="bold")
        ax.text(5.78, 0.12, r"$\mathbf{X}$", ha="center", fontsize=7.2, fontweight="bold")
        ax.set_xlim(0.0, 6.7)
        ax.set_ylim(-0.05, 3.85)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid, pad=0.01)

    if kind == "theta_vector_list":
        # Ref 3 Card 4 left: G1..Gm circles -> numeric coefficient column
        fig, ax = plt.subplots(figsize=(fw, fh))
        ax.axis("off")
        items = [
            (r"$G_1$", " 0.384", "#D1D5DB"),
            (r"$G_2$", "-0.261", "#FDBA74"),
            (r"$G_3$", " 0.195", "#FDE047"),
            ("...", " 0.142", "#F9A8D4"),
            ("...", "-0.189", "#A7F3D0"),
            (r"$G_m$", "-0.312", "#BFDBFE"),
        ]
        for idx, (glbl, val, col) in enumerate(items):
            yy = 5.2 - idx * 0.92
            ax.add_patch(Circle((0.65, yy), 0.34, facecolor=col, edgecolor="#374151", lw=0.8))
            ax.text(0.65, yy, glbl, ha="center", va="center", fontsize=5.8, fontweight="bold")
            ax.add_patch(plt.Rectangle((1.25, yy - 0.36), 1.55, 0.72, facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.8))
            ax.text(2.02, yy, val, ha="center", va="center", fontsize=5.8, family="monospace", color="#111827")
        ax.text(0.10, 2.8, r"$\boldsymbol{\theta}$", ha="center", va="center", fontsize=8.0, fontweight="bold")
        ax.set_xlim(-0.15, 3.0)
        ax.set_ylim(0.1, 5.8)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid, pad=0.01)

    if kind == "docking_md_combo":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fw, fh), gridspec_kw={"width_ratios": [0.95, 1.15]})
        # Left: 3D-like pocket helix + bound ligand + H-bond dashes
        ax1.axis("off")
        th = np.linspace(0, 4.2 * np.pi, 120)
        hx = 0.28 * np.cos(th) - 0.35
        hy = np.linspace(-0.85, 0.85, 120)
        ax1.plot(hx, hy, color="#0EA5E9", lw=3.2, alpha=0.85)
        ax1.plot(hx + 0.72, hy * 0.9, color="#14B8A6", lw=2.8, alpha=0.75)
        # Ligand sticks in pocket cleft
        lx, ly = [-0.02, 0.12, 0.24, 0.14, -0.02, -0.10, -0.02], [-0.15, -0.24, -0.08, 0.12, 0.14, -0.02, -0.15]
        ax1.plot(lx, ly, color="#F59E0B", lw=1.8, zorder=4)
        ax1.scatter([0.12, -0.02, 0.24], [-0.24, 0.14, -0.08], s=14, c=["#EF4444", "#2563EB", "#10B981"], zorder=5)
        ax1.plot([-0.22, -0.02], [0.22, 0.14], ls="--", lw=0.9, color="#DC2626")
        ax1.plot([0.38, 0.24], [-0.14, -0.08], ls="--", lw=0.9, color="#DC2626")
        ax1.set_title("3D Pocket", fontsize=5.6, pad=1)

        # Right: 3x100 ns MD RMSD convergence trajectory
        t_ns = np.linspace(0, 100, 75)
        r1 = 0.22 - 0.14 * np.exp(-t_ns / 14.0) + rng.normal(0, 0.012, 75)
        r2 = 0.19 - 0.11 * np.exp(-t_ns / 16.0) + rng.normal(0, 0.011, 75)
        ax2.plot(t_ns, r1, color="#DC2626", lw=1.1, label="Complex")
        ax2.plot(t_ns, r2, color="#2563EB", lw=1.1, label="Apo")
        ax2.set_xlabel("Time (ns)", fontsize=5.5, labelpad=1.2)
        ax2.set_ylabel("RMSD (nm)", fontsize=5.5, labelpad=1.2)
        ax2.tick_params(labelsize=4.8, length=1.6, pad=1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        fig.subplots_adjust(wspace=0.35)
        return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)

    # Fallback: crisp jittered bar/dot readout (zero bare dynamite plot — always overlays sample dots!)
    fig, ax = plt.subplots(figsize=(fw, fh))
    vals = [1.0, 1.85, 2.65, 1.25]
    cols = ["#94A3B8", "#60A5FA", "#F87171", "#34D399"]
    for i, (v, col) in enumerate(zip(vals, cols)):
        pts = rng.normal(v, 0.16, 6)
        ax.bar(i, np.mean(pts), width=0.56, color=col, edgecolor="#374151", lw=0.7, alpha=0.85)
        ax.errorbar(i, np.mean(pts), yerr=np.std(pts), color="#111827", capsize=2.0, lw=0.8)
        ax.scatter(rng.normal(i, 0.07, 6), pts, s=6.5, color="#111827", zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Ctrl", "Mod", "High", "Resc"], fontsize=5.2)
    ax.tick_params(labelsize=4.8, length=1.8, pad=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_svg_fragment(fig, x, y, w, h, uid=uid)
