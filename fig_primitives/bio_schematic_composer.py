#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bio_schematic_composer.py (v2.0) — Publication-Grade Multi-Genre Vector Graphical Abstract Engine
=================================================================================================
Replaces watermarked BioRender exports and strictly prohibited generative-AI raster images with
100% deterministic, reproducible, zero-watermark SVG/PDF/PNG schematics powered by:
  - 82 High-Detail 2.5D Open-License Biomedical & Biomaterial Vector Illustrations (`assets/svg_bioicons/`)
  - Pure-Vector Mini-Plot Thumbnails, RDKit 2D Chemical Structures & STIX LaTeX Equations
    (`ga_mini_panel_primitives.py`)
  - `rsvg-convert` high-DPI PDF + PNG export & automatic open-license attribution tracking.

Supported layout modes (`--mode`):
  1. `zoom_callout_mechanism` (Ref 1 Genre):
     Multi-row serpentine synthesis / cell engineering / in vivo therapy flow -> dashed trapezoidal
     zoom-in callout -> multi-compartment immune niche + curved double phospholipid bilayer cell
     cutaway + 3D mitochondrion/nucleus signaling + vascular regression.
  2. `multiomics_atlas` (Ref 2 Genre):
     Dashed modular multi-omics storyboard with deep-navy pill headers combining 2.5D anatomical/lab
     illustrations and data-driven vector mini-plots (volcano, KM, forest, violin, ROC, calibration,
     circos, scRNA UMAP, spatial Visium, 3D pocket/MD, clean wet-lab validation).
  3. `algorithm_framework` (Ref 3 Genre):
     Top `Panel A` clinical staging & multi-cohort modeling overview + bottom `Panel B ①–⑥`
     mathematical optimization equations, annotated expression matrices X, network regularization,
     parameter vector θ, PRS matrix multiplication, and external KM/raincloud validation.
  4. `mechanism` (Upgraded v1.0 split subcellular signaling diagram, backward-compatible).
  5. `architecture` (Upgraded v1.0 multi-stage column architecture diagram, backward-compatible).
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ga_mini_panel_primitives as mpp

DEFAULT_ICON_DIR = SCRIPT_DIR.parent / "assets" / "svg_bioicons"
DEFAULT_RSVG_CANDIDATES = [
    "./fig_primitives",
    ".",
    shutil.which("rsvg-convert") or "",
]


def resolve_rsvg_bin() -> str:
    for c in DEFAULT_RSVG_CANDIDATES:
        if c and pathlib.Path(c).is_file():
            return c
    raise FileNotFoundError("rsvg-convert not found in bio_m5 environment.")


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _load_manifest_licenses(icon_dir: pathlib.Path = DEFAULT_ICON_DIR) -> Dict[str, Dict[str, str]]:
    mp = icon_dir / "ICON_MANIFEST.json"
    if not mp.is_file():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return {str(it["name"]): it for it in data.get("icons", [])}
    except Exception:
        return {}


def _load_inline_icon(
    icon_name: str,
    x: float,
    y: float,
    size: float,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
    uid: str = "ic",
    w: Optional[float] = None,
    h: Optional[float] = None,
    flip_x: bool = False,
    used_icons: Optional[Set[str]] = None,
) -> str:
    """Embed any tight-cropped SVG icon from `svg_bioicons` centered at `(x, y)` inside `(w, h)`."""
    bw = float(w if w is not None else size)
    bh = float(h if h is not None else size)
    svg_p = icon_dir / f"{icon_name}.svg"
    if not svg_p.is_file():
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{min(bw, bh)*0.42:.1f}" '
            f'fill="#DBEAFE" stroke="#1E40AF" stroke-width="2"/>'
        )
    if used_icons is not None:
        used_icons.add(icon_name)
    raw = svg_p.read_text(encoding="utf-8")
    frag = mpp.embed_svg_fragment(raw, x - bw / 2.0, y - bh / 2.0, bw, bh, uid=uid)
    if flip_x:
        return f'<g transform="translate({2*x:.2f},0) scale(-1,1)">\n{frag}\n</g>'
    return frag


def _build_attribution_summary(used_icons: Set[str], icon_dir: pathlib.Path = DEFAULT_ICON_DIR) -> Optional[str]:
    meta = _load_manifest_licenses(icon_dir)
    cc_by_authors: Set[str] = set()
    for ic in used_icons:
        info = meta.get(ic, {})
        lic = str(info.get("license", "CC0-1.0"))
        if lic.startswith("CC-BY"):
            cc_by_authors.add(f"{info.get('author', 'Bioicons')} ({lic})")
    if not cc_by_authors:
        return None
    joined = ", ".join(sorted(cc_by_authors))
    return f"Vector biomedical icons adapted from open-license collections: {joined}."


def _convert_svg_outputs(
    svg_path: pathlib.Path,
    out_pdf: Optional[pathlib.Path],
    out_png: Optional[pathlib.Path],
    zoom: float = 2.2,
) -> None:
    rsvg = resolve_rsvg_bin()
    if out_pdf:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([rsvg, "-f", "pdf", "-o", str(out_pdf), str(svg_path)], check=True)
    if out_png:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [rsvg, "-f", "png", "-z", f"{zoom:.2f}", "-b", "white", "-o", str(out_png), str(svg_path)],
            check=True,
        )


def _check_boxes_overlap(
    boxes: List[Tuple[str, float, float, float, float]],
    min_gap: float = -2.0,
) -> List[str]:
    overlaps: List[str] = []
    for i in range(len(boxes)):
        n1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 + min_gap and ax1 + min_gap > bx0 and ay0 < by1 + min_gap and ay1 + min_gap > by0:
                overlaps.append(f"Text collision between '{n1}' and '{n2}'")
    return overlaps


def _draw_biochem_edge(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    kind: str = "activate",
    curve: float = 0.0,
    color: str = "#2C3E50",
    lw: float = 2.5,
    label: Optional[str] = None,
    label_offset: Tuple[float, float] = (0.0, -11.0),
    label_bg: bool = True,
    text_boxes: Optional[List[Tuple[str, float, float, float, float]]] = None,
) -> str:
    """Draw smooth quadratic Bézier biochemical or workflow arrow."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux

    sx, sy = x0 + ux * 4.0, y0 + uy * 4.0
    ex, ey = x1 - ux * 9.0, y1 - uy * 9.0
    cx, cy = 0.5 * (sx + ex) + nx * curve, 0.5 * (sy + ey) + ny * curve

    tdx, tdy = ex - cx, ey - cy
    td = max(1.0, math.hypot(tdx, tdy))
    tux, tuy = tdx / td, tdy / td
    tnx, tny = -tuy, tux

    dash = ""
    if kind == "translocate":
        dash = ' stroke-dasharray="6 4"'
    elif kind == "blocked":
        dash = ' stroke-dasharray="5 4"'
        color = "#7F8C8D"
        lw = 2.0

    out = [
        f'<path d="M {sx:.1f} {sy:.1f} Q {cx:.1f} {cy:.1f}, {ex:.1f} {ey:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="{lw:.2f}" stroke-linecap="round"{dash}/>'
    ]

    if kind == "inhibit":
        bx0, by0 = ex - tnx * 8.5, ey - tny * 8.5
        bx1, by1 = ex + tnx * 8.5, ey + tny * 8.5
        out.append(
            f'<line x1="{bx0:.1f}" y1="{by0:.1f}" x2="{bx1:.1f}" y2="{by1:.1f}" '
            f'stroke="{color}" stroke-width="{lw+0.9:.2f}" stroke-linecap="round"/>'
        )
    else:
        tip_x, tip_y = ex + tux * 8.5, ey + tuy * 8.5
        lx, ly = ex - tux * 3.8 + tnx * 5.8, ey - tuy * 3.8 + tny * 5.8
        rx, ry = ex - tux * 3.8 - tnx * 5.8, ey - tuy * 3.8 - tny * 5.8
        out.append(f'<polygon points="{tip_x:.1f},{tip_y:.1f} {lx:.1f},{ly:.1f} {rx:.1f},{ry:.1f}" fill="{color}"/>')

    mx = 0.25 * sx + 0.5 * cx + 0.25 * ex
    my = 0.25 * sy + 0.5 * cy + 0.25 * ey

    if kind == "blocked":
        out.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="9.0" fill="#FDEDEC" stroke="#C0392B" stroke-width="1.8"/>'
            f'<path d="M {mx-4.2:.1f} {my-4.2:.1f} L {mx+4.2:.1f} {my+4.2:.1f} '
            f'M {mx-4.2:.1f} {my+4.2:.1f} L {mx+4.2:.1f} {my-4.2:.1f}" stroke="#C0392B" stroke-width="2.2" stroke-linecap="round"/>'
        )

    if label:
        lx = mx + label_offset[0]
        ly = my + label_offset[1]
        lines = str(label).split("\n")
        max_len = max(len(s) for s in lines)
        est_w = max(34.0, max_len * 6.8 + 10.0)
        est_h = 15.0 * len(lines) + 2.0
        if label_bg:
            out.append(
                f'<rect x="{lx - est_w/2:.1f}" y="{ly - est_h/2:.1f}" width="{est_w:.1f}" height="{est_h:.1f}" '
                f'rx="4" fill="#FFFFFF" fill-opacity="0.86" stroke="none"/>'
            )
        for li, ln_txt in enumerate(lines):
            ty = ly - (len(lines) - 1) * 7.2 + li * 14.5 + 4.0
            out.append(
                f'<text x="{lx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="{color}">{_esc(ln_txt)}</text>'
            )
        if text_boxes is not None:
            text_boxes.append((f"edge:{label}", lx - est_w / 2, ly - est_h / 2, lx + est_w / 2, ly + est_h / 2))

    return "\n".join(out)


def _draw_curved_phospholipid_bilayer(
    p0: Tuple[float, float],
    pc: Tuple[float, float],
    p1: Tuple[float, float],
    n_lipids: int = 44,
    skip_t_ranges: Sequence[Tuple[float, float]] = (),
) -> str:
    """Draw an organic curved double phospholipid bilayer along a quadratic Bézier curve (Ref 1 KFs membrane)."""
    elems: List[str] = []
    for k in range(n_lipids + 1):
        t = k / float(n_lipids)
        if any(a <= t <= b for a, b in skip_t_ranges):
            continue
        bx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * pc[0] + t ** 2 * p1[0]
        by = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * pc[1] + t ** 2 * p1[1]
        dx = 2 * (1 - t) * (pc[0] - p0[0]) + 2 * t * (p1[0] - pc[0])
        dy = 2 * (1 - t) * (pc[1] - p0[1]) + 2 * t * (p1[1] - pc[1])
        d = max(1e-3, math.hypot(dx, dy))
        tx, ty = dx / d, dy / d
        nx, ny = -ty, tx  # Normal vector across membrane

        ox, oy = bx + nx * 13.5, by + ny * 13.5
        ix, iy = bx - nx * 13.5, by - ny * 13.5
        # Tails
        for sgn in (-2.0, 2.0):
            sx, sy = bx + tx * sgn, by + ty * sgn
            elems.append(
                f'<line x1="{sx + nx*10:.1f}" y1="{sy + ny*10:.1f}" x2="{sx + nx*1.5:.1f}" y2="{sy + ny*1.5:.1f}" stroke="#D4AC0D" stroke-width="1.35" stroke-linecap="round"/>'
                f'<line x1="{sx - nx*10:.1f}" y1="{sy - ny*10:.1f}" x2="{sx - nx*1.5:.1f}" y2="{sy - ny*1.5:.1f}" stroke="#D4AC0D" stroke-width="1.35" stroke-linecap="round"/>'
            )
        elems.append(
            f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4.3" fill="url(#memHeadGrad)" stroke="#9C4221" stroke-width="0.95"/>'
            f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="4.3" fill="url(#memHeadGrad)" stroke="#9C4221" stroke-width="0.95"/>'
        )
    return "\n".join(elems)


# ===========================================================================
# MODE 1: `zoom_callout_mechanism` (Ref 1 Genre — Serpentine Macro + Zoom-In Niche)
# ===========================================================================

def render_zoom_callout_mechanism(
    spec: Dict[str, object],
    out_prefix: pathlib.Path,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
) -> Dict[str, object]:
    """Render a multi-scale biomaterial / cell-therapy / animal-to-subcellular zoom-in Graphical Abstract."""
    W, H = 1480, 1380
    used_icons: Set[str] = set()

    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by bio_schematic_composer.py v2.0 | Mode: zoom_callout_mechanism | Zero Watermark -->',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        """  <defs>
    <radialGradient id="warmCanvas" cx="50%" cy="38%" r="68%">
      <stop offset="0%" stop-color="#FFFDFB"/>
      <stop offset="70%" stop-color="#FDF6F0"/>
      <stop offset="100%" stop-color="#FAEBE0"/>
    </radialGradient>
    <radialGradient id="memHeadGrad" cx="35%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#FDEBD0"/>
      <stop offset="100%" stop-color="#CA6F1E"/>
    </radialGradient>
    <radialGradient id="cytoWarm" cx="58%" cy="55%" r="62%">
      <stop offset="0%" stop-color="#FFFDF9"/>
      <stop offset="68%" stop-color="#FDEBD0"/>
      <stop offset="100%" stop-color="#F5CBA7"/>
    </radialGradient>
    <radialGradient id="acidNiche" cx="48%" cy="48%" r="54%">
      <stop offset="0%" stop-color="#FFF5F5"/>
      <stop offset="68%" stop-color="#FED7D7"/>
      <stop offset="100%" stop-color="#FEB2B2"/>
    </radialGradient>
    <linearGradient id="zoomCone" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F56565" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#FED7D7" stop-opacity="0.10"/>
    </linearGradient>
    <linearGradient id="polyStrand" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#CE93D8"/>
      <stop offset="50%" stop-color="#AB47BC"/>
      <stop offset="100%" stop-color="#7B1FA2"/>
    </linearGradient>
    <filter id="softShadow" x="-8%" y="-8%" width="118%" height="122%">
      <feDropShadow dx="0" dy="2.2" stdDeviation="2.8" flood-color="#3E2723" flood-opacity="0.13"/>
    </filter>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="url(#warmCanvas)"/>',
    ]

    if spec.get("title"):
        parts.append(
            f'  <text x="{W/2:.1f}" y="28" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="18.5" font-weight="bold" fill="#3E2723">{_esc(str(spec["title"]))}</text>'
        )

    arrow_c = str(spec.get("macro_arrow_color", "#B45309"))
    label_c = "#7C2D12"

    # ---------------- ROW 1: Ligand + Metal Ion -> Self-Assembled Nanosphere + Coordination Inset ----------------
    mol_smiles = str(spec.get("ligand_smiles", "Oc1ccc(cc1O)/C=C/c2cc(O)cc(O)c2"))
    mol_name = str(spec.get("ligand_label", "Oxyresveratrol (OR)"))
    ion_name = str(spec.get("ion_label", "Mg²⁺"))
    np_name = str(spec.get("np_label", "OR-Mg"))

    parts.append(mpp.render_rdkit_mol_svg(mol_smiles, 48, 36, 285, 130, uid="r1mol", mono_color="#7B1FA2"))
    parts.append(f'  <text x="190" y="182" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">{_esc(mol_name)}</text>')
    # Bold '+' sign
    parts.append('  <path d="M 374 102 L 398 102 M 386 90 L 386 114" stroke="#B45309" stroke-width="5.2" stroke-linecap="round"/>')
    parts.append(_load_inline_icon("mg_ions", 482, 98, 92, icon_dir=icon_dir, uid="r1mg", used_icons=used_icons))
    parts.append(f'  <text x="482" y="164" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">{_esc(ion_name)}</text>')
    # Reaction arrow: 50°C / Self-assembly
    parts.append(_draw_biochem_edge((548, 102), (795, 102), color=arrow_c, lw=4.2, label="50°C", label_offset=(0, -18), label_bg=False))
    parts.append(f'  <text x="672" y="128" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">Self-assembly</text>')

    parts.append(_load_inline_icon("nanoparticle_sphere", 890, 102, 138, icon_dir=icon_dir, uid="r1np", used_icons=used_icons))
    parts.append(f'  <text x="890" y="188" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14.5" font-weight="bold" fill="{label_c}">{_esc(np_name)}</text>')

    # Coordination inset box on top-right
    parts.append(
        '  <polygon points="942,92 992,42 992,162" fill="#FDEBD0" fill-opacity="0.55"/>'
        '  <rect x="992" y="38" width="430" height="128" rx="10" fill="#FFFDFB" stroke="#9C4221" stroke-width="1.8" stroke-dasharray="6 4"/>'
    )
    # Crisp vector metal-catechol coordination diagram inside inset
    parts.append(
        '  <g transform="translate(1022,52)">'
        '    <polygon points="56,22 86,22 101,48 86,74 56,74 41,48" fill="none" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <circle cx="71" cy="48" r="15" fill="none" stroke="#7B1FA2" stroke-width="1.6" stroke-dasharray="4 2"/>'
        '    <line x1="18" y1="48" x2="41" y2="48" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <text x="13" y="53" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">R</text>'
        '    <line x1="86" y1="22" x2="112" y2="22" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <line x1="86" y1="74" x2="112" y2="74" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <text x="122" y="27" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">O</text>'
        '    <text x="122" y="79" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">O</text>'
        '    <line x1="132" y1="26" x2="168" y2="44" stroke="#7B1FA2" stroke-width="2.0" stroke-dasharray="4 3"/>'
        '    <line x1="132" y1="72" x2="168" y2="54" stroke="#7B1FA2" stroke-width="2.0" stroke-dasharray="4 3"/>'
        '    <text x="188" y="54" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#B45309">Mg²⁺</text>'
        '    <line x1="208" y1="44" x2="244" y2="26" stroke="#7B1FA2" stroke-width="2.0" stroke-dasharray="4 3"/>'
        '    <line x1="208" y1="54" x2="244" y2="72" stroke="#7B1FA2" stroke-width="2.0" stroke-dasharray="4 3"/>'
        '    <text x="254" y="27" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">O</text>'
        '    <text x="254" y="79" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">O</text>'
        '    <line x1="264" y1="22" x2="290" y2="22" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <line x1="264" y1="74" x2="290" y2="74" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <polygon points="290,22 320,22 335,48 320,74 290,74 275,48" fill="none" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <circle cx="305" cy="48" r="15" fill="none" stroke="#7B1FA2" stroke-width="1.6" stroke-dasharray="4 2"/>'
        '    <line x1="335" y1="48" x2="360" y2="48" stroke="#7B1FA2" stroke-width="2.4"/>'
        '    <text x="368" y="53" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7B1FA2">R</text>'
        '  </g>'
    )

    # Curved branch from Row 1 arrow down to Row 2 PEI-coated nanospheres
    parts.append(
        f'  <path d="M 810 132 L 622 132 L 622 212" fill="none" stroke="{arrow_c}" stroke-width="3.8" stroke-linejoin="round"/>'
        f'  <polygon points="622,224 614,209 630,209" fill="{arrow_c}"/>'
        f'  <text x="688" y="156" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">PEI</text>'
        '  <path d="M 656 168 Q 672 162, 688 168 T 720 168 M 656 177 Q 672 171, 688 177 T 720 177" fill="none" stroke="#D97706" stroke-width="1.8"/>'
    )

    # ---------------- ROW 2: Blood Sampling -> NK Cells + PEI-NP -> Incubation -> OR-Mg@NK + 8-Arm PEG ----------------
    parts.append(_load_inline_icon("blood_sampling_arm", 142, 286, 126, icon_dir=icon_dir, uid="r2bld", used_icons=used_icons))
    parts.append(f'  <text x="142" y="366" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">Blood Sampling</text>')
    parts.append(_draw_biochem_edge((226, 286), (344, 286), color=arrow_c, lw=4.0))

    parts.append(_load_inline_icon("nk_cell", 422, 286, 114, icon_dir=icon_dir, uid="r2nk", used_icons=used_icons))
    parts.append(f'  <text x="422" y="366" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">NK Cells</text>')
    parts.append('  <path d="M 502 286 L 526 286 M 514 274 L 514 298" stroke="#B45309" stroke-width="5.2" stroke-linecap="round"/>')

    # Trio of PEI-coated nanospheres
    for k, (nx, ny) in enumerate([(598, 258), (648, 286), (608, 318)]):
        parts.append(_load_inline_icon("nanoparticle_sphere", nx, ny, 52, icon_dir=icon_dir, uid=f"r2np{k}", used_icons=used_icons))

    parts.append(_draw_biochem_edge((696, 286), (866, 286), color=arrow_c, lw=4.0, label="Incubation", label_offset=(0, -18), label_bg=False))
    parts.append(_load_inline_icon("cell_decorated_np", 958, 282, 134, icon_dir=icon_dir, uid="r2ornk", used_icons=used_icons))
    parts.append(f'  <text x="958" y="366" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14.5" font-weight="bold" fill="{label_c}">{_esc(str(spec.get("cell_np_label", "OR-Mg@NK")))}</text>')

    parts.append(_load_inline_icon("peg_8arm", 1315, 276, 132, icon_dir=icon_dir, uid="r2peg", used_icons=used_icons))
    parts.append(f'  <text x="1315" y="362" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">8-Arm PEG-NH₂</text>')

    # ---------------- ROW 3: HA -> OH -> OHM -> OR-Mg@NK@Gel + Schiff-Base Network Zoom ----------------
    def _poly_ribbon(cx: float, cy: float, tag_txt: str, mod_hooks: int = 0) -> str:
        s = [
            f'  <path d="M {cx-68} {cy} C {cx-36} {cy-18}, {cx+36} {cy+18}, {cx+68} {cy}" fill="none" stroke="url(#polyStrand)" stroke-width="8.5" stroke-linecap="round"/>',
            f'  <text x="{cx}" y="{cy+38}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="{label_c}">{_esc(tag_txt)}</text>',
        ]
        if mod_hooks >= 1:
            s.append(f'  <path d="M {cx-20} {cy-3} L {cx-20} {cy+18} M {cx+24} {cy+4} L {cx+24} {cy+22}" stroke="#8E24AA" stroke-width="3.2" stroke-linecap="round"/>')
        if mod_hooks >= 2:
            s.append(f'  <path d="M {cx+8} {cy} L {cx+8} {cy-22} M {cx+1} {cy-22} L {cx+15} {cy-22}" stroke="#5E35B1" stroke-width="3.4" stroke-linecap="round"/>')
        return "\n".join(s)

    parts.append(_poly_ribbon(130, 452, "HA", mod_hooks=0))
    parts.append(_draw_biochem_edge((220, 452), (378, 452), color=arrow_c, lw=3.8, label="NaIO₄", label_offset=(0, -18), label_bg=False))
    parts.append(_poly_ribbon(472, 452, "OH", mod_hooks=1))
    parts.append(_draw_biochem_edge((562, 452), (722, 452), color=arrow_c, lw=3.8, label="MA", label_offset=(0, -18), label_bg=False))
    parts.append(_poly_ribbon(818, 452, "OHM", mod_hooks=2))
    parts.append(_draw_biochem_edge((912, 452), (1082, 452), color=arrow_c, lw=4.0))

    # Converging arrows from OR-Mg@NK and 8-Arm PEG-NH2 into Hydrogel Droplet
    parts.append(
        f'  <path d="M 1038 308 L 1126 308 L 1126 376" fill="none" stroke="{arrow_c}" stroke-width="3.8" stroke-linejoin="round"/>'
        f'  <polygon points="1126,388 1118,373 1134,373" fill="{arrow_c}"/>'
        f'  <path d="M 1236 308 L 1154 308 L 1154 376" fill="none" stroke="{arrow_c}" stroke-width="3.8" stroke-linejoin="round"/>'
        f'  <polygon points="1154,388 1146,373 1162,373" fill="{arrow_c}"/>'
    )

    parts.append(_load_inline_icon("hydrogel_droplet", 1142, 448, 128, icon_dir=icon_dir, uid="r3gel", used_icons=used_icons))
    parts.append(f'  <text x="1142" y="528" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14.5" font-weight="bold" fill="{label_c}">{_esc(str(spec.get("gel_label", "OR-Mg@NK@Gel")))}</text>')

    # Hydrogel network zoom circle + Schiff base formula box on far right
    parts.append('  <polygon points="1178,452 1265,404 1265,498" fill="#F5CBA7" fill-opacity="0.55"/>')
    parts.append(_load_inline_icon("hydrogel_network_zoom", 1338, 452, 146, icon_dir=icon_dir, uid="r3net", used_icons=used_icons))
    parts.append(
        '  <line x1="1312" y1="518" x2="1272" y2="562" stroke="#9C4221" stroke-width="1.6" stroke-dasharray="4 3"/>'
        '  <line x1="1364" y1="518" x2="1406" y2="562" stroke="#9C4221" stroke-width="1.6" stroke-dasharray="4 3"/>'
        '  <rect x="1248" y="562" width="184" height="58" rx="8" fill="#FFFDFB" stroke="#9C4221" stroke-width="1.6" stroke-dasharray="5 3"/>'
        '  <text x="1340" y="592" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1E3A8A">R₁—N=CH—R₂</text>'
        f'  <text x="1340" y="640" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">Schiff base</text>'
    )

    # ---------------- ROW 4: Right-to-Left In Vivo Injection -> Phototherapy (BL) + 3D Gel Scaffold ----------------
    parts.append(
        f'  <path d="M 1142 540 L 1142 612 L 1018 612" fill="none" stroke="{arrow_c}" stroke-width="4.0" stroke-linejoin="round"/>'
        f'  <polygon points="1004,612 1020,604 1020,620" fill="{arrow_c}"/>'
    )
    parts.append(_load_inline_icon("nude_mouse_keloid", 872, 616, 175, w=195, h=125, icon_dir=icon_dir, uid="r4m1", used_icons=used_icons))
    parts.append(_load_inline_icon("syringe", 928, 558, 86, icon_dir=icon_dir, uid="r4syr", used_icons=used_icons))
    parts.append(
        '  <circle cx="752" cy="548" r="40" fill="#E1F5FE" stroke="#0288D1" stroke-width="1.8"/>'
        + _load_inline_icon("hydrogel_droplet", 740, 548, 42, icon_dir=icon_dir, uid="r4d1", used_icons=used_icons)
        + _load_inline_icon("hydrogel_droplet", 766, 554, 36, icon_dir=icon_dir, uid="r4d2", used_icons=used_icons)
        + '  <polygon points="790,560 854,598 784,574" fill="#B3E5FC" fill-opacity="0.65"/>'
    )
    parts.append(
        f'  <text x="985" y="576" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">Lesion-side</text>'
        f'  <text x="985" y="594" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">Injection</text>'
        f'  <text x="872" y="684" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="{label_c}">{_esc(str(spec.get("animal_label", "Xenograft / Keloid Mouse Model")))}</text>'
    )

    parts.append(_draw_biochem_edge((756, 616), (624, 616), color=arrow_c, lw=4.0))
    parts.append(_load_inline_icon("nude_mouse_keloid", 495, 616, 175, w=195, h=125, icon_dir=icon_dir, uid="r4m2", used_icons=used_icons))
    parts.append(_load_inline_icon("light_probe_bl", 515, 566, 125, icon_dir=icon_dir, uid="r4bl", used_icons=used_icons))
    parts.append(f'  <text x="512" y="528" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1E3A8A">BL</text>')

    # Left-side 3D crosslinked hydrogel block + polymer chain repeat unit
    parts.append('  <polygon points="452,608 356,568 356,642" fill="#F5CBA7" fill-opacity="0.55"/>')
    parts.append(_load_inline_icon("hydrogel_cube_3d", 282, 602, 148, icon_dir=icon_dir, uid="r4cube", used_icons=used_icons))
    parts.append(
        '  <rect x="38" y="562" width="166" height="82" rx="8" fill="#FFFDFB" stroke="#9C4221" stroke-width="1.6" stroke-dasharray="5 3"/>'
        '  <text x="121" y="598" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#1E3A8A">-[CH₂—CH(R₁)]ₓ-</text>'
        '  <text x="121" y="624" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#475569">Photo-crosslinked</text>'
        '  <rect x="206" y="672" width="166" height="46" rx="8" fill="#FFFDFB" stroke="#9C4221" stroke-width="1.6" stroke-dasharray="5 3"/>'
        '  <text x="289" y="700" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#1E3A8A">R₁—N=CH—R₂</text>'
    )

    # ---------------- DASHED ZOOM-IN CALLOUT CONE -> LOWER MICROENVIRONMENT ARENA ----------------
    parts.append(
        '  <polygon points="478,626 502,626 785,768 395,768" fill="url(#zoomCone)"/>'
        '  <line x1="478" y1="626" x2="395" y2="768" stroke="#9B2C2C" stroke-width="2.2" stroke-dasharray="6 4"/>'
        '  <line x1="502" y1="626" x2="785" y2="768" stroke="#9B2C2C" stroke-width="2.2" stroke-dasharray="6 4"/>'
    )

    # Main Lower Arena Outer Container
    parts.append(
        '  <rect x="34" y="768" width="1412" height="580" rx="18" fill="#FFF5F5" stroke="#9B2C2C" stroke-width="2.6" stroke-dasharray="6 4"/>'
    )

    # Curved Fibroblast Cell Cytoplasm Fill + Organic Curved Double Phospholipid Bilayer
    parts.append(
        '  <path d="M 655 1346 Q 635 865, 1236 772 L 1236 1346 Z" fill="url(#cytoWarm)"/>'
    )
    parts.append(
        _draw_curved_phospholipid_bilayer(
            p0=(655.0, 1342.0),
            pc=(635.0, 865.0),
            p1=(1230.0, 776.0),
            n_lipids=44,
            skip_t_ranges=[(0.48, 0.57)],  # Clean transmembrane receptor gap for TGF-βR!
        )
    )

    # Acidic Extracellular / Immune Niche Blob (Left-Center)
    parts.append(
        '  <path d="M 255 965 C 245 845, 385 805, 495 825 C 605 845, 645 935, 632 1065 '
        'C 620 1195, 555 1315, 425 1318 C 295 1320, 235 1215, 255 1095 C 265 1035, 260 1005, 255 965 Z" '
        'fill="url(#acidNiche)" stroke="#E53E3E" stroke-width="1.6" stroke-opacity="0.45"/>'
    )

    # Sub-zone 1 (Far Left): M2 -> M1 Macrophage Polarization
    parts.append(
        '  <text x="118" y="802" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">Modulating</text>'
        '  <text x="118" y="821" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">macrophage</text>'
        '  <text x="118" y="840" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">phenotype</text>'
    )
    parts.append(_load_inline_icon("macrophage", 118, 922, 92, icon_dir=icon_dir, uid="m2mac", used_icons=used_icons))
    parts.append('  <text x="72" y="886" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">M2</text>')
    parts.append(_draw_biochem_edge((118, 976), (118, 1084), color="#B91C1C", lw=3.2))
    parts.append(_load_inline_icon("dendritic_cell", 118, 1146, 98, icon_dir=icon_dir, uid="m1mac", used_icons=used_icons))
    parts.append('  <text x="70" y="1108" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#6B21A8">M1</text>')
    parts.append(
        '  <text x="82" y="1248" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#9B2C2C">TNF-α ↑</text>'
        '  <text x="82" y="1268" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#9B2C2C">IL-6 ↑</text>'
        '  <text x="164" y="1248" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#1E40AF">IL-10 ↓</text>'
        '  <text x="164" y="1268" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#1E40AF">TGF-β1 ↓</text>'
    )

    # Acidic Niche NK Activation & OR/Mg2+ Release
    parts.append(_load_inline_icon("cell_decorated_np", 336, 905, 84, icon_dir=icon_dir, uid="nichenk1", used_icons=used_icons))
    parts.append(_load_inline_icon("nanoparticle_sphere", 516, 916, 62, icon_dir=icon_dir, uid="nichenp", used_icons=used_icons))
    parts.append(_load_inline_icon("nk_cell", 328, 1046, 78, icon_dir=icon_dir, uid="nichenk2", used_icons=used_icons))
    parts.append(_load_inline_icon("tumor_cell", 582, 1084, 72, icon_dir=icon_dir, uid="nichekf", used_icons=used_icons))
    parts.append(
        '  <text x="442" y="908" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1E3A8A">pH ↓</text>'
        '  <text x="582" y="924" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">Release</text>'
        '  <text x="538" y="1032" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">Mg²⁺</text>'
        '  <text x="586" y="1002" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">OR</text>'
        '  <text x="328" y="1116" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">Activated</text>'
        '  <text x="328" y="1134" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">NK Cells</text>'
        '  <text x="328" y="1216" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#7F1D1D">Granzyme B</text>'
        '  <text x="328" y="1233" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#7F1D1D">Perforin / IFN-γ</text>'
        '  <rect x="396" y="1138" width="84" height="44" rx="6" fill="#FFFDFB" stroke="#B91C1C" stroke-width="1.5"/>'
        '  <text x="438" y="1157" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#9B2C2C">CXCR4</text>'
        '  <text x="438" y="1174" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#9B2C2C">CCR4</text>'
        '  <rect x="516" y="1144" width="86" height="32" rx="6" fill="#FFFDFB" stroke="#B91C1C" stroke-width="1.5"/>'
        '  <text x="559" y="1165" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#9B2C2C">Tropism</text>'
        '  <rect x="468" y="1224" width="112" height="46" rx="6" fill="#FFFDFB" stroke="#B91C1C" stroke-width="1.6"/>'
        '  <text x="524" y="1244" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#9B2C2C">Killing</text>'
        '  <text x="524" y="1262" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#9B2C2C">Target Cells</text>'
    )
    parts.append(_draw_biochem_edge((384, 882), (474, 892), curve=-18, color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((528, 956), (546, 1012), curve=14, color="#B91C1C", lw=2.4, kind="translocate"))
    parts.append(_draw_biochem_edge((328, 954), (328, 998), color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((328, 1144), (328, 1196), color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((388, 1236), (464, 1246), color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((172, 1146), (284, 1094), curve=-18, color="#B91C1C", lw=2.4))

    # Sub-zone 2 (Center-Right): Curved Fibroblast Intracellular Signaling + 3D Mitochondrion + 3D Nucleus
    # Transmembrane TGF-beta1 receptor rotated perpendicular to the curved membrane gap (~ 812, 922)
    parts.append(
        f'  <g transform="rotate(-40 812 922)">\n'
        f'{_load_inline_icon("receptor_gpcr", 812, 922, 68, icon_dir=icon_dir, uid="tgfbr", used_icons=used_icons)}\n'
        f'  </g>'
    )
    parts.append('  <text x="748" y="896" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#9B2C2C">TGF-β1</text>')

    # Smad2 / Smad3 phosphorylated cascade
    for sy, slbl, sx in [(968, "Smad2", 928), (1022, "Smad3", 958)]:
        parts.append(
            f'  <rect x="{sx-44}" y="{sy-18}" width="88" height="34" rx="10" fill="#BBF7D0" stroke="#16A34A" stroke-width="1.8" filter="url(#softShadow)"/>'
            f'  <text x="{sx}" y="{sy+4}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#14532D">{slbl}</text>'
            f'  <circle cx="{sx-42}" cy="{sy-18}" r="10" fill="#FEF08A" stroke="#CA8A04" stroke-width="1.4"/>'
            f'  <text x="{sx-42}" y="{sy-14}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="bold" fill="#854D0E">P</text>'
        )
    parts.append(_draw_biochem_edge((842, 936), (882, 962), color="#B91C1C", lw=2.6))

    # 3D Nucleus + Chromatin Transcription Blockade
    parts.append(_load_inline_icon("nucleus", 1118, 1042, 168, icon_dir=icon_dir, uid="kfnuc", used_icons=used_icons))
    parts.append(
        '  <rect x="1052" y="998" width="132" height="84" rx="12" fill="#FFFDFB" fill-opacity="0.88" stroke="#9A3412" stroke-width="1.2"/>'
        '  <text x="1118" y="1016" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#7C2D12">α-SMA / Collagen I</text>'
        '  <text x="1118" y="1033" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#7C2D12">Collagen III</text>'
        '  <text x="1118" y="1050" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#7C2D12">Fibronectin</text>'
    )
    parts.append(_load_inline_icon("dna_helix", 1118, 1068, 92, w=108, h=24, icon_dir=icon_dir, uid="kfdna", used_icons=used_icons))
    parts.append(_draw_biochem_edge((1004, 1026), (1048, 1036), color="#B91C1C", lw=2.6))
    # Extracellular ECM suppression readout above nucleus
    parts.append(
        '  <text x="1118" y="846" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#9B2C2C">α-SMA / Collagen I</text>'
        '  <text x="1118" y="863" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#9B2C2C">Collagen III / FN1 ↓</text>'
    )
    parts.append(_draw_biochem_edge((1118, 988), (1118, 882), kind="inhibit", color="#B91C1C", lw=2.8))

    # 3D Cut-Away Mitochondrion + Bcl2 / Bax / ΔΨm / Caspase-3 / ROS / Apoptosis
    parts.append(_load_inline_icon("mitochondrion", 872, 1185, 225, w=235, h=148, icon_dir=icon_dir, uid="kfmito", used_icons=used_icons))
    for bx, by, blbl, bfill, bstr in [
        (802, 1094, "Bcl2", "#FFFDFB", "#B91C1C"),
        (802, 1172, "Bax", "#FFFDFB", "#B91C1C"),
        (916, 1172, "ΔΨm ↓", "#FFFDFB", "#B91C1C"),
        (1106, 1172, "Caspase 3", "#DBEAFE", "#1D4ED8"),
        (938, 1292, "ROS", "#FEE2E2", "#DC2626"),
        (1118, 1292, "Apoptosis", "#FECACA", "#991B1B"),
    ]:
        bw = 104 if len(blbl) > 6 else 74
        parts.append(
            f'  <rect x="{bx-bw/2:.1f}" y="{by-17}" width="{bw}" height="34" rx="7" fill="{bfill}" stroke="{bstr}" stroke-width="1.7" filter="url(#softShadow)"/>'
            f'  <text x="{bx}" y="{by+5}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#7F1D1D">{_esc(blbl)}</text>'
        )
    parts.append(_draw_biochem_edge((626, 1084), (762, 1094), kind="inhibit", curve=-10, color="#B91C1C", lw=2.8, label="Mg²⁺ / OR", label_offset=(-46, -16), label_bg=True))
    parts.append(_draw_biochem_edge((802, 1114), (802, 1152), color="#B91C1C", lw=2.5))
    parts.append(_draw_biochem_edge((842, 1172), (876, 1172), kind="inhibit", color="#B91C1C", lw=2.5))
    parts.append(_draw_biochem_edge((956, 1172), (1050, 1172), color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((916, 1204), (934, 1272), color="#B91C1C", lw=2.5))
    parts.append(_draw_biochem_edge((978, 1292), (1062, 1292), color="#B91C1C", lw=2.6))
    parts.append(_draw_biochem_edge((1112, 1192), (1116, 1272), color="#B91C1C", lw=2.6))
    parts.append('  <text x="795" y="1308" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7C2D12">KFs Cells</text>')

    # Sub-zone 3 (Far Right): Vascular Regression
    parts.append(
        '  <line x1="1238" y1="774" x2="1238" y2="1344" stroke="#9B2C2C" stroke-width="2.2" stroke-dasharray="6 4"/>'
        '  <text x="1342" y="810" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">Reduce</text>'
        '  <text x="1342" y="830" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#9B2C2C">blood vessels</text>'
    )
    parts.append(_load_inline_icon("angiogenesis", 1344, 945, 148, icon_dir=icon_dir, uid="vess1", used_icons=used_icons))
    parts.append(_draw_biochem_edge((1344, 1034), (1344, 1142), kind="inhibit", color="#B91C1C", lw=3.2))
    parts.append(_load_inline_icon("vessel_endothelium", 1356, 1236, 136, icon_dir=icon_dir, uid="vess2", used_icons=used_icons))
    parts.append(
        '  <rect x="1252" y="1272" width="76" height="34" rx="6" fill="#FFFDFB" stroke="#9B2C2C" stroke-width="1.6"/>'
        '  <text x="1290" y="1294" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#9B2C2C">CD31 ↓</text>'
    )

    parts.append("</svg>\n")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_p = out_prefix.with_suffix(".svg")
    pdf_p = out_prefix.with_suffix(".pdf")
    png_p = out_prefix.with_suffix(".png")
    svg_p.write_text("\n".join(parts), encoding="utf-8")
    _convert_svg_outputs(svg_p, pdf_p, png_p, zoom=2.0)
    return {
        "mode": "zoom_callout_mechanism",
        "svg": str(svg_p),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "used_icon_count": len(used_icons),
        "legend_attribution_note": _build_attribution_summary(used_icons, icon_dir),
    }


# ===========================================================================
# MODE 2: `multiomics_atlas` (Ref 2 Genre — Dashed Modular Multi-Omics + Mini-Plots)
# ===========================================================================

def render_multiomics_atlas(
    spec: Dict[str, object],
    out_prefix: pathlib.Path,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
) -> Dict[str, object]:
    """Render a high-density dashed modular Multi-Omics + Spatial + 3D + Validation Panorama."""
    W = 1480
    rows: List[List[Dict[str, object]]] = list(spec.get("rows", []))  # type: ignore[arg-type]
    margin_x = 28.0
    gap_x = 24.0
    row_gap_y = 26.0
    cur_y = 32.0
    if spec.get("title"):
        cur_y = 58.0

    # Precompute total height
    row_heights = [float(r[0].get("row_h", 218.0)) if r else 210.0 for r in rows]
    H = int(cur_y + sum(row_heights) + max(0, len(rows) - 1) * row_gap_y + 28.0)

    used_icons: Set[str] = set()
    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by bio_schematic_composer.py v2.0 | Mode: multiomics_atlas | Zero Watermark -->',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        """  <defs>
    <filter id="hdrShadow" x="-5%" y="-8%" width="110%" height="124%">
      <feDropShadow dx="0" dy="1.8" stdDeviation="1.8" flood-color="#0F172A" flood-opacity="0.14"/>
    </filter>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]
    if spec.get("title"):
        parts.append(
            f'  <text x="{W/2:.1f}" y="34" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="19" font-weight="bold" fill="#0F172A">{_esc(str(spec["title"]))}</text>'
        )

    y_top = cur_y
    for r_i, row_mods in enumerate(rows):
        rh = row_heights[r_i]
        weights = [float(m.get("width_weight", 1.0)) for m in row_mods]
        w_sum = max(1e-3, sum(weights))
        avail_w = W - 2 * margin_x - max(0, len(row_mods) - 1) * gap_x

        x_cur = margin_x
        for m_i, mod in enumerate(row_mods):
            mw = avail_w * (weights[m_i] / w_sum)
            mtitle = str(mod.get("header", f"Module {r_i+1}.{m_i+1}"))
            hdr_color = str(mod.get("header_color", "#143D66"))

            # Dashed outer module container (Ref 2 signature aesthetic!)
            parts.append(
                f'  <rect x="{x_cur:.1f}" y="{y_top + 12:.1f}" width="{mw:.1f}" height="{rh - 12:.1f}" rx="18" '
                f'fill="#FFFFFF" stroke="#334155" stroke-width="1.5" stroke-dasharray="4.5 3.2"/>'
            )
            # Overlapping Deep-Navy Pill Header Badge
            pill_w = min(mw - 32.0, max(185.0, len(mtitle) * 9.6 + 34.0))
            parts.append(
                f'  <rect x="{x_cur + 16:.1f}" y="{y_top:.1f}" width="{pill_w:.1f}" height="28" rx="7" fill="{hdr_color}" filter="url(#hdrShadow)"/>'
                f'  <text x="{x_cur + 16 + pill_w/2:.1f}" y="{y_top + 19.2:.1f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="14.2" font-weight="bold" fill="#FFFFFF">{_esc(mtitle)}</text>'
            )

            items: List[Dict[str, object]] = list(mod.get("items", []))  # type: ignore[arg-type]
            if items:
                item_weights = [float(it.get("w_weight", 1.0)) for it in items]
                iw_sum = max(1e-3, sum(item_weights))
                pad_in = 16.0
                arrow_gap = 20.0
                n_arrows = sum(1 for idx_it, it in enumerate(items[:-1]) if it.get("arrow_after", False))
                inner_w = mw - 2 * pad_in - n_arrows * arrow_gap - max(0, len(items) - 1 - n_arrows) * 10.0
                ix = x_cur + pad_in
                iy_body = y_top + 36.0
                ih_body = rh - 64.0

                for it_i, it in enumerate(items):
                    iw = inner_w * (item_weights[it_i] / iw_sum)
                    itype = str(it.get("type", "mini_plot"))
                    uid = f"r{r_i}m{m_i}i{it_i}"

                    if itype == "icon":
                        ic_name = str(it.get("icon", "stomach"))
                        ic_sz = min(iw * 0.88, ih_body * 0.86)
                        parts.append(
                            _load_inline_icon(
                                ic_name,
                                ix + iw / 2.0,
                                iy_body + ih_body * 0.48,
                                ic_sz,
                                w=iw * 0.90,
                                h=ih_body * 0.86,
                                icon_dir=icon_dir,
                                uid=uid,
                                used_icons=used_icons,
                            )
                        )
                    elif itype == "icon_pair":
                        ic_a = str(it.get("icon_a", "stomach"))
                        ic_b = str(it.get("icon_b", "stomach_tumor"))
                        sub_w = (iw - 22.0) / 2.0
                        parts.append(_load_inline_icon(ic_a, ix + sub_w * 0.5, iy_body + ih_body * 0.48, sub_w, w=sub_w, h=ih_body * 0.84, icon_dir=icon_dir, uid=uid + "a", used_icons=used_icons))
                        parts.append(_draw_biochem_edge((ix + sub_w + 1, iy_body + ih_body * 0.48), (ix + sub_w + 21, iy_body + ih_body * 0.48), color="#C0392B", lw=2.2))
                        parts.append(_load_inline_icon(ic_b, ix + sub_w * 1.5 + 22.0, iy_body + ih_body * 0.48, sub_w, w=sub_w, h=ih_body * 0.84, icon_dir=icon_dir, uid=uid + "b", used_icons=used_icons))
                    elif itype == "cell_line_stack":
                        lines_clean = list(it.get("lines", ["AGS", "HGC-27", "MKN-45", "GES-1"]))  # type: ignore[arg-type]
                        step_h = ih_body / max(1, len(lines_clean))
                        for ci, cl_name in enumerate(lines_clean):
                            cy_c = iy_body + (ci + 0.5) * step_h
                            ic_c = "tumor_cell" if ci % 2 == 0 else "fibroblast"
                            parts.append(_load_inline_icon(ic_c, ix + 24, cy_c, min(28.0, step_h * 0.85), icon_dir=icon_dir, uid=f"{uid}c{ci}", used_icons=used_icons))
                            parts.append(f'  <text x="{ix + 46:.1f}" y="{cy_c + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#1E293B">{_esc(str(cl_name))}</text>')
                    elif itype == "rdkit_mol":
                        smi = str(it.get("smiles", "CC(=O)Oc1ccccc1C(=O)O"))
                        parts.append(mpp.render_rdkit_mol_svg(smi, ix + 4, iy_body + 4, iw - 8, ih_body - 8, uid=uid))
                    else:
                        pkind = str(it.get("kind", "volcano"))
                        parts.append(mpp.render_mini_plot_svg(pkind, ix, iy_body, iw, ih_body, uid=uid, params=it.get("params")))  # type: ignore[arg-type]

                    cap = str(it.get("caption", ""))
                    if cap:
                        cap_lines = cap.split("\n")
                        for cli, cln in enumerate(cap_lines[:2]):
                            parts.append(
                                f'  <text x="{ix + iw/2:.1f}" y="{y_top + rh - 11.0 - (len(cap_lines)-1-cli)*11.5:.1f}" '
                                f'text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="bold" fill="#1E293B">{_esc(cln)}</text>'
                            )

                    if it_i < len(items) - 1 and it.get("arrow_after", False):
                        ay = iy_body + ih_body * 0.48
                        parts.append(_draw_biochem_edge((ix + iw + 2.0, ay), (ix + iw + arrow_gap - 2.0, ay), color="#1E293B", lw=2.0))
                        ix += iw + arrow_gap
                    else:
                        ix += iw + 10.0

            x_cur += mw + gap_x
        y_top += rh + row_gap_y

    parts.append("</svg>\n")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_p = out_prefix.with_suffix(".svg")
    pdf_p = out_prefix.with_suffix(".pdf")
    png_p = out_prefix.with_suffix(".png")
    svg_p.write_text("\n".join(parts), encoding="utf-8")
    _convert_svg_outputs(svg_p, pdf_p, png_p, zoom=2.0)
    return {
        "mode": "multiomics_atlas",
        "svg": str(svg_p),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "used_icon_count": len(used_icons),
        "legend_attribution_note": _build_attribution_summary(used_icons, icon_dir),
    }


# ===========================================================================
# MODE 3: `algorithm_framework` (Ref 3 Genre — Panel A Clinical + Panel B ①–⑥ Math/Matrix)
# ===========================================================================

def render_algorithm_framework(
    spec: Dict[str, object],
    out_prefix: pathlib.Path,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
) -> Dict[str, object]:
    """Render a methodological / modeling framework schematic (`Panel A` + `Panel B ①–⑥`)."""
    W, H = 1480, 1500
    used_icons: Set[str] = set()
    model_name = str(spec.get("model_name", "Net-Cox"))
    disease_name = str(spec.get("disease_label", "Breast cancer"))
    disc_label = str(spec.get("discovery_cohort", "TCGA (n = 1,080)"))
    val_label_1 = str(spec.get("validation_cohort_1", "GEO (n = 1,602)"))
    val_label_2 = str(spec.get("validation_cohort_2", "10x scRNA (n = 4,992)"))

    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by bio_schematic_composer.py v2.0 | Mode: algorithm_framework | Zero Watermark -->',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        """  <defs>
    <filter id="cardDrop" x="-4%" y="-4%" width="108%" height="110%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
    <linearGradient id="softArrow" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#E2E8F0"/>
      <stop offset="100%" stop-color="#94A3B8"/>
    </linearGradient>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        # ---------------- PANEL A: Top Translational & Multi-Cohort Modeling Banner ----------------
        '  <text x="28" y="42" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#0F172A">A</text>',
    ]

    # Left: Staging progression (T1..T4) + Patient Biopsy
    stage_icons = [("breast_stage_1", "T1"), ("breast_stage_2", "T2"), ("breast_stage_3", "T3"), ("breast_stage_3", "T4")]
    for si, (sic, stxt) in enumerate(stage_icons):
        sx = 92 + si * 66
        parts.append(_load_inline_icon(sic, sx, 84, 58, icon_dir=icon_dir, uid=f"pa_st{si}", used_icons=used_icons))
        parts.append(f'  <text x="{sx}" y="128" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">{stxt}</text>')
    parts.append('  <text x="190" y="150" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#1E293B">Pathology stage</text>')

    parts.append(_load_inline_icon("patient_clinical", 112, 238, 92, icon_dir=icon_dir, uid="pa_pat", used_icons=used_icons))
    parts.append(_load_inline_icon("tumor_mass", 232, 224, 56, icon_dir=icon_dir, uid="pa_tum", used_icons=used_icons))
    parts.append(_draw_biochem_edge((162, 226), (200, 226), color="#991B1B", lw=2.2))
    parts.append(f'  <text x="172" y="306" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#B45309">{_esc(disease_name)}</text>')

    # Discovery & Validation Cohort Cards + Train/Test DB Stacks
    parts.append(
        '  <rect x="334" y="68" width="136" height="82" rx="10" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.5"/>'
        '  <text x="402" y="90" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0F172A">Discovery</text>'
        f'  <text x="402" y="114" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#1D4ED8">{_esc(disc_label)}</text>'
        '  <text x="402" y="136" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="#475569">Bulk RNA-seq</text>'
        '  <rect x="334" y="172" width="136" height="118" rx="10" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.5"/>'
        '  <text x="402" y="194" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0F172A">Validation</text>'
        f'  <text x="402" y="222" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.8" font-weight="bold" fill="#0F766E">{_esc(val_label_1)}</text>'
        f'  <text x="402" y="252" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.8" font-weight="bold" fill="#7C3AED">{_esc(val_label_2)}</text>'
        '  <text x="402" y="276" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.2" fill="#475569">External Independent</text>'
    )
    parts.append(_draw_biochem_edge((272, 224), (328, 224), color="#334155", lw=2.2))

    # Train / Test DB Cylinders -> Model Engine -> Network & Risk Gauges -> Radar -> Clinical Translation
    parts.append(_load_inline_icon("omics_db_cylinder", 536, 98, 56, icon_dir=icon_dir, uid="pa_db1", used_icons=used_icons))
    parts.append('  <text x="536" y="140" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">Train</text>')
    parts.append(_load_inline_icon("omics_db_cylinder", 536, 192, 56, icon_dir=icon_dir, uid="pa_db2", used_icons=used_icons))
    parts.append('  <text x="536" y="234" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">Test</text>')
    parts.append(_draw_biochem_edge((474, 108), (504, 108), color="#334155", lw=2.0))
    parts.append(_draw_biochem_edge((474, 198), (504, 198), color="#334155", lw=2.0))

    # Model Engine Badge + Prognostic Network + Risk Gauges
    parts.append(
        '  <rect x="598" y="96" width="98" height="44" rx="22" fill="#EDE9FE" stroke="#6D28D9" stroke-width="2.0"/>'
        f'  <text x="647" y="123" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#5B21B6">{_esc(model_name)}</text>'
    )
    parts.append(_draw_biochem_edge((566, 118), (594, 118), color="#334155", lw=2.2))
    parts.append('  <text x="815" y="64" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#991B1B">Prognostic biomarkers</text>')
    parts.append(mpp.render_mini_plot_svg("ppi_hub_network", 726, 72, 178, 122, uid="pa_net"))
    parts.append(_draw_biochem_edge((700, 118), (732, 118), color="#334155", lw=2.2))
    parts.append(_draw_biochem_edge((815, 190), (815, 224), color="#334155", lw=2.2, label="Core module", label_offset=(46, 0), label_bg=False))
    parts.append(_load_inline_icon("risk_gauge_pair", 815, 258, 118, w=142, h=76, icon_dir=icon_dir, uid="pa_gauge", used_icons=used_icons))
    parts.append('  <text x="815" y="308" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0369A1">Prognostic risk score</text>')

    # Polar Radar Comparison
    parts.append(mpp.render_mini_plot_svg("radar_compare", 938, 52, 260, 256, uid="pa_radar", params={"model_a": model_name}))
    parts.append(_draw_biochem_edge((898, 165), (928, 165), color="#334155", lw=2.2))

    # Right: Downstream Pathway Cascade + Hospital Precision Medicine
    for py, plbl in [(68, "PI3K"), (114, "PDK1"), (160, "AKT")]:
        parts.append(
            f'  <rect x="1348" y="{py}" width="78" height="28" rx="6" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.5"/>'
            f'  <text x="1387" y="{py+18.5}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#1E3A8A">{plbl}</text>'
        )
    parts.append(_draw_biochem_edge((1387, 97), (1387, 113), color="#334155", lw=1.8))
    parts.append(_draw_biochem_edge((1387, 143), (1387, 159), color="#334155", lw=1.8))
    parts.append('  <text x="1387" y="208" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#334155">Survival</text>')
    parts.append(_load_inline_icon("examination_doctor", 1278, 128, 92, icon_dir=icon_dir, uid="pa_doc", used_icons=used_icons))
    parts.append(_load_inline_icon("hospital_clinic", 1335, 268, 108, icon_dir=icon_dir, uid="pa_hosp", used_icons=used_icons))
    parts.append('  <text x="1335" y="228" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#1D4ED8">Precision medicine</text>')
    parts.append(_draw_biochem_edge((1210, 165), (1242, 165), color="#334155", lw=2.2))

    # ---------------- PANEL B: 3x2 Numbered Algorithmic & Validation Cards (①..⑥) ----------------
    parts.append('  <text x="18" y="356" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#0F172A">B</text>')

    card_titles = list(
        spec.get(
            "panel_b_titles",
            [
                "Data preprocessing and differential expression analysis",
                "Prior knowledge and gene interaction network integration",
                f"Connected network-regularized {model_name} model construction",
                "Connected-network prognostic biomarker discovery",
                "Prognostic risk score establishment and linear projection",
                "External independent validation using prognostic signature",
            ],
        )
    )  # type: ignore[arg-type]

    col_x = [42.0, 756.0]
    card_w = 682.0
    card_h = 312.0
    row_y = [386.0, 760.0, 1134.0]

    for idx in range(6):
        r_idx, c_idx = divmod(idx, 2)
        cx = col_x[c_idx]
        cy = row_y[r_idx]
        # Numbered black circle badge + bold title
        parts.append(
            f'  <circle cx="{cx + 16:.1f}" cy="{cy - 16:.1f}" r="13.5" fill="#111827"/>'
            f'  <text x="{cx + 16:.1f}" y="{cy - 11.2:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#FFFFFF">{idx + 1}</text>'
            f'  <text x="{cx + 42:.1f}" y="{cy - 11:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0F172A">{_esc(str(card_titles[idx]))}</text>'
            f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="16" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="2.0" filter="url(#cardDrop)"/>'
        )

    # Card ①: Annotated Matrix X + Volcano Plot
    parts.append(mpp.render_mini_plot_svg("expr_matrix_card", col_x[0] + 16, row_y[0] + 14, 290, 282, uid="pb1_mat", params={"matrix_symbol": r"$X$", "offset": 0}))
    parts.append(mpp.render_mini_plot_svg("volcano", col_x[0] + 324, row_y[0] + 16, 342, 278, uid="pb1_vol"))

    # Card ②: Prior Knowledge Donut -> Block Arrow -> Regularized Matrix X_tilde
    parts.append(mpp.render_mini_plot_svg("donut_prior", col_x[1] + 14, row_y[0] + 16, 326, 278, uid="pb2_don"))
    parts.append('  <polygon points="1096,528 1126,528 1126,518 1146,538 1126,558 1126,548 1096,548" fill="url(#softArrow)"/>')
    parts.append(mpp.render_mini_plot_svg("expr_matrix_card", col_x[1] + 394, row_y[0] + 14, 276, 282, uid="pb2_mat", params={"matrix_symbol": r"$\tilde{X}$", "offset": 3}))

    # Card ③: LaTeX Optimization Objective + Partial Likelihood & Minimal Node-Cut Graph Ellipse
    eq_lines = list(
        spec.get(
            "optimization_latex",
            [
                r"$\mathrm{Minimize}\quad -\mathcal{L}(\boldsymbol{\theta}; D) + \lambda_1 \sum_{j=1}^{p} |\theta_j| + \frac{\lambda_2}{2}\boldsymbol{\theta}^{\top}\mathbf{L}\boldsymbol{\theta}$",
                r"$\mathrm{Subject\ to}\quad \sum_{i \in S} \delta_i(U) \geq \delta_k(U) + \delta_j(U) - 1,\ \ \forall S \in \Gamma(k,j),\ \forall U \subseteq C \subseteq G.$",
            ],
        )
    )  # type: ignore[arg-type]
    parts.append(mpp.render_latex_block_svg(eq_lines, col_x[0] + 24, row_y[1] + 14, 634, 108, uid="pb3_eq", fontsize=12.2))
    # Light-blue oval inset with Cox partial likelihood + minimal node-cut schematic
    parts.append(
        f'  <ellipse cx="{col_x[0] + 341:.1f}" cy="{row_y[1] + 214:.1f}" rx="316" ry="82" fill="#F0F9FF" stroke="#7DD3FC" stroke-width="1.8"/>'
    )
    parts.append(
        mpp.render_latex_block_svg(
            [r"$\mathcal{L}(\boldsymbol{\theta}; D) = \sum_{i=1}^{n} \delta_i \left\{ X_i^{\top}\boldsymbol{\theta} - \log\left[\sum_{j \in R_i} \exp(X_j^{\top}\boldsymbol{\theta})\right] \right\}$"],
            col_x[0] + 44,
            row_y[1] + 186,
            345,
            56,
            uid="pb3_lik",
            fontsize=10.5,
        )
    )
    # Mini node-cut graph inside right side of oval
    gx0, gy0 = col_x[0] + 420, row_y[1] + 162
    parts.append(
        f'  <text x="{gx0}" y="{gy0}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#1D4ED8">G = (V, E)</text>'
        f'  <text x="{gx0+95}" y="{gy0}" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#475569">U = connected component</text>'
        f'  <line x1="{gx0+18}" y1="{gy0+52}" x2="{gx0+68}" y2="{gy0+28}" stroke="#94A3B8" stroke-width="2"/>'
        f'  <line x1="{gx0+18}" y1="{gy0+52}" x2="{gx0+68}" y2="{gy0+76}" stroke="#94A3B8" stroke-width="2"/>'
        f'  <line x1="{gx0+68}" y1="{gy0+28}" x2="{gx0+126}" y2="{gy0+52}" stroke="#94A3B8" stroke-width="2"/>'
        f'  <line x1="{gx0+68}" y1="{gy0+76}" x2="{gx0+126}" y2="{gy0+52}" stroke="#94A3B8" stroke-width="2"/>'
        f'  <line x1="{gx0+126}" y1="{gy0+52}" x2="{gx0+186}" y2="{gy0+52}" stroke="#94A3B8" stroke-width="2"/>'
        f'  <circle cx="{gx0+18}" cy="{gy0+52}" r="9" fill="#60A5FA" stroke="#1D4ED8" stroke-width="1.4"/>'
        f'  <circle cx="{gx0+68}" cy="{gy0+28}" r="9" fill="#93C5FD" stroke="#1D4ED8" stroke-width="1.4"/>'
        f'  <circle cx="{gx0+68}" cy="{gy0+76}" r="9" fill="#93C5FD" stroke="#1D4ED8" stroke-width="1.4"/>'
        f'  <circle cx="{gx0+126}" cy="{gy0+52}" r="9.5" fill="#4ADE80" stroke="#15803D" stroke-width="1.5"/>'
        f'  <circle cx="{gx0+126}" cy="{gy0+52}" r="16" fill="none" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="4 2"/>'
        f'  <circle cx="{gx0+186}" cy="{gy0+52}" r="9" fill="#FACC15" stroke="#CA8A04" stroke-width="1.4"/>'
        f'  <text x="{gx0+112}" y="{gy0+96}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="bold" fill="#DC2626">S : minimal k-j node cut</text>'
    )

    # Card ④: Parameter Vector θ Column + Connected Biomarker Network
    parts.append(mpp.render_mini_plot_svg("theta_vector_list", col_x[1] + 18, row_y[1] + 14, 212, 282, uid="pb4_th"))
    parts.append('  <polygon points="996,906 1026,906 1026,896 1046,916 1026,936 1026,926 996,926" fill="#DDD6FE"/>')
    parts.append(mpp.render_mini_plot_svg("ppi_hub_network", col_x[1] + 292, row_y[1] + 12, 376, 286, uid="pb4_net"))

    # Card ⑤: Prognostic Risk Score Matrix-Vector Multiplication
    parts.append(
        f'  <text x="{col_x[0] + card_w/2:.1f}" y="{row_y[2] + 34:.1f}" text-anchor="middle" '
        'font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1E293B">Prognostic risk score (PRS)</text>'
    )
    parts.append(mpp.render_mini_plot_svg("prs_matrix_mult", col_x[0] + 24, row_y[2] + 44, 634, 254, uid="pb5_prs"))

    # Card ⑥: External Independent Validation (KM Curve -> Raincloud Plot)
    parts.append(mpp.render_mini_plot_svg("km_survival", col_x[1] + 14, row_y[2] + 18, 322, 276, uid="pb6_km", params={"stat_text": "Log-rank P = 0.001"}))
    parts.append('  <polygon points="1096,1282 1122,1282 1122,1273 1140,1290 1122,1307 1122,1298 1096,1298" fill="url(#softArrow)"/>')
    parts.append(mpp.render_mini_plot_svg("raincloud_3group", col_x[1] + 386, row_y[2] + 18, 282, 276, uid="pb6_rc"))

    parts.append("</svg>\n")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_p = out_prefix.with_suffix(".svg")
    pdf_p = out_prefix.with_suffix(".pdf")
    png_p = out_prefix.with_suffix(".png")
    svg_p.write_text("\n".join(parts), encoding="utf-8")
    _convert_svg_outputs(svg_p, pdf_p, png_p, zoom=2.0)
    return {
        "mode": "algorithm_framework",
        "svg": str(svg_p),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "used_icon_count": len(used_icons),
        "legend_attribution_note": _build_attribution_summary(used_icons, icon_dir),
    }


# ===========================================================================
# LEGACY / COMPACT MODES (`mechanism` & `architecture`, upgraded to v2.0 icons)
# ===========================================================================

def _draw_phospholipid_bilayer(
    x_start: float,
    x_end: float,
    y_center: float,
    gaps: Sequence[Tuple[float, float]],
    step: float = 15.5,
) -> str:
    elems: List[str] = []
    x = x_start
    while x <= x_end:
        in_gap = any((gx0 - 8) <= x <= (gx1 + 8) for gx0, gx1 in gaps)
        if not in_gap:
            elems.append(
                f'<path d="M {x-2.2:.1f} {y_center-13:.1f} Q {x-4.0:.1f} {y_center-6:.1f}, {x-1.8:.1f} {y_center-1.5:.1f} '
                f'M {x+2.2:.1f} {y_center-13:.1f} Q {x+4.0:.1f} {y_center-6:.1f}, {x+1.8:.1f} {y_center-1.5:.1f}" '
                f'fill="none" stroke="#E59866" stroke-width="1.55" stroke-linecap="round"/>'
                f'<path d="M {x-2.2:.1f} {y_center+13:.1f} Q {x-4.0:.1f} {y_center+6:.1f}, {x-1.8:.1f} {y_center+1.5:.1f} '
                f'M {x+2.2:.1f} {y_center+13:.1f} Q {x+4.0:.1f} {y_center+6:.1f}, {x+1.8:.1f} {y_center+1.5:.1f}" '
                f'fill="none" stroke="#E59866" stroke-width="1.55" stroke-linecap="round"/>'
                f'<circle cx="{x:.1f}" cy="{y_center-16.5:.1f}" r="4.8" fill="url(#memHeadGrad)" stroke="#AF601A" stroke-width="1.1"/>'
                f'<circle cx="{x:.1f}" cy="{y_center+16.5:.1f}" r="4.8" fill="url(#memHeadGrad)" stroke="#AF601A" stroke-width="1.1"/>'
            )
        x += step
    return "\n".join(elems)


def render_subcellular_mechanism(
    spec: Dict[str, object],
    out_prefix: pathlib.Path,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
) -> Dict[str, object]:
    """Render a split Disease-vs-Rescue Subcellular Mechanism diagram (v2.0 upgraded icons + RDKit)."""
    W, H = 1380, 820
    title = str(spec.get("title", "Subcellular Mechanism & Therapeutic Rescue"))
    left_header = str(spec.get("left_state_title", "Pathogenic State (Unperturbed)"))
    right_header = str(spec.get("right_state_title", "Targeted Rescue / Inhibition"))
    mem_y = float(spec.get("membrane_y", 225.0))
    nuc_y = float(spec.get("nucleus_top_y", 635.0))

    nodes: List[Dict[str, object]] = list(spec.get("nodes", []))  # type: ignore[arg-type]
    edges: List[Dict[str, object]] = list(spec.get("edges", []))  # type: ignore[arg-type]
    node_map: Dict[str, Dict[str, object]] = {str(n["id"]): n for n in nodes}
    used_icons: Set[str] = set()

    gaps: List[Tuple[float, float]] = []
    for n in nodes:
        ny = float(n["y"])
        nw = float(n.get("w", 118.0))
        if abs(ny - mem_y) <= 32.0:
            nx = float(n["x"])
            gaps.append((nx - nw * 0.48, nx + nw * 0.48))

    text_boxes: List[Tuple[str, float, float, float, float]] = []
    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by bio_schematic_composer.py v2.0 | Mode: mechanism | Zero Watermark -->',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        """  <defs>
    <radialGradient id="memHeadGrad" cx="35%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#FAD7A0"/>
      <stop offset="100%" stop-color="#E67E22"/>
    </radialGradient>
    <linearGradient id="extraBg" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#EBF5FB"/>
      <stop offset="100%" stop-color="#F8FBFD"/>
    </linearGradient>
    <linearGradient id="cytoLeft" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFF9F8"/>
      <stop offset="100%" stop-color="#FDEDEC"/>
    </linearGradient>
    <linearGradient id="cytoRight" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F6FFFC"/>
      <stop offset="100%" stop-color="#E8F8F5"/>
    </linearGradient>
    <linearGradient id="nucEnvGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F5EEF8"/>
      <stop offset="100%" stop-color="#E8DAEF"/>
    </linearGradient>
    <filter id="softShadow" x="-8%" y="-8%" width="118%" height="122%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#1C2833" flood-opacity="0.12"/>
    </filter>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'  <text x="{W/2:.1f}" y="30" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="18" font-weight="bold" fill="#17202A">{_esc(title)}</text>',
        f'  <rect x="24" y="48" width="{W-48}" height="{mem_y-66:.1f}" rx="12" fill="url(#extraBg)" stroke="#D6EAF8" stroke-width="1.2"/>',
        f'  <rect x="24" y="{mem_y+18:.1f}" width="{(W-52)/2:.1f}" height="{H-mem_y-38:.1f}" rx="12" fill="url(#cytoLeft)" stroke="#FADBD8" stroke-width="1.2"/>',
        f'  <rect x="{W/2+2:.1f}" y="{mem_y+18:.1f}" width="{(W-52)/2:.1f}" height="{H-mem_y-38:.1f}" rx="12" fill="url(#cytoRight)" stroke="#D1F2EB" stroke-width="1.2"/>',
        f'  <rect x="44" y="58" width="360" height="30" rx="15" fill="#C0392B" filter="url(#softShadow)"/>',
        f'  <text x="224" y="78" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#FFFFFF">{_esc(left_header)}</text>',
        f'  <rect x="{W-404}" y="58" width="360" height="30" rx="15" fill="#117864" filter="url(#softShadow)"/>',
        f'  <text x="{W-224}" y="78" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#FFFFFF">{_esc(right_header)}</text>',
        f'  <text x="{W/2 - 18:.1f}" y="{mem_y-30:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10.8" font-weight="bold" fill="#5D6D7E" letter-spacing="0.8">EXTRACELLULAR / MICROENVIRONMENT</text>',
        f'  <text x="42" y="{mem_y+46:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="bold" fill="#7B241C" letter-spacing="0.8">CYTOPLASM</text>',
        f'  <line x1="{W/2:.1f}" y1="54" x2="{W/2:.1f}" y2="{nuc_y-8:.1f}" stroke="#7F8C8D" stroke-width="1.8" stroke-dasharray="7 5"/>',
        _draw_phospholipid_bilayer(36.0, W - 36.0, mem_y, gaps),
        f'  <path d="M 80 {H-22} Q 80 {nuc_y}, 320 {nuc_y} L {W-320} {nuc_y} Q {W-80} {nuc_y}, {W-80} {H-22} Z" fill="url(#nucEnvGrad)" stroke="#7D3C98" stroke-width="3.0" stroke-dasharray="28 9"/>',
        f'  <path d="M 92 {H-22} Q 92 {nuc_y+9}, 324 {nuc_y+9} L {W-324} {nuc_y+9} Q {W-92} {nuc_y+9}, {W-92} {H-22}" fill="none" stroke="#9B59B6" stroke-width="1.5" stroke-dasharray="28 9"/>',
        f'  <text x="{W/2:.1f}" y="{nuc_y+28:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#5B2C6F" letter-spacing="1.0">NUCLEUS &amp; CHROMATIN TRANSCRIPTION</text>',
    ]

    if spec.get("draw_promoter", True):
        py_dna = H - 56
        parts.append(
            f'  <line x1="170" y1="{py_dna}" x2="610" y2="{py_dna}" stroke="#5B2C6F" stroke-width="3.2"/>'
            f'  <polyline points="295,{py_dna} 295,{py_dna-22} 338,{py_dna-22}" fill="none" stroke="#C0392B" stroke-width="2.6"/>'
            f'  <polygon points="346,{py_dna-22} 335,{py_dna-27} 335,{py_dna-17}" fill="#C0392B"/>'
            f'  <text x="465" y="{py_dna-9}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" font-style="italic" fill="#641E16">{_esc(str(spec.get("left_promoter_genes", "Target Stress / EMT Program ↑")))}</text>'
            f'  <line x1="770" y1="{py_dna}" x2="1210" y2="{py_dna}" stroke="#5B2C6F" stroke-width="3.2"/>'
            f'  <polyline points="895,{py_dna} 895,{py_dna-22} 938,{py_dna-22}" fill="none" stroke="#95A5A6" stroke-width="2.2" stroke-dasharray="4 3"/>'
            f'  <text x="1065" y="{py_dna-9}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" font-style="italic" fill="#117864">{_esc(str(spec.get("right_promoter_genes", "Target Program Suppressed ↓")))}</text>'
        )

    for edge in edges:
        src = node_map[str(edge["from"])]
        dst = node_map[str(edge["to"])]
        sx, sy = float(src["x"]), float(src["y"])
        dx, dy = float(dst["x"]), float(dst["y"])
        ang = math.atan2(dy - sy, dx - sx)
        sw = float(src.get("w", 116.0)) * 0.48
        sh = float(src.get("h", 46.0)) * 0.52
        dw = float(dst.get("w", 116.0)) * 0.48
        dh = float(dst.get("h", 46.0)) * 0.52
        p0 = (sx + sw * math.cos(ang), sy + sh * math.sin(ang))
        p1 = (dx - dw * math.cos(ang), dy - dh * math.sin(ang))
        loff = edge.get("label_offset", [0.0, -12.0])
        parts.append(
            _draw_biochem_edge(
                p0,
                p1,
                kind=str(edge.get("kind", "activate")),
                curve=float(edge.get("curve", 0.0)),
                color=str(edge.get("color", "#2C3E50")),
                label=str(edge["label"]) if edge.get("label") else None,
                label_offset=(float(loff[0]), float(loff[1])),  # type: ignore[index]
                text_boxes=text_boxes,
            )
        )

    for idx, n in enumerate(nodes):
        nid = str(n["id"])
        nx, ny = float(n["x"]), float(n["y"])
        nw = float(n.get("w", 122.0))
        nh = float(n.get("h", 46.0))
        lbl = str(n.get("label", nid))
        sub = str(n.get("sublabel", ""))
        ntype = str(n.get("type", "protein"))
        fill_c = str(n.get("fill", "#D6EAF8"))
        stroke_c = str(n.get("stroke", "#1F618D"))
        txt_c = str(n.get("text_color", "#17202A"))

        if ntype == "icon":
            ic_name = str(n.get("icon", "mitochondrion"))
            ic_size = float(n.get("size", max(nw, nh)))
            parts.append(_load_inline_icon(ic_name, nx, ny, ic_size, icon_dir=icon_dir, uid=f"n{idx}", used_icons=used_icons))
            ly = ny + ic_size * 0.48 + 14.0
            parts.append(f'<text x="{nx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="{txt_c}">{_esc(lbl)}</text>')
            est_w = len(lbl) * 6.5
            text_boxes.append((f"node:{lbl}", nx - est_w / 2, ly - 11, nx + est_w / 2, ly + 3))
        elif ntype == "image_png" and n.get("png_path") and pathlib.Path(str(n["png_path"])).is_file():
            b64 = base64.b64encode(pathlib.Path(str(n["png_path"])).read_bytes()).decode("ascii")
            parts.append(
                f'<rect x="{nx-nw/2:.1f}" y="{ny-nh/2:.1f}" width="{nw:.1f}" height="{nh:.1f}" rx="10" fill="#FFFFFF" stroke="{stroke_c}" stroke-width="1.8" filter="url(#softShadow)"/>'
                f'<image x="{nx-nw/2+4:.1f}" y="{ny-nh/2+4:.1f}" width="{nw-8:.1f}" height="{nh-22:.1f}" href="data:image/png;base64,{b64}" preserveAspectRatio="xMidYMid meet"/>'
                f'<text x="{nx:.1f}" y="{ny+nh/2-6:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="{txt_c}">{_esc(lbl)}</text>'
            )
            text_boxes.append((f"node:{lbl}", nx - nw * 0.45, ny + nh / 2 - 16, nx + nw * 0.45, ny + nh / 2))
        else:
            rx = nh / 2.0 if ntype == "protein" else 9.0
            parts.append(
                f'<rect x="{nx-nw/2:.1f}" y="{ny-nh/2:.1f}" width="{nw:.1f}" height="{nh:.1f}" rx="{rx:.1f}" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="2.1" filter="url(#softShadow)"/>'
            )
            if sub:
                parts.append(
                    f'<text x="{nx:.1f}" y="{ny-2:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="{txt_c}">{_esc(lbl)}</text>'
                    f'<text x="{nx:.1f}" y="{ny+13:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="9.8" fill="#34495E">{_esc(sub)}</text>'
                )
            else:
                parts.append(f'<text x="{nx:.1f}" y="{ny+4.5:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12.2" font-weight="bold" fill="{txt_c}">{_esc(lbl)}</text>')
            text_boxes.append((f"node:{lbl}", nx - nw * 0.44, ny - nh * 0.36, nx + nw * 0.44, ny + nh * 0.36))

        ptm = n.get("ptm")
        if ptm:
            px, py = nx + nw * 0.42, ny - nh * 0.42
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="10.5" fill="#F9E79F" stroke="#B7950B" stroke-width="1.6"/>'
                f'<text x="{px:.1f}" y="{py+3.8:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="bold" fill="#7D6608">{_esc(str(ptm))}</text>'
            )

    parts.append("</svg>\n")
    overlaps = _check_boxes_overlap(text_boxes)
    if overlaps:
        raise ValueError(f"Schematic layout rejected due to text overlaps: {overlaps}")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_p = out_prefix.with_suffix(".svg")
    pdf_p = out_prefix.with_suffix(".pdf")
    png_p = out_prefix.with_suffix(".png")
    svg_p.write_text("\n".join(parts), encoding="utf-8")
    _convert_svg_outputs(svg_p, pdf_p, png_p, zoom=2.2)
    return {
        "mode": "mechanism",
        "svg": str(svg_p),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "text_collisions": 0,
        "legend_attribution_note": _build_attribution_summary(used_icons, icon_dir),
    }


def render_study_architecture(
    spec: Dict[str, object],
    out_prefix: pathlib.Path,
    icon_dir: pathlib.Path = DEFAULT_ICON_DIR,
) -> Dict[str, object]:
    """Render a multi-stage Study Architecture schematic (supports mini_plot inside stage cards!)."""
    W, H = 1440, 720
    title = str(spec.get("title", "Multi-Cohort Integrative Study & Deconfounded Modeling Architecture"))
    stages: List[Dict[str, object]] = list(spec.get("stages", []))  # type: ignore[arg-type]
    n_stages = max(1, len(stages))
    used_icons: Set[str] = set()

    margin_x = 30.0
    gap_x = 28.0
    col_w = (W - 2 * margin_x - (n_stages - 1) * gap_x) / n_stages
    top_y = 62.0
    col_h = H - top_y - 26.0

    stage_palettes = [
        ("#EBF5FB", "#1F618D", "#154360"),
        ("#F5EEF8", "#6C3483", "#4A235A"),
        ("#E8F8F5", "#117864", "#0E6251"),
        ("#FEF9E7", "#B9770E", "#7E5109"),
    ]

    parts: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by bio_schematic_composer.py v2.0 | Mode: architecture | Zero Watermark -->',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        """  <defs>
    <filter id="cardShadow" x="-6%" y="-6%" width="112%" height="116%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="#1C2833" flood-opacity="0.10"/>
    </filter>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'  <text x="{W/2:.1f}" y="36" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="18.5" font-weight="bold" fill="#17202A">{_esc(title)}</text>',
    ]

    for idx, st in enumerate(stages):
        bg_c, hdr_c, txt_c = stage_palettes[idx % len(stage_palettes)]
        cx0 = margin_x + idx * (col_w + gap_x)
        parts.append(
            f'  <rect x="{cx0:.1f}" y="{top_y:.1f}" width="{col_w:.1f}" height="{col_h:.1f}" rx="14" fill="{bg_c}" stroke="{hdr_c}" stroke-width="1.8" filter="url(#cardShadow)"/>'
            f'  <rect x="{cx0:.1f}" y="{top_y:.1f}" width="{col_w:.1f}" height="42" rx="14" fill="{hdr_c}"/>'
            f'  <rect x="{cx0:.1f}" y="{top_y+24:.1f}" width="{col_w:.1f}" height="18" fill="{hdr_c}"/>'
            f'  <text x="{cx0 + col_w/2:.1f}" y="{top_y+26:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13.2" font-weight="bold" fill="#FFFFFF">{_esc(str(st.get("header", f"Stage {idx+1}")))}</text>'
        )

        cards: List[Dict[str, object]] = list(st.get("cards", []))  # type: ignore[arg-type]
        inner_top = top_y + 54.0
        inner_h = col_h - 66.0
        n_cards = max(1, len(cards))
        card_gap = 12.0
        card_h = (inner_h - (n_cards - 1) * card_gap) / n_cards

        for c_i, card in enumerate(cards):
            ky = inner_top + c_i * (card_h + card_gap)
            kx = cx0 + 12.0
            kw = col_w - 24.0
            parts.append(f'  <rect x="{kx:.1f}" y="{ky:.1f}" width="{kw:.1f}" height="{card_h:.1f}" rx="10" fill="#FFFFFF" stroke="#D5D8DC" stroke-width="1.4"/>')
            icon_name = str(card.get("icon", ""))
            ctitle = str(card.get("title", ""))
            parts.append(f'  <text x="{kx + 14:.1f}" y="{ky + 22.0:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12.2" font-weight="bold" fill="{txt_c}">{_esc(ctitle)}</text>')

            mini_kind = str(card.get("mini_plot", ""))
            if mini_kind:
                if icon_name:
                    parts.append(_load_inline_icon(icon_name, kx + 42.0, ky + 88.0, 56.0, icon_dir=icon_dir, uid=f"s{idx}c{c_i}ic", used_icons=used_icons))
                    parts.append(mpp.render_mini_plot_svg(mini_kind, kx + 76.0, ky + 32.0, kw - 86.0, card_h - 86.0, uid=f"s{idx}c{c_i}mp"))
                else:
                    parts.append(mpp.render_mini_plot_svg(mini_kind, kx + 10.0, ky + 32.0, kw - 20.0, card_h - 86.0, uid=f"s{idx}c{c_i}mp"))
                lines: List[str] = list(card.get("bullets", []))  # type: ignore[arg-type]
                for l_i, line in enumerate(lines[:2]):
                    ly = ky + card_h - 32.0 + l_i * 15.0
                    parts.append(f'  <text x="{kx + 14:.1f}" y="{ly:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="10.2" fill="#2C3E50">• {_esc(line)}</text>')
            else:
                text_x = kx + 16.0
                if icon_name:
                    ic_sz = min(62.0, card_h - 42.0)
                    parts.append(_load_inline_icon(icon_name, kx + 14.0 + ic_sz / 2.0, ky + card_h * 0.56, ic_sz, icon_dir=icon_dir, uid=f"s{idx}c{c_i}", used_icons=used_icons))
                    text_x = kx + 24.0 + ic_sz
                lines = list(card.get("bullets", []))  # type: ignore[arg-type]
                for l_i, line in enumerate(lines[:4]):
                    ly = ky + 46.0 + l_i * 18.0
                    if ly < ky + card_h - 8.0:
                        parts.append(f'  <text x="{text_x:.1f}" y="{ly:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="10.6" fill="#2C3E50">• {_esc(line)}</text>')

        if idx < n_stages - 1:
            ax0 = cx0 + col_w + 3.0
            ax1 = ax0 + gap_x - 6.0
            ay = top_y + col_h / 2.0
            parts.append(
                f'  <line x1="{ax0:.1f}" y1="{ay:.1f}" x2="{ax1-6:.1f}" y2="{ay:.1f}" stroke="{hdr_c}" stroke-width="3.2" stroke-linecap="round"/>'
                f'  <polygon points="{ax1+2:.1f},{ay:.1f} {ax1-9:.1f},{ay-7:.1f} {ax1-9:.1f},{ay+7:.1f}" fill="{hdr_c}"/>'
            )

    parts.append("</svg>\n")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_p = out_prefix.with_suffix(".svg")
    pdf_p = out_prefix.with_suffix(".pdf")
    png_p = out_prefix.with_suffix(".png")
    svg_p.write_text("\n".join(parts), encoding="utf-8")
    _convert_svg_outputs(svg_p, pdf_p, png_p, zoom=2.2)
    return {
        "mode": "architecture",
        "svg": str(svg_p),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "legend_attribution_note": _build_attribution_summary(used_icons, icon_dir),
    }


# ===========================================================================
# Built-in Showcase Specs for All 3 Flagship Modes + Legacy Modes
# ===========================================================================

def _demo_zoom_callout_spec() -> Dict[str, object]:
    return {
        "ligand_smiles": "Oc1ccc(cc1O)/C=C/c2cc(O)cc(O)c2",
        "ligand_label": "Oxyresveratrol (OR)",
        "ion_label": "Mg²⁺",
        "np_label": "OR-Mg",
        "cell_np_label": "OR-Mg@NK",
        "gel_label": "OR-Mg@NK@Gel",
        "animal_label": "Nude mouse model bearing keloids",
    }


def _demo_multiomics_atlas_spec() -> Dict[str, object]:
    return {
        "rows": [
            [
                {
                    "header": "Data acquisition",
                    "width_weight": 0.92,
                    "row_h": 216,
                    "items": [
                        {"type": "icon_pair", "icon_a": "stomach", "icon_b": "stomach_tumor", "w_weight": 1.15, "arrow_after": True, "caption": "Clinical Gastric Cohort"},
                        {"type": "icon", "icon": "omics_db_cylinder", "w_weight": 0.68, "arrow_after": True, "caption": "TCGA-STAD &\nGEO Metadata"},
                        {"type": "mini_plot", "kind": "clinical_heatmap", "w_weight": 1.05, "caption": "Transcriptome & Survival Matrix"},
                    ],
                },
                {
                    "header": "APAF1 expression characterization",
                    "width_weight": 1.08,
                    "row_h": 216,
                    "items": [
                        {"type": "mini_plot", "kind": "paired_box_beeswarm", "w_weight": 1.18, "caption": "Tumor vs Normal Expression"},
                        {"type": "mini_plot", "kind": "clinical_heatmap", "w_weight": 1.12, "caption": "Clinicopathological & Pan-cancer"},
                    ],
                },
            ],
            [
                {
                    "header": "Prognostic significance & clinical calibration",
                    "width_weight": 1.0,
                    "row_h": 226,
                    "items": [
                        {"type": "mini_plot", "kind": "km_survival", "w_weight": 1.05, "arrow_after": True, "caption": "Kaplan–Meier Survival"},
                        {"type": "mini_plot", "kind": "forest_hr", "w_weight": 1.00, "arrow_after": True, "caption": "Multivariable Cox HR"},
                        {"type": "mini_plot", "kind": "split_violin", "w_weight": 0.95, "arrow_after": True, "caption": "Risk Stratification", "params": {"n_groups": 2, "labels": ["Low", "High"]}},
                        {"type": "mini_plot", "kind": "roc_multi", "w_weight": 1.00, "arrow_after": True, "caption": "Time-dependent ROC"},
                        {"type": "mini_plot", "kind": "calibration", "w_weight": 0.98, "arrow_after": True, "caption": "1/3/5-yr Calibration"},
                        {"type": "mini_plot", "kind": "circos_enrich", "w_weight": 0.85, "caption": "Pathway Enrichment"},
                    ],
                }
            ],
            [
                {
                    "header": "Tumor immune microenvironment analysis",
                    "width_weight": 1.05,
                    "row_h": 214,
                    "items": [
                        {"type": "mini_plot", "kind": "split_violin", "w_weight": 1.05, "arrow_after": True, "caption": "ESTIMATE & TME Score"},
                        {"type": "mini_plot", "kind": "clinical_heatmap", "w_weight": 0.95, "arrow_after": True, "caption": "Immune Infiltration"},
                        {"type": "mini_plot", "kind": "raincloud_3group", "w_weight": 1.05, "caption": "IPS & TIDE Exclusion", "params": {"groups": ["Low", "Mid", "High"]}},
                    ],
                },
                {
                    "header": "Drug sensitivity & lead hit screening",
                    "width_weight": 0.95,
                    "row_h": 214,
                    "items": [
                        {"type": "icon", "icon": "drug_capsule", "w_weight": 0.65, "arrow_after": True, "caption": "Candidate Library"},
                        {"type": "rdkit_mol", "smiles": "CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CC(O)C(O)C(C)(C)C5CCC43C)C2C1", "w_weight": 0.95, "arrow_after": True, "caption": "Maslinic Acid (MA)"},
                        {"type": "mini_plot", "kind": "paired_box_beeswarm", "w_weight": 1.05, "caption": "IC₅₀ Sensitivity Shift"},
                    ],
                },
            ],
            [
                {
                    "header": "Single-cell transcriptomic analysis",
                    "width_weight": 1.32,
                    "row_h": 218,
                    "items": [
                        {"type": "icon", "icon": "omics_db_cylinder", "w_weight": 0.62, "arrow_after": True, "caption": "GEO scRNA-seq"},
                        {"type": "icon", "icon": "tumor_mass", "w_weight": 0.58, "arrow_after": True, "caption": "Donor Biopsies"},
                        {"type": "icon", "icon": "droplet_10x", "w_weight": 0.82, "arrow_after": True, "caption": "10x Microfluidics"},
                        {"type": "mini_plot", "kind": "umap_clusters", "w_weight": 1.15, "caption": "Lineage Manifold & Target"},
                    ],
                },
                {
                    "header": "scPagwas genetic colocalization",
                    "width_weight": 0.68,
                    "row_h": 218,
                    "items": [
                        {"type": "mini_plot", "kind": "umap_clusters", "w_weight": 0.95, "caption": "Trait-Relevant Cells"},
                        {"type": "mini_plot", "kind": "forest_hr", "w_weight": 0.95, "caption": "GWAS Enrichment"},
                    ],
                },
            ],
            [
                {
                    "header": "Cell state & L-R communication",
                    "width_weight": 0.95,
                    "row_h": 216,
                    "items": [
                        {"type": "mini_plot", "kind": "cellchat_net", "w_weight": 0.95, "arrow_after": True, "caption": "CellChat L-R Network"},
                        {"type": "mini_plot", "kind": "umap_clusters", "w_weight": 1.05, "caption": "CytoTRACE Stemness"},
                    ],
                },
                {
                    "header": "Spatial transcriptomic analysis",
                    "width_weight": 1.05,
                    "row_h": 216,
                    "items": [
                        {"type": "mini_plot", "kind": "spatial_he_visium", "w_weight": 1.25, "caption": "10x Visium H&E & Spatial Niche"},
                        {"type": "mini_plot", "kind": "spatial_he_visium", "w_weight": 1.25, "caption": "Stromal Boundary Co-localization"},
                    ],
                },
            ],
            [
                {
                    "header": "3D Structural pocket & explicit-water MD",
                    "width_weight": 1.02,
                    "row_h": 214,
                    "items": [
                        {"type": "mini_plot", "kind": "docking_md_combo", "w_weight": 1.55, "arrow_after": True, "caption": "3D Pocket Docking & 3×100 ns MD"},
                        {"type": "mini_plot", "kind": "fallback_bars", "w_weight": 0.78, "caption": "MM-GBSA ΔG Decomposition"},
                    ],
                },
                {
                    "header": "In vivo & clean in vitro validation",
                    "width_weight": 0.98,
                    "row_h": 214,
                    "items": [
                        {"type": "cell_line_stack", "lines": ["AGS (Clean)", "HGC-27 (Clean)", "MKN-45 (Clean)", "GES-1"], "w_weight": 0.85, "arrow_after": True, "caption": "ICLAC-Verified Lines"},
                        {"type": "icon", "icon": "petri_dish", "w_weight": 0.65, "arrow_after": True, "caption": "Perturbation Assay"},
                        {"type": "icon", "icon": "mouse_model", "w_weight": 0.72, "arrow_after": True, "caption": "Syngeneic Model"},
                        {"type": "mini_plot", "kind": "fallback_bars", "w_weight": 0.88, "caption": "Phenotypic Rescue"},
                    ],
                },
            ],
        ]
    }


def _demo_algorithm_framework_spec() -> Dict[str, object]:
    return {
        "model_name": "CNet-Cox",
        "disease_label": "Breast cancer",
        "discovery_cohort": "TCGA (n = 1,080)",
        "validation_cohort_1": "GEO (n = 1,602)",
        "validation_cohort_2": "10x scRNA (n = 4,992)",
    }


def _demo_mechanism_spec() -> Dict[str, object]:
    return {
        "title": "Graphical Abstract: Stromal Acidification–Cathepsin Axis & Small-Molecule Rescue",
        "left_state_title": "Unperturbed Acidic Niche (Invasive Progression)",
        "right_state_title": "Selective CTSB Pocket Blockade (Stromal Normalization)",
        "membrane_y": 225.0,
        "nucleus_top_y": 635.0,
        "left_promoter_genes": "EMT & ECM Remodeling Genes (MMP9, FN1, SNAI1) ↑",
        "right_promoter_genes": "Invasive Transcriptional Program Blunted ↓",
        "nodes": [
            {"id": "lactate_L", "x": 240, "y": 135, "w": 172, "h": 46, "label": "Extracellular H⁺ / Lactate", "sublabel": "pH 6.4 Hypoxic Niche", "fill": "#FADBD8", "stroke": "#C0392B"},
            {"id": "mct4_L", "x": 240, "y": 225, "w": 136, "h": 58, "type": "channel", "label": "SLC16A3 (MCT4)", "sublabel": "Proton Symporter", "fill": "#F5CBA7", "stroke": "#AF601A"},
            {"id": "lyso_L", "x": 175, "y": 385, "w": 84, "h": 84, "type": "icon", "icon": "lysosome", "size": 82, "label": "Lysosomal Exocytosis"},
            {"id": "ctsb_L", "x": 430, "y": 365, "w": 138, "h": 48, "label": "Active CTSB", "sublabel": "Mature Protease", "fill": "#F5B7B1", "stroke": "#922B21", "ptm": "Act"},
            {"id": "mito_L", "x": 545, "y": 495, "w": 96, "h": 72, "type": "icon", "icon": "mitochondrion", "size": 92, "label": "mtROS Burst & ΔΨm↓"},
            {"id": "smad_L", "x": 355, "y": 535, "w": 148, "h": 48, "label": "TGF-β1 / p-SMAD2/3", "sublabel": "Nuclear Import", "fill": "#E8DAEF", "stroke": "#6C3483", "ptm": "P"},
            {"id": "tf_L", "x": 385, "y": 700, "w": 156, "h": 44, "label": "SMAD2/3–SNAI1", "sublabel": "Chromatin Bound", "fill": "#FADBD8", "stroke": "#922B21"},
            {"id": "drug_R", "x": 960, "y": 135, "w": 162, "h": 46, "label": "CA-074Me / Lead Hit", "sublabel": "ΔG = −8.9 kcal/mol", "fill": "#D4EFDF", "stroke": "#1E8449"},
            {"id": "gpcr_R", "x": 960, "y": 225, "w": 156, "h": 58, "type": "channel", "label": "Membrane Permeation", "sublabel": "Ester Prodrug Entry", "fill": "#D6EAF8", "stroke": "#1F618D"},
            {"id": "ctsb_R", "x": 960, "y": 365, "w": 152, "h": 48, "label": "CTSB Catalytic Cleft", "sublabel": "Cys29–His199 Locked", "fill": "#D1F2EB", "stroke": "#117864"},
            {"id": "tcell_R", "x": 1210, "y": 370, "w": 84, "h": 84, "type": "icon", "icon": "immune_tcell", "size": 86, "label": "CD8⁺ T-Cell Infiltration ↑"},
            {"id": "smad_R", "x": 960, "y": 525, "w": 152, "h": 48, "label": "Latent TGF-β1 Intact", "sublabel": "SMAD2/3 Unphosphorylated", "fill": "#EBF5FB", "stroke": "#2874A6"},
            {"id": "tf_R", "x": 960, "y": 700, "w": 162, "h": 44, "label": "Invasion Axis Silenced", "sublabel": "Basement Membrane Intact", "fill": "#D4EFDF", "stroke": "#1E8449"},
        ],
        "edges": [
            {"from": "lactate_L", "to": "mct4_L", "kind": "activate", "color": "#C0392B"},
            {"from": "mct4_L", "to": "lyso_L", "kind": "activate", "curve": -18, "color": "#C0392B", "label": "pH↓ Trigger", "label_offset": [-42, -8]},
            {"from": "lyso_L", "to": "ctsb_L", "kind": "activate", "curve": -15, "color": "#922B21", "label": "Cleavage", "label_offset": [0, -14]},
            {"from": "ctsb_L", "to": "mito_L", "kind": "activate", "curve": 16, "color": "#B9770E"},
            {"from": "ctsb_L", "to": "smad_L", "kind": "activate", "curve": -12, "color": "#6C3483", "label": "Latent TGF-β Activation", "label_offset": [-58, -4]},
            {"from": "smad_L", "to": "tf_L", "kind": "translocate", "color": "#6C3483", "label": "Nuclear Import", "label_offset": [-54, 0]},
            {"from": "drug_R", "to": "gpcr_R", "kind": "translocate", "color": "#1E8449"},
            {"from": "gpcr_R", "to": "ctsb_R", "kind": "inhibit", "color": "#C0392B", "label": "Pocket Blockade", "label_offset": [62, 0]},
            {"from": "ctsb_R", "to": "tcell_R", "kind": "activate", "color": "#1F618D", "label": "ECM Barrier↓", "label_offset": [0, -16]},
            {"from": "ctsb_R", "to": "smad_R", "kind": "blocked", "color": "#7F8C8D"},
            {"from": "smad_R", "to": "tf_R", "kind": "blocked", "color": "#7F8C8D"},
        ],
    }


def _demo_architecture_spec() -> Dict[str, object]:
    return {
        "title": "Multi-Modal Clinical, Single-Cell Spatial & 3D Structural Study Architecture",
        "stages": [
            {
                "header": "I. Multi-Center & Spatial Cohorts",
                "cards": [
                    {"icon": "stomach_tumor", "mini_plot": "volcano", "title": "Discovery & External Cohorts", "bullets": ["TCGA + 3 GEO independent cohorts", "Zero outcome peeking in validation"]},
                    {"icon": "droplet_10x", "mini_plot": "umap_clusters", "title": "scRNA-seq & Spatial Visium", "bullets": ["148,200 cells across 42 donors", "Pseudobulk donor-level inference"]},
                ],
            },
            {
                "header": "II. Deconfounded Representation",
                "cards": [
                    {"icon": "tumor_cell", "mini_plot": "cellchat_net", "title": "Purity & Lineage Orthogonalization", "bullets": ["Adjusts stromal/immune admixture", "Orthogonal negative-control gate"]},
                    {"icon": "dna_helix", "mini_plot": "expr_matrix_card", "title": "Locked Mechanistic Signature", "bullets": ["Pre-registered 5-gene core module", "Zero post-hoc weight refitting"]},
                ],
            },
            {
                "header": "III. Clinical Calibration & Utility",
                "cards": [
                    {"icon": "heart", "mini_plot": "km_survival", "title": "Multivariable & Risk Stratification", "bullets": ["Adjusted Cox HR + 95% CI", "1/3/5-year calibration & DCA"]},
                    {"icon": "mass_spec", "mini_plot": "spatial_he_visium", "title": "Proteomic & Spatial Tissue Check", "bullets": ["CPTAC mass-spec concordance", "HPA Enhanced/Supported IHC"]},
                ],
            },
            {
                "header": "IV. 3D Pocket & Wet-Lab Bridge",
                "cards": [
                    {"icon": "small_molecule", "mini_plot": "docking_md_combo", "title": "3D Pocket & 3×100 ns MD", "bullets": ["Ray-traced pocket + PLIP H-bonds", "Explicit-water 3×100 ns MD FEL"]},
                    {"icon": "mouse_model", "mini_plot": "raincloud_3group", "title": "Actionable Bench Protocol", "bullets": ["ICLAC clean cell-line verification", "Zero-overlap 3-piece bench kit"]},
                ],
            },
        ],
    }


MODE_DISPATCH = {
    "zoom_callout_mechanism": render_zoom_callout_mechanism,
    "multiomics_atlas": render_multiomics_atlas,
    "algorithm_framework": render_algorithm_framework,
    "mechanism": render_subcellular_mechanism,
    "architecture": render_study_architecture,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FIG v2.0 Multi-Genre Vector Graphical Abstract & Architecture Composer")
    parser.add_argument("--demo-dir", type=pathlib.Path, default=None, help="Render showcase schematics across all 5 modes")
    parser.add_argument(
        "--mode",
        choices=list(MODE_DISPATCH.keys()),
        default="multiomics_atlas",
        help="Layout genre: zoom_callout_mechanism (Ref 1), multiomics_atlas (Ref 2), algorithm_framework (Ref 3), mechanism, or architecture",
    )
    parser.add_argument("--spec-json", type=pathlib.Path, default=None, help="JSON specification file")
    parser.add_argument("--out-prefix", type=pathlib.Path, default=None, help="Output file path prefix (writes .svg, .pdf, .png)")
    args = parser.parse_args(argv)

    if args.demo_dir:
        args.demo_dir.mkdir(parents=True, exist_ok=True)
        out = {
            "zoom_callout_mechanism": render_zoom_callout_mechanism(_demo_zoom_callout_spec(), args.demo_dir / "Graphical_Abstract_Ref1_ZoomCallout"),
            "multiomics_atlas": render_multiomics_atlas(_demo_multiomics_atlas_spec(), args.demo_dir / "Graphical_Abstract_Ref2_MultiOmicsAtlas"),
            "algorithm_framework": render_algorithm_framework(_demo_algorithm_framework_spec(), args.demo_dir / "Graphical_Abstract_Ref3_AlgorithmFramework"),
            "mechanism": render_subcellular_mechanism(_demo_mechanism_spec(), args.demo_dir / "demo_graphical_abstract_mechanism"),
            "architecture": render_study_architecture(_demo_architecture_spec(), args.demo_dir / "demo_study_architecture"),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if not args.spec_json or not args.out_prefix:
        parser.error("Provide --demo-dir OR both --spec-json and --out-prefix.")
    spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
    res = MODE_DISPATCH[args.mode](spec, args.out_prefix)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
