# Computational and Structural Biotechnology Journal (CSBJ) — Code Release

Custom analysis, same-architecture ablation, and publication figure scripts supporting:

> **Direct Weakly Supervised Slide Learning Versus Privileged Transcriptomic Supervision and Distillation for Gastric Cancer Nodal Risk: A Same-Architecture Multi-Center Benchmark and Cross-Platform Failure Analysis**

## Repository Layout

- `scripts/gate2_prepare.py`, `scripts/gate2_model.py`, `scripts/gate2_metrics.py`, `scripts/gate2_finalize.py`: Pre-specified TCGA-STAD smooth-muscle-adjusted four-gene discovery screen, nested five-fold 22-site and patient splits, two-stage StRoMA distillation, and direct FR-MIL evaluation.
- `scripts/abmil_multiseed_benchmark.py`, `scripts/abmil_head_to_head_metrics.py`: Three-seed gated-attention ABMIL and FR-MIL head-to-head comparison with cluster-bootstrap and Nadeau–Bengio training-overlap-corrected intervals.
- `scripts/same_architecture_abmil_ablation.py`: Post-hoc 11-arm identical-backbone `AttentionMIL(1536->48)` ablation comparing direct pN supervision (Arm A), pure four-gene and 19,231-gene transcriptome-wide RNA distillation (Arms D1–D2), privileged multi-task RNA supervision (Arms B1–B2), label-permuted shuffled negative controls (Arms C1–C2), and pathologic T-stratified within-stage concordance (7,431 same-pT pairs).
- `scripts/visium_vascular_controls.py` and `scripts/gate3_5/`: Primary human 10x Visium interface colocalization and pan-vascular controls, donor-level single-cell pseudobulk contrasts, CPTAC-GC proteomics, external microarray platform rank diagnostics, and 60-scenario exact binomial ESD sample-size calculations.
- `scripts/plot_Figure_1.R` through `scripts/plot_Figure_6.R` and `scripts/plot_Graphical_Abstract.py`: Deterministic figure-generation scripts exporting 180 mm @ 500 dpi LZW RGB TIFFs, native Helvetica vector PDFs, and PNG previews.

## Data Access & Compliance

No individual-level restricted patient data or raw WSI tiles are redistributed in this repository. All analyzed public datasets are cited by official accession number in the manuscript Data Availability section.
