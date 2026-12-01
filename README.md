# egc-wsi-stromal-nodal

Reproducible computational pathology, multi-omics colocalization, external microarray rank-diagnostic, and exact binomial sample-size analysis & figure-generation code for:

**Direct Weakly Supervised Slide Learning Versus Stromal Transcriptomic Distillation for Gastric Cancer Nodal Metastasis**

Yaobin He, Kairui Liu, Yipei Huang, and Youxing Huang*  
Department of Abdominal Surgery, The Second Affiliated Hospital of Guangzhou University of Chinese Medicine, Guangzhou 510000, Guangdong Province, P.R. China

## Repository Structure

- `scripts/gate2_*.py`: Nested smooth-muscle- and purity-deconfounded discovery screening, fold-internal stromal RNA teacher construction, two-stage StRoMA optical distillation, and FR-MIL whole-slide training/evaluation in TCGA-STAD.
- `scripts/gate3_5/`: Primary human 10x Visium tumor-stroma interface partial-rank analysis (`GSE251950`), donor-paired single-cell compartment pseudobulk contrasts (`GSE183904`, `GSE206785`), CPTAC-GC total-proteome regressions (`PDC000614`), external microarray fixed-parameter and multivariable evaluations (`GSE62254`, `GSE84437`, `GSE13861`), and 60-scenario exact binomial sample-size calculations for archived eCuraC-2 endoscopic resection specimens.
- `scripts/abmil_multiseed_benchmark.py` & `scripts/abmil_head_to_head_metrics.py`: Same-fold gated-attention ABMIL multi-seed benchmark, direct head-to-head paired contrasts, Nadeau-Bengio training-overlap-corrected fold intervals, and constant-prevalence Null Brier benchmarks.
- `scripts/visium_vascular_controls.py`: Primary human 10x Visium pan-vascular endothelial specificity controls (`PECAM1`, `CD34`, `VWF`).
- `scripts/plot_Figure_1.R` .. `scripts/plot_Figure_5.R` & `scripts/plot_Graphical_Abstract.py`: Complete publication figure and pure-vector Graphical Abstract rendering scripts.
- `fig_primitives/`: Shared R (`ggplot2`/`patchwork`/`ComplexHeatmap`) and Python SVG figure composition utilities.

## Public Data Access

No individual-level patient records are redistributed in this code repository. All analyzed cohorts are publicly available from NCI Genomic Data Commons (`TCGA-STAD`), HuggingFace (`MahmoodLab/UNI2-h-features`), NCBI GEO (`GSE62254`, `GSE84437`, `GSE13861`, `GSE251950`, `GSE183904`, `GSE206785`), NCI Proteomic Data Commons / LinkedOmics (`PDC000614` / `CPTAC-GC`), Broad Institute DepMap (`24Q4`), and the ICLAC v14 registry as detailed in the manuscript Data Availability statement.
