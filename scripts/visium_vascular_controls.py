"""Run the review-requested Visium pan-vascular specificity contrasts."""

import argparse
import csv
from itertools import product
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import io, stats

sys.path.insert(0, str(Path(__file__).resolve().parent / "gate3_5"))
from common import ROOT, RESULTS, PLOT, SMC, dump, external_score, freeze, load, residual, sha, tsv

MARKERS = ["PECAM1", "CD34", "VWF"]
LYMPH = ["LYVE1", "PROX1", "VEGFC", "FLT4"]
COMPOSITE = "vascular_3_marker_rank_mean"
FAMILY = "external_review_vascular_specificity"
PARTS = ("features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz", "tissue_positions_list.csv")
WORK = ROOT / "metadata/r1_a2"


def extract_primary(archive, destination, accessions):
    with tarfile.open(archive, "r:") as raw:
        captures = {Path(m.name).name.split("_", 1)[0]: m for m in raw if m.isfile()}
        if set(captures) != set(accessions) | {"GSM7990479"}:
            raise ValueError("GEO archive membership differs from the original collection")
        for accession in accessions:
            folder = destination / accession
            folder.mkdir()
            with tarfile.open(fileobj=raw.extractfile(captures[accession]), mode="r:gz") as inner:
                members = [m for m in inner if m.isfile()]
                for filename in PARTS:
                    matches = [m for m in members if Path(m.name).name.endswith(filename)]
                    if len(matches) != 1:
                        raise ValueError(f"{accession} has {len(matches)} matches for {filename}")
                    with inner.extractfile(matches[0]) as source, (folder / filename).open("wb") as target:
                        shutil.copyfileobj(source, target)


def analyze_section(folder, source, roi, previous, spec):
    hashes = dict(zip((PARTS[0], PARTS[2], PARTS[3]),
                      (source.input_feature_sha256, source.input_counts_sha256, source.input_coordinate_sha256)))
    assert all(sha(folder / k) == v for k, v in hashes.items()), f"Input hash mismatch for {folder.name}"
    genes = pd.read_csv(folder / "features.tsv.gz", sep="\t", header=None, names=["id", "gene", "tag"])
    barcode = pd.read_csv(folder / "barcodes.tsv.gz", header=None)[0]
    counts = io.mmread(folder / "matrix.mtx.gz").tocsr()
    assert counts.shape == (len(genes), len(barcode)) and barcode.is_unique
    pos = pd.read_csv(folder / "tissue_positions_list.csv", header=None,
                      names=["barcode", "tissue", "array_r", "array_c", "px_y", "px_x"])
    keys = ["barcode", "array_r", "array_c", "px_x", "px_y"]
    spots = pos.query("tissue == 1").set_index("barcode").loc[barcode].reset_index()
    spots = spots.merge(roi[keys + ["band", "epithelial_rank_mean"]], on=keys, how="left", validate="1:1")
    cuff = spots.band.eq("Peritumoral_Cuff")
    assert spots.band.notna().all() and len(spots) == source.n_tissue_spots and cuff.sum() == source.n_interface
    umi = np.asarray(counts.sum(axis=0)).ravel()
    assert (umi > 0).all()
    use = sorted(set(spec["frozen_scoring"]["required_candidate_rank_anchor"] + SMC + LYMPH + MARKERS + ["DCN", "LUM"]))
    assert set(use) <= set(genes.gene), f"Required ranks absent in {folder.name}"
    expr = pd.DataFrame({g: np.asarray(counts[genes.index[genes.gene.eq(g)], :].sum(axis=0)).ravel() for g in use})
    cpm = expr.div(umi, axis=0) * 1e6
    assert cpm[MARKERS].std().gt(0).all(), f"Constant vascular marker in {folder.name}"
    rank = cpm.rank(pct=True)
    axis, _ = external_score(cpm, spec)
    combined = rank[MARKERS + ["LYVE1", "PROX1", "VEGFC", "FLT4"]].copy()
    combined["axis"] = axis.rank(pct=True)
    combined["lymphatic4"] = rank[LYMPH].mean(axis=1, skipna=False).rank(pct=True)
    combined[COMPOSITE] = rank[MARKERS].mean(axis=1, skipna=False).rank(pct=True)
    design = pd.concat([rank[["DCN", "LUM", *SMC]], spots[["epithelial_rank_mean"]]], axis=1)
    design["log_umi"] = np.log1p(umi)
    adjusted = pd.DataFrame(residual(combined.to_numpy(), design.to_numpy()), columns=combined.columns)
    rr = adjusted.loc[cuff].corr()["axis"]
    assert np.isclose(rr["lymphatic4"], previous.effect, rtol=0, atol=5e-11), f"Prior lymphatic effect mismatch for {folder.name}"
    assert rr[[*MARKERS, COMPOSITE]].notna().all()
    rows = []
    for marker in [*MARKERS, COMPOSITE]:
        main = {"donor_id": source.donor_id, "sample_id": source.sample_id, "lesion": "primary",
                "n_grid_spots": int(cuff.sum()), "analysis_unit": "donor", "analysis_family": FAMILY,
                "vascular_marker": "vascular3" if marker == COMPOSITE else marker,
                "lymphatic_partial_r": rr["lymphatic4"], "vascular_partial_r": rr[marker]}
        rows.append({**main, "contrast": f"axis_vs_{marker}", "effect": rr[marker], "effect_unit": "interface_spot_partial_rank_r"})
        if marker == COMPOSITE:
            rows.append({**main, "contrast": "lymphatic4_minus_vascular3", "effect": rr["lymphatic4"] - rr[marker],
                         "effect_unit": "within_donor_partial_rank_r_difference"})
    return rows


def exact_signed_rank(values):
    nonzero = values[values != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    observed = abs(ranks @ np.sign(nonzero))
    enumerated = np.abs(np.asarray(list(product((-1, 1), repeat=len(ranks)))) @ ranks)
    return (enumerated >= observed).mean(), len(ranks)


def summarize(details):
    for (contrast, unit, marker), group in details.groupby(["contrast", "effect_unit", "vascular_marker"], sort=False):
        assert group.donor_id.is_unique and len(group) == 9 and group.n_grid_spots.sum() == 15080
        values = group.effect.to_numpy()
        p, n = exact_signed_rank(values)
        draw = np.random.default_rng(741).choice(values, size=(5000, len(values)), replace=True)
        lo, hi = np.quantile(np.median(draw, axis=1), [.025, .975])
        yield {"contrast": contrast, "effect_unit": unit, "vascular_marker": marker,
               "analysis_unit": "donor", "family": FAMILY, "N_independent": len(values),
               "N_signed_rank_nonzero": n, "n_grid_spots": int(group.n_grid_spots.sum()),
               "effect": np.median(values), "ci_low": lo, "ci_high": hi, "p_value": p,
               "positive": int((values > 0).sum()), "negative": int((values < 0).sum()), "status": "ESTIMATED"}


def append_donor_rows(path, details):
    additions = ["analysis_family", "vascular_marker", "lymphatic_partial_r", "vascular_partial_r"]
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        old = [r for r in reader if r.get("analysis_family") != FAMILY]
        columns = list(dict.fromkeys(reader.fieldnames + additions))
    assert len(old) == 130
    backup = WORK / "pre_canonical/plot_data" / path.name
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    with backup.open(newline="") as handle:
        previous = list(csv.DictReader(handle, delimiter="\t"))
    assert len(previous) == len(old)
    for original, current in zip(previous, old):
        assert all(current[c] == v for c, v in original.items())
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with pending.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", restval="NA")
        writer.writeheader()
        writer.writerows(old)
        writer.writerows(details)
    with pending.open(newline="") as handle:
        actual = list(csv.DictReader(handle, delimiter="\t"))
    for original, emitted in zip(old, actual):
        assert all(emitted[c] == v for c, v in original.items())
    assert len(actual) == len(old) + len(details)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cache-root", type=Path)
    inputs.add_argument("--geo-archive", type=Path)
    parser.add_argument("--roi", type=Path, default=ROOT.parent / "GC_PureDry_P1_2026/plot_data/Fig1_Visium_spot_domains_locked6_CD8.tsv")
    args = parser.parse_args()
    spec = freeze()
    receipt = load(ROOT / "metadata/gate3_5/gate3_visium_done.json")
    assert sha(args.roi) == receipt["ROI_sha256"]
    roi = pd.read_csv(args.roi, sep="\t")
    c1 = pd.DataFrame(receipt["sections"]).query('lesion == "primary"')
    scope = c1.sample_id.tolist()
    assert len(scope) == 9 and c1.donor_id.is_unique and c1.n_interface.sum() == 15080
    assert "GSM7990478" in scope and "GSM7990479" not in scope
    summaries = RESULTS / "gate3_visium_donor_tests.tsv"
    original_sha = sha(summaries)
    sync = load(ROOT / "metadata/gate3_5/gate3_5_sync_readback.json")["artifacts_sha256"]
    assert original_sha == sync[str(summaries.relative_to(ROOT))]["sha256"]
    original = pd.read_csv(summaries, sep="\t")
    assert len(original) == 13 and original.p_holm.notna().all()
    old_detail = pd.read_csv(PLOT / "gate3_visium_donor_summary.tsv", sep="\t")
    marker = old_detail.query('lesion == "primary" and contrast == "axis_vs_lymphatic4"').set_index("sample_id")
    rows = []
    with TemporaryDirectory(prefix="r1_a2_visium_") as scratch:
        base = args.cache_root or Path(scratch)
        if args.geo_archive:
            extract_primary(args.geo_archive, base, scope)
        for row in c1.itertuples(index=False):
            rows.extend(analyze_section(base / row.sample_id, row, roi[roi.sample_id.eq(row.sample_id)], marker.loc[row.sample_id], spec))
    details = pd.DataFrame(rows)
    stats_rows = list(summarize(details))
    assert len(details) == 45 and len(stats_rows) == 5 and sha(summaries) == original_sha
    WORK.mkdir(parents=True, exist_ok=True)
    append_donor_rows(PLOT / "gate3_visium_donor_summary.tsv", rows)
    tsv(RESULTS / "gate3_visium_vascular_control.tsv", stats_rows)
    dump(WORK / "visium_readback.json", {"status": "COMPLETED", "primary_donors": 9, "primary_interface_spots": 15080,
         "tissue_spots": int(c1.n_tissue_spots.sum()), "metastatic_accession_excluded": "GSM7990479",
         "n_prior_tests": 13, "prior_tests_sha256": original_sha, "ROI_sha256": receipt["ROI_sha256"],
         "tested_source_samples": scope, "donor_detail_rows": len(details), "new_tests": len(stats_rows)})


if __name__ == "__main__":
    main()
