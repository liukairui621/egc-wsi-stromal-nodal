"""Install the verified R1 prediction additions in the canonical source tables."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
from statsmodels.stats.proportion import proportion_confint

from gate2_metrics import EPS, base_dca, compute_auc

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "metadata/r1_a2/pre_canonical"
KEY = ("grouping", "baseline", "case_id", "outer_fold")
EVAL = ("grouping", "baseline", "stratum", "N", "pN0", "pN_positive", "TSS_n")
EXTERNAL = ("cohort", "stratum", "stage_for_models", "frozen_score_version", "track")
MODEL = "clinical_ABMIL"
PERFORMANCE = "results/gate5_crossmodal_performance.tsv"
OOF = "plot_data/gate5_crossmodal_oof_patients.tsv"
CAL = "plot_data/gate2_calibration_bins.tsv"
DCA = "plot_data/gate2_dca_points.tsv"
EXTERNAL_PREDICTION = "results/gate4_prediction_increment.tsv"


def read_tsv(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
        assert reader.fieldnames and all(None not in row and None not in row.values() for row in rows), path
        return reader.fieldnames, rows


def write_tsv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", restval="NA")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def original(rel):
    previous = SNAPSHOT / rel
    return read_tsv(previous if previous.is_file() else ROOT / rel)


def row_key(row, columns):
    return tuple(row[c] for c in columns)


def brier(row):
    n, p0, p1 = (int(row[c]) for c in ("N", "pN0", "pN_positive"))
    assert n > 0 and p0 + p1 == n
    return repr(p0 * p1 / n**2)


def patient_predictions(added, seed):
    cols, saved = original(OOF)
    extra = {"abmil_logit_raw": "score_raw", "abmil_standalone_probability_calibrated": "standalone_probability",
             "clinical_ABMIL": "probability"}
    main = [r for r in added if r["model"] == MODEL and r["seed"] == seed]
    matched = {row_key(r, KEY): r for r in main}
    assert len(saved) == len(main) == len(matched) == 322 * 3 * 2
    assert len({row_key(r, KEY) for r in saved}) == len(saved)
    assert set(matched) == {row_key(r, KEY) for r in saved}
    temperatures = {}
    for (grouping, fold) in {(r["grouping"], r["outer_fold"]) for r in saved}:
        f = ROOT / f"metadata/r1_a2/mil_folds/{grouping}_{fold}_{seed}.json"
        data = json.loads(f.read_text())
        assert data["seed"] == int(seed) and data["grouping"] == grouping and data["outer_fold"] == int(fold)
        temperatures[grouping, fold] = data["temperatures"]["ABMIL"]
    for row in saved:
        fit = matched[row_key(row, KEY)]
        score, bag, fused = (float(fit[c]) for c in extra.values())
        temperature = temperatures[row["grouping"], row["outer_fold"]]
        assert math.isfinite(score) and 0 < bag < 1 and 0 < fused < 1
        assert math.isclose(expit(score / temperature), bag, rel_tol=0, abs_tol=2e-15)
        row.update({target: fit[source] for target, source in extra.items()})
    return cols + list(extra), saved


def interval_rows(predictions, seed_rows):
    performance_header, old = original(PERFORMANCE)
    scopes = {row_key(r, EVAL) for r in old}
    assert len(scopes) == 14 and len(old) == 56
    assert {row_key(r, EVAL) for r in seed_rows} == scopes and len(seed_rows) == len(scopes)
    calibration, dca, new_performance = [], [], []
    for r in seed_rows:
        scope = {c: r[c] for c in EVAL}
        group, baseline, stratum = (r[c] for c in EVAL[:3])
        cases = [p for p in predictions if p["grouping"] == group and p["baseline"] == baseline]
        if stratum != "all_pT1_T4":
            field = "pT_anatomic" if stratum == "anatomy_pT1_T2" else "pT_source"
            cases = [p for p in cases if p[field] in {"1", "2"}]
        cases.sort(key=lambda row: row["case_id"])
        y = np.asarray([int(p["pN_plus"]) for p in cases])
        prob = np.clip([float(p[MODEL]) for p in cases], EPS, 1 - EPS)
        assert len(y) == int(r["N"]) and y.sum() == int(r["pN_positive"])
        assert len({p["TSS"] for p in cases}) == int(r["TSS_n"])
        for actual, field in ((compute_auc(y, prob), "AUC"), (np.mean((y - prob)**2), "Brier")):
            assert math.isclose(actual, float(r[field]), rel_tol=0, abs_tol=2e-15), (group, baseline, stratum, field)
        info = {**scope, "model": MODEL, "null_brier": brier(scope)}
        new_performance.append({**{c: r[c] for c in performance_header}, "null_brier": info["null_brier"]})
        blocks = []
        for j in range(10):
            low, high = j / 10, (j + 1) / 10
            in_bin = (prob >= low) & ((prob < high) if j < 9 else (prob <= high))
            n, events = int(in_bin.sum()), int(y[in_bin].sum())
            confidence = proportion_confint(events, n, method="wilson") if n else ("NA", "NA")
            blocks.append({**info, "bin_low": low, "bin_high": high, "bin_n": n, "bin_events": events,
                           "avg_predicted": float(prob[in_bin].mean()) if n else "NA", "avg_observed": events / n if n else "NA",
                           "obs_ci_low": confidence[0], "obs_ci_high": confidence[1]})
        assert sum(b["bin_n"] for b in blocks) == len(y) and sum(b["bin_events"] for b in blocks) == y.sum()
        calibration.extend(blocks)
        for step in range(1, 51):
            threshold = step / 100
            dca.append({**info, "threshold": threshold, "model_net_benefit": base_dca(y, prob, threshold),
                        "treat_all_net_benefit": y.mean() - (1 - y.mean()) * threshold / (1 - threshold),
                        "treat_none_net_benefit": 0.})
    return {PERFORMANCE: new_performance, CAL: calibration, DCA: dca}


def prediction_evaluations(additions):
    ext_rows = original(EXTERNAL_PREDICTION)[1]
    external_lookup = {row_key(r, EXTERNAL): brier(r) for r in ext_rows}
    assert len(external_lookup) == len(ext_rows)
    internal = ("results/gate2_single_model_metrics.tsv", "results/gate2_paired_metrics.tsv",
                "results/gate2_threshold_NPV_sensitivity.tsv", "results/gate2_threshold_reclassification.tsv",
                "results/gate5_crossmodal_increment_inference.tsv", PERFORMANCE, CAL, DCA)
    external = (EXTERNAL_PREDICTION, "results/gate4_calibration_metrics.tsv", "plot_data/gate4_calibration_bins.tsv",
                "plot_data/gate4_dca_points.tsv")
    for rel in (*internal, *external):
        header, rows = original(rel)
        assert "null_brier" not in header
        for row in rows:
            value = brier(row) if "N" in header else external_lookup[row_key(row, EXTERNAL)]
            if "Brier_null" in header:
                assert math.isclose(float(row["Brier_null"]), float(value), rel_tol=0, abs_tol=1e-15)
            row["null_brier"] = value
        yield rel, (header + ["null_brier"], [*rows, *additions.get(rel, [])])


def main():
    audit = json.loads((ROOT / "metadata/r1_a2/delivery/R1_A2_READBACK.json").read_text())
    for rel, digest in audit["workspace_sources_sha256"].items():
        assert sha(ROOT / rel) == digest, f"Verified prior output drifted: {rel}"
    seed = str(json.loads((ROOT / "results/gate2_preanalysis_config.json").read_text())["seed"])
    seed_header, metrics = read_tsv(ROOT / "results/r1_a2_mil_seed_metrics.tsv")
    summary_header, summaries = read_tsv(ROOT / "results/r1_a2_mil_seed_stability.tsv")
    assert len(metrics) == 84 and len(summaries) == 28
    for r in metrics:
        r["record_type"] = "seed"
    for r in summaries:
        r["record_type"] = "seed_summary"
    oof_header, predictions = patient_predictions(read_tsv(ROOT / "plot_data/r1_a2_mil_oof.tsv")[1], seed)
    matched = [r for r in metrics if r["seed"] == seed and r["model"] == MODEL]
    new_rows = interval_rows(predictions, matched)
    head_cols, contrasts = read_tsv(ROOT / "results/r1_a2_mil_head_to_head.tsv")
    fold_cols, fold_rows = read_tsv(ROOT / "results/r1_a2_mil_outer_fold_auc.tsv")
    assert len(contrasts) == 56 and len(fold_rows) == 70
    for row in contrasts:
        row["contrast"] = f"{row['model_a']} - {row['model_b']}"
        assert int(row["bootstrap_n"]) == 800 and int(row["folds"]) == 5
        row["null_brier"] = brier(row)
    for row in fold_rows:
        row["null_brier"] = brier(row)

    tables = dict(prediction_evaluations(new_rows))
    tables.update({
        OOF: (oof_header, predictions),
        "results/extrev_wsi_multiseed_stability.tsv": (["record_type", *dict.fromkeys(seed_header + summary_header)], metrics + summaries),
        "results/extrev_head2head_contrasts.tsv": ([*head_cols, "contrast", "null_brier"], contrasts),
        "results/extrev_outer_fold_auc.tsv": ([*fold_cols, "null_brier"], fold_rows),
    })
    with TemporaryDirectory(prefix="extrev_r1_sources_", dir=ROOT / "metadata/r1_a2") as temp:
        staged = Path(temp)
        for rel, (header, rows) in tables.items():
            write_tsv(staged / rel, header, rows)
            if (ROOT / rel).is_file() and not Path(rel).name.startswith("extrev_"):
                prior_header, previous = original(rel)
                assert header[:len(prior_header)] == prior_header
                _, readback = read_tsv(staged / rel)
                assert len(readback) >= len(previous)
                for was, now in zip(previous, readback):
                    assert all(now[k] == v for k, v in was.items()), rel
                archive = SNAPSHOT / rel
                if not archive.is_file():
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ROOT / rel, archive)
        for rel in tables:
            os.replace(staged / rel, ROOT / rel)
    print(f"Updated {len(tables)} named tables. Original cells preserved. Added {len(predictions)} case rows with three ABMIL fields, "
          f"{len(new_rows[PERFORMANCE])} performance rows, {len(new_rows[CAL])} calibration rows, {len(new_rows[DCA])} DCA rows.")


if __name__ == "__main__":
    main()
