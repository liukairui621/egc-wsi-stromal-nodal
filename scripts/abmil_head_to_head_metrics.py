"""Summarize matched out-of-fold predictions without refitting archived models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gate2_metrics import (
    CASES, EPS, STAT_ORDER, base_dca, calibrate, ci_boot, compute_auc, corrected_cv,
    deltas, group_mask, high_boot_groups, ll,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KEY = ["grouping", "baseline", "case_id", "outer_fold"]
EVALUATION = ["grouping", "baseline", "stratum", "N", "pN0", "pN_positive", "TSS_n"]
COMPARISONS = (
    ("clinical_FRMIL", "clinical_StRoMA"),
    ("clinical_ABMIL", "clinical_StRoMA"),
    ("clinical_FRMIL", "clinical_RNA"),
    ("clinical_FRMIL", "clinical_ABMIL"),
)


def source(name):
    return pd.read_csv(RESULTS / name, sep="\t")


def save(name, rows):
    path = RESULTS / f"r1_a2_{name}.tsv"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False, na_rep="NA")
    tmp.replace(path)


def evaluation_rows(oof, original_metrics):
    for evaluation, _ in original_metrics.groupby(EVALUATION, sort=False):
        info = dict(zip(EVALUATION, evaluation))
        group, baseline, stratum = evaluation[:3]
        parent = oof[oof.grouping.eq(group) & oof.baseline.eq(baseline)]
        assert len(parent) == 322
        counts = parent.groupby("outer_fold").size().to_dict()
        folds = {fold: (n, len(parent) - n) for fold, n in counts.items()}
        q = parent[group_mask(parent, stratum)].sort_values("case_id")
        assert (len(q), int(q.pN_plus.eq(0).sum()), int(q.pN_plus.sum()), q.TSS.nunique()) == evaluation[3:]
        yield info, q, folds


def null_brier(original_metrics):
    internal = original_metrics[EVALUATION].drop_duplicates().assign(cohort="TCGA-STAD")
    external_keys = ["cohort", "stratum", "track", "stage_for_models", "N", "pN0", "pN_positive"]
    external = source("gate4_prediction_increment.tsv")[external_keys].drop_duplicates()
    calibration = source("gate4_calibration_metrics.tsv")
    j = calibration.merge(external, on=external_keys, validate="m:1")
    assert len(j) == len(calibration)
    assert np.allclose(j.Brier_null, j.pN0 * j.pN_positive / j.N**2, rtol=0, atol=1e-15)
    rows = pd.concat([internal, external], ignore_index=True)
    assert (rows.N == rows.pN0 + rows.pN_positive).all()
    rows["prevalence"] = rows.pN_positive / rows.N
    rows["null_brier"] = rows.pN_positive * rows.pN0 / rows.N**2
    rows["reference"] = "Constant predicted probability equal to the observed event fraction in this evaluation population"
    save("null_brier", rows)


def seed_metrics(oof, original_metrics, added, seeds):
    result = []
    for info, q, _ in evaluation_rows(oof, original_metrics):
        y, sites = q.pN_plus.to_numpy(), q.TSS.to_numpy()
        baseline = np.clip(q.clinical.to_numpy(), EPS, 1 - EPS)
        for seed in seeds:
            a = added[added.seed.eq(seed)].pivot(index=KEY, columns="model", values="probability")
            subset = q.join(a, on=KEY, rsuffix="_refitted", validate="1:1")
            for name in ("clinical_ABMIL", "clinical_FRMIL"):
                field = name if name == "clinical_ABMIL" or seed == seeds[0] else name + "_refitted"
                pred = np.clip(subset[field].to_numpy(), EPS, 1 - EPS)
                assert np.isfinite(pred).all()
                values = deltas(y, baseline, pred)
                cal = calibrate(y, pred, sites)
                row = {**info, "model": name, "seed": seed,
                       "fit_provenance": "Gate 2 archived prediction" if name == "clinical_FRMIL" and seed == seeds[0]
                       else "Refit using fixed inner and outer partitions",
                       "AUC": compute_auc(y, pred), "Brier": float(np.mean((y - pred)**2)),
                       "log_loss": float(ll(y, pred).mean()), "null_brier": int(y.sum()) * int((y == 0).sum()) / len(y)**2,
                       "calibration_intercept": cal[0], "calibration_slope": cal[1],
                       "cal_intercept_ci_low": cal[2], "cal_intercept_ci_high": cal[3],
                       "cal_slope_ci_low": cal[4], "cal_slope_ci_high": cal[5],
                       "net_benefit_pt0_10": base_dca(y, pred, .10), **dict(zip(STAT_ORDER, values))}
                result.append(row)
    runs = pd.DataFrame(result)
    assert len(runs) == 14 * len(seeds) * 2
    summaries = []
    stats = ["AUC", "Brier", "log_loss", "delta_auc", "delta_brier", "delta_log_loss"]
    for key, g in runs.groupby(EVALUATION + ["model"], sort=False):
        assert set(g.seed) == set(seeds) and g.seed.is_unique
        summary = {**dict(zip(EVALUATION + ["model"], key)), "seeds_n": len(g), "null_brier": g.null_brier.iloc[0]}
        for col in stats:
            summary[col + "_mean"] = g[col].mean()
            summary[col + "_sd"] = g[col].std(ddof=1)
        summaries.append(summary)
    save("mil_seed_stability", summaries)
    save("mil_seed_metrics", runs)
    archived = original_metrics.query('model == "clinical_FRMIL"').merge(
        runs.query('model == "clinical_FRMIL" and seed == @seeds[0]'), on=EVALUATION + ["model"], validate="1:1")
    assert len(archived) == 14
    for col in ("AUC", "Brier", "log_loss"):
        assert np.allclose(archived[col + "_x"], archived[col + "_y"], rtol=0, atol=1e-12), col
    return runs


def direct_comparisons(oof, original_metrics, added, main_seed):
    ab = added.loc[added.seed.eq(main_seed) & added.model.eq("clinical_ABMIL"), KEY + ["probability"]]
    merged = oof.merge(ab.rename(columns={"probability": "clinical_ABMIL"}), on=KEY, validate="1:1")
    assert len(merged) == len(oof) and merged.clinical_ABMIL.notna().all()
    heads, fold_rows, gains = [], [], []
    model_names = ["clinical", "clinical_RNA", "clinical_StRoMA", "clinical_FRMIL", "clinical_ABMIL"]
    for info, q, parent_folds in evaluation_rows(merged, original_metrics):
        y, sites, folds = q.pN_plus.to_numpy(), q.TSS.to_numpy(), q.outer_fold.to_numpy()
        p = {name: np.clip(q[name].to_numpy(), EPS, 1 - EPS) for name in model_names}
        boot = high_boot_groups(sites, np.random.default_rng(20261128), 800)
        assert len(boot) == 800
        settings = {**info, "seed": main_seed, "bootstrap_replicates_requested": len(boot),
                    "conditional_on_fitted_oof_models": True}
        for a, b in COMPARISONS:
            auc_a, auc_b = compute_auc(y, p[a]), compute_auc(y, p[b])
            delta = auc_a - auc_b
            draw = [compute_auc(y[ix], p[a][ix]) - compute_auc(y[ix], p[b][ix]) for ix in boot]
            lo, hi, pv, n = ci_boot(draw, delta)
            heads.append({**settings, "model_a": a, "model_b": b, "AUC_a": auc_a, "AUC_b": auc_b,
                          "delta_auc": delta, "cluster_CI_low": lo, "cluster_CI_high": hi, "cluster_p": pv,
                          "bootstrap_n": n, **corrected_cv(y, p[b], p[a], folds, parent_folds)})
        for fold, (parent_test, parent_train) in parent_folds.items():
            use = folds == fold
            auc = {name: compute_auc(y[use], p[name][use]) for name in model_names}
            fold_rows.append({**info, "seed": main_seed, "outer_fold": fold, "fold_N": int(use.sum()),
                              "fold_pN0": int((y[use] == 0).sum()), "fold_pN_positive": int(y[use].sum()),
                              "fold_sites": len(set(sites[use])), "parent_test_n": parent_test,
                              "parent_train_n": parent_train, "test_train_ratio": parent_test / parent_train,
                              **{f"AUC_{name}": v for name, v in auc.items()},
                              "status": "ESTIMATED" if np.isfinite(auc["clinical"]) else "NOT_ESTIMABLE_ONE_OUTCOME_CLASS"})
        base, abmil = p["clinical"], p["clinical_ABMIL"]
        observed = deltas(y, base, abmil)
        draws = np.asarray([deltas(y[ix], base[ix], abmil[ix]) for ix in boot])
        for i, metric in enumerate(STAT_ORDER):
            lo, hi, pv, n = ci_boot(draws[:, i], observed[i])
            overlap = corrected_cv(y, base, abmil, folds, parent_folds) if metric == "delta_auc" else {}
            gains.append({**settings, "model": "clinical_ABMIL", "stat": metric, "estimate": observed[i],
                          "cluster_CI_low": lo, "cluster_CI_high": hi, "cluster_p": pv, "bootstrap_n": n, **overlap})
    assert len(heads) == 14 * len(COMPARISONS) and len(fold_rows) == 14 * 5
    save("mil_head_to_head", heads)
    save("mil_outer_fold_auc", fold_rows)
    save("mil_abmil_increment", gains)


def main():
    archived = source("gate5_crossmodal_performance.tsv")
    null_brier(archived)
    oof = source("gate2_oof_wide.tsv")
    added = pd.read_csv(ROOT / "plot_data/r1_a2_mil_oof.tsv", sep="\t")
    spec = json.loads((ROOT / "metadata/r1_a2/mil_training_spec.json").read_text())
    seeds = spec["seeds"]
    assert len(oof) == 322 * 3 * 2 and not oof.duplicated(KEY).any()
    seed_metrics(oof, archived, added, seeds)
    direct_comparisons(oof, archived, added, seeds[0])


if __name__ == "__main__":
    main()
