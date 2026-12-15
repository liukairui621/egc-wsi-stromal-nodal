#!/usr/bin/env python3
"""Path 1 isolated sandbox experiment:
1. Same-architecture ABMIL privileged RNA supervision ablation (A / B1 / B2 / C1 / C2 / D1 / D2)
   under strict zero-leakage inner-cross-fitted teachers on exact archived Gate 2 splits.
2. pT-stratified & within-pT concordance diagnostic across all H&E and RNA models.

Writes STRICTLY inside /root/projects/EGC_WSI_Stiff_LNM_2026/metadata/path1_same_arch_ablation/.
Never modifies results/, plot_data/, or local finalized submission files.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import warnings

ROOT = Path("/root/projects/EGC_WSI_Stiff_LNM_2026")
SANDBOX = ROOT / "metadata/path1_same_arch_ablation"
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
RUNTIME = ROOT / "metadata/gate2/runtime"
RNA_PATH = Path("/root/projects/GC_PureDry_P1_2026/data/gate2_tcga_expression/TCGA-STAD.star_counts.tsv.gz")
HGNC_PATH = Path("/root/projects/GC_PureDry_P1_2026/data/gate2_tcga_expression/hgnc_complete_set.tsv")

os.chdir(ROOT)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm

import gate2_prepare as prep
import gate2_model as MODEL
from gate2_metrics import (
    EPS, compute_auc, corrected_cv, high_boot_groups, ci_boot, ll, fit_glm
)

GROUPINGS = ("TSS", "patient")
BASELINES = ("biopsy_proxy", "specimen_ajcc8")
TXWIDE_C_GRID = (0.005, 0.02, 0.1, 0.5)
TXWIDE_TOP_K = 2000

ARM_SPECS = [
    # (arm_name, mode, teacher_key, aux_lambda, shuffled)
    ("A_HE_only",            "direct",    None,     0.0,  False),
    ("D1_distill_4gene",     "distill",   "4gene",  1.0,  False),
    ("D2_distill_txwide",    "distill",   "txwide", 1.0,  False),
    ("B1_aux_4gene_L025",    "multitask", "4gene",  0.25, False),
    ("B1_aux_4gene_L050",    "multitask", "4gene",  0.50, False),
    ("C1_shuf_4gene_L025",   "multitask", "4gene",  0.25, True),
    ("C1_shuf_4gene_L050",   "multitask", "4gene",  0.50, True),
    ("B2_aux_txwide_L025",   "multitask", "txwide", 0.25, False),
    ("B2_aux_txwide_L050",   "multitask", "txwide", 0.50, False),
    ("C2_shuf_txwide_L025",  "multitask", "txwide", 0.25, True),
    ("C2_shuf_txwide_L050",  "multitask", "txwide", 0.50, True),
]

WORKER_DATA = None
WORKER_TEACHERS = None


class AttentionMILPrivileged(nn.Module):
    """Exact AttentionMIL backbone from abmil_multiseed_benchmark.py.
    aux_head is instantiated AFTER bag_head so all backbone + bag_head initial weights
    under torch.manual_seed(seed) are bit-for-bit identical across Arm A, B, C, D.
    At inference time, ONLY H&E bag_head logit is used; aux_head is discarded (logged separately for fidelity QA).
    """

    def __init__(self, in_dim, width, use_aux=False):
        super().__init__()
        self.project = nn.Linear(in_dim, width)
        self.attention_value = nn.Linear(width, width, bias=False)
        self.attention_gate = nn.Linear(width, width, bias=False)
        self.attention_score = nn.Linear(width, 1, bias=False)
        self.bag_head = nn.Linear(width, 1)
        self.aux_head = nn.Linear(width, 1) if use_aux else None

    def forward(self, features, valid):
        tiles = self.project(features).relu()
        gated = self.attention_value(tiles).tanh() * self.attention_gate(tiles).sigmoid()
        weights = self.attention_score(gated).squeeze(-1)
        weights = weights.masked_fill(~valid, -torch.inf).softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * tiles).sum(dim=1)
        logit = self.bag_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled).squeeze(-1) if self.aux_head is not None else None
        return logit, aux


def load_or_build_bulk_log2cpm(d):
    cache_path = SANDBOX / "bulk_log2cpm_pc.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            if np.array_equal(z["case_ids"], d.ids):
                return z["X_log2cpm"], z["gene_ids"]

    t0 = time.time()
    pc_ensg = set()
    with HGNC_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("status") == "Approved" and row.get("locus_group") == "protein-coding gene":
                eid = row.get("ensembl_gene_id", "").strip()
                if eid:
                    pc_ensg.add(eid)
    print(f"[bulk] Loaded {len(pc_ensg)} HGNC approved protein-coding ENSG IDs", flush=True)

    rna_samples = d.d["RNA_sample"].to_numpy(dtype=str)
    with gzip.open(RNA_PATH, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        col_map = {name: idx for idx, name in enumerate(header[1:])}
        col_indices = np.array([col_map[s] for s in rna_samples], dtype=np.int64)
        depth = np.zeros(len(col_indices), dtype=np.float64)
        kept_counts = []
        kept_genes = []
        for line in f:
            gene_id, _, tail = line.partition("\t")
            if not gene_id.startswith("ENSG"):
                continue
            whole = np.fromstring(tail, sep="\t")
            x = whole[col_indices]
            raw = np.rint(np.expm1(x * np.log(2.0)))
            depth += raw
            base_id = gene_id.split(".", 1)[0]
            if base_id in pc_ensg:
                kept_counts.append(raw.astype(np.float32))
                kept_genes.append(base_id)

    expected_depth = d.d["RNA_library_depth"].to_numpy(dtype=np.float64)
    max_rel = float(np.max(np.abs(depth - expected_depth) / np.maximum(expected_depth, 1.0)))
    assert max_rel < 1e-4, f"Library depth mismatch: max_rel={max_rel}"
    counts = np.vstack(kept_counts).T  # (322, n_genes)
    cpm = counts / (depth[:, None] / 1e6)
    X_log2cpm = np.log2(cpm + 1.0).astype(np.float32)
    gene_ids = np.asarray(kept_genes, dtype=str)
    np.savez_compressed(cache_path, case_ids=d.ids, gene_ids=gene_ids, X_log2cpm=X_log2cpm)
    print(f"[bulk] Built X_log2cpm shape={X_log2cpm.shape} in {time.time()-t0:.1f}s (depth max_rel={max_rel:.2e})", flush=True)
    return X_log2cpm, gene_ids


def read_archived_folds(d):
    path = RESULTS / "gate2_fold_assignments.tsv"
    recorded = pd.read_csv(path, sep="\t")
    cases = d.d.assign(TSS=d.sites).loc[:, ["TSS", "pN_plus"]]
    joined = recorded.join(cases, on="case_id", rsuffix="_cached", validate="m:1")
    assert joined["pN_plus"].eq(joined["pN_plus_cached"]).all()
    assert joined["TSS"].eq(joined["TSS_cached"]).all()
    assert len(d.y) == 322 and int(d.y.sum()) == 225 and len(set(d.sites)) == 22
    assert d.features.shape == (322, 512, 1536)
    all_members = set(d.all)
    folds_out = []
    for grouping in GROUPINGS:
        grouping_rows = recorded[recorded.grouping.eq(grouping)]
        for fold, rows in grouping_rows.groupby("outer_fold"):
            checkpoint = json.loads((RESULTS / f"gate2_models/{grouping}_{fold}.json").read_text())

            def indices(k):
                return np.flatnonzero(np.isin(d.ids, rows.loc[rows.inner_fold.eq(k), "case_id"]))

            test = indices(0)
            train = np.asarray(sorted(all_members - set(test)))
            assert checkpoint["train_ids_sha256"] == MODEL.sha_members(d.ids[train])
            assert checkpoint["test_ids_sha256"] == MODEL.sha_members(d.ids[test])
            inner = []
            for k in range(1, 4):
                validation = indices(k)
                training = np.setdiff1d(train, validation)
                saved = checkpoint["inner_axes"][k - 1]
                assert saved["test_ids_sha256"] == MODEL.sha_members(d.ids[validation])
                assert saved["axis"]["train_ids_sha256"] == MODEL.sha_members(d.ids[training])
                inner.append((training, validation))
            MODEL.validate_folds(d, grouping, train, test, inner)
            folds_out.append((grouping, int(fold), train, test, inner, checkpoint))
    return folds_out


def _fit_txwide_single(X_bulk, y, tr_idx, C_val):
    Xtr = X_bulk[tr_idx]
    mu_all = Xtr.mean(axis=0, dtype=np.float64)
    sd_all = Xtr.std(axis=0, dtype=np.float64)
    elig = np.flatnonzero((mu_all >= 1.0) & (sd_all > 1e-6))
    # Top K most variable expressed genes strictly on tr_idx
    order = elig[np.argsort(-sd_all[elig])[:min(TXWIDE_TOP_K, len(elig))]]
    mu = mu_all[order]
    sd = sd_all[order]
    Ztr = (Xtr[:, order] - mu) / sd
    lr = LogisticRegression(C=C_val, solver="lbfgs", max_iter=1000, class_weight="balanced")
    lr.fit(Ztr, y[tr_idx])
    return order, mu, sd, lr


def _predict_txwide_single(X_bulk, te_idx, fitted):
    order, mu, sd, lr = fitted
    Zte = (X_bulk[te_idx][:, order] - mu) / sd
    return lr.decision_function(Zte).astype(np.float64)


def fit_predict_txwide_nested_C(X_bulk, d, tr_idx, te_idx, grouping, seed):
    """Select C strictly inside tr_idx via grouped 3-fold inner CV, refit on tr_idx, predict te_idx."""
    sub_folds = MODEL.make_folds(d, tr_idx, grouping, 3, seed)
    best_C, best_auc = TXWIDE_C_GRID[0], -1.0
    for c_val in TXWIDE_C_GRID:
        aucs = []
        for s_tr, s_va in sub_folds:
            fitted = _fit_txwide_single(X_bulk, d.y, s_tr, c_val)
            preds = _predict_txwide_single(X_bulk, s_va, fitted)
            auc = compute_auc(d.y[s_va], preds)
            if np.isfinite(auc):
                aucs.append(auc)
        mean_auc = float(np.mean(aucs)) if aucs else -1.0
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_C = c_val
    final_fit = _fit_txwide_single(X_bulk, d.y, tr_idx, best_C)
    return _predict_txwide_single(X_bulk, te_idx, final_fit), best_C, best_auc


def standardize_subset(arr, idx):
    out = np.full_like(arr, np.nan, dtype=np.float64)
    vals = arr[idx]
    assert np.isfinite(vals).all()
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    sd = sd if sd > 1e-8 else 1.0
    out[idx] = (vals - mu) / sd
    return out, mu, sd


def build_all_teachers(d, X_bulk, folds):
    """Precompute strictly zero-leakage cross-fitted teacher vectors for all 10 outer folds."""
    cache_path = SANDBOX / "teachers_cache.npz"
    diag_path = SANDBOX / "teacher_oof_diagnostics.tsv"
    oof_wide = pd.read_csv(RESULTS / "gate2_oof_wide.tsv", sep="\t")

    teachers = {}
    diag_rows = []
    t0 = time.time()
    for grouping, fold, train, test, inner, checkpoint in folds:
        base_seed = int(d.conf["seed"]) + 1000 * fold + (10000 if grouping == "TSS" else 0)
        key = f"{grouping}_{fold}"

        # 1. Outer-train cross-fitted teachers (across archived 3 inner splits)
        t4_outer_raw = np.full(len(d.y), np.nan, dtype=np.float64)
        tx_outer_raw = np.full(len(d.y), np.nan, dtype=np.float64)
        for i, (tr_k, va_k) in enumerate(inner):
            ax_k = checkpoint["inner_axes"][i]["axis"]
            t4_outer_raw[va_k] = MODEL.score_axis(d, va_k, ax_k)
            tx_pred_va, _, _ = fit_predict_txwide_nested_C(
                X_bulk, d, tr_k, va_k, grouping, base_seed + 900 + i * 37
            )
            tx_outer_raw[va_k] = tx_pred_va

        assert np.isfinite(t4_outer_raw[train]).all() and np.isnan(t4_outer_raw[test]).all()
        assert np.isfinite(tx_outer_raw[train]).all() and np.isnan(tx_outer_raw[test]).all()
        t4_outer_std, _, _ = standardize_subset(t4_outer_raw, train)
        tx_outer_std, _, _ = standardize_subset(tx_outer_raw, train)

        # Standalone outer-test RNA scores (evaluated ONLY to measure teacher ceiling & aux fidelity; NEVER fed to H&E!)
        t4_test_raw = MODEL.score_axis(d, test, checkpoint["outer_axis"])
        # Verify exact match with archived gate2_oof_wide.tsv mol_score
        arch_sub = oof_wide.loc[
            oof_wide.grouping.eq(grouping) & oof_wide.outer_fold.eq(fold) & oof_wide.baseline.eq("biopsy_proxy")
        ].set_index("case_id").loc[d.ids[test], "mol_score"].to_numpy()
        assert np.allclose(t4_test_raw, arch_sub, atol=1e-10), f"4-gene outer test mismatch on {key}"

        tx_test_raw, outer_best_C, outer_inner_cv_auc = fit_predict_txwide_nested_C(
            X_bulk, d, train, test, grouping, base_seed + 1777
        )

        # 2. Inner-train cross-fitted teachers for each inner split (tr_k, va_k), NEVER touching va_k or test!
        inner_teachers = []
        for i, (tr_k, va_k) in enumerate(inner):
            sub_folds = MODEL.make_folds(d, tr_k, grouping, 3, base_seed + 2100 + i * 71)
            t4_in_raw = np.full(len(d.y), np.nan, dtype=np.float64)
            tx_in_raw = np.full(len(d.y), np.nan, dtype=np.float64)
            for j, (s_tr, s_va) in enumerate(sub_folds):
                s_ax = MODEL.select_axis(d, s_tr, grouping, base_seed + 2500 + i * 71 + j * 13)
                t4_in_raw[s_va] = MODEL.score_axis(d, s_va, s_ax)
                tx_s_pred, _, _ = fit_predict_txwide_nested_C(
                    X_bulk, d, s_tr, s_va, grouping, base_seed + 3100 + i * 71 + j * 13
                )
                tx_in_raw[s_va] = tx_s_pred
            assert np.isfinite(t4_in_raw[tr_k]).all() and np.isnan(t4_in_raw[va_k]).all() and np.isnan(t4_in_raw[test]).all()
            assert np.isfinite(tx_in_raw[tr_k]).all() and np.isnan(tx_in_raw[va_k]).all() and np.isnan(tx_in_raw[test]).all()
            t4_in_std, _, _ = standardize_subset(t4_in_raw, tr_k)
            tx_in_std, _, _ = standardize_subset(tx_in_raw, tr_k)
            inner_teachers.append({"4gene": t4_in_std, "txwide": tx_in_std})

        teachers[key] = {
            "outer_train": {"4gene": t4_outer_std, "txwide": tx_outer_std},
            "inner_train": inner_teachers,
            "outer_test_true_rna": {"4gene": t4_test_raw, "txwide": tx_test_raw},
        }
        diag_rows.append({
            "grouping": grouping,
            "outer_fold": fold,
            "train_n": len(train),
            "test_n": len(test),
            "t4_train_inner_oof_auc": compute_auc(d.y[train], t4_outer_raw[train]),
            "t4_outer_test_auc": compute_auc(d.y[test], t4_test_raw),
            "tx_train_inner_oof_auc": compute_auc(d.y[train], tx_outer_raw[train]),
            "tx_outer_best_C": outer_best_C,
            "tx_outer_inner_cv_auc": outer_inner_cv_auc,
            "tx_outer_test_auc": compute_auc(d.y[test], tx_test_raw),
        })
        last = diag_rows[-1]
        print(
            f"[teacher] {key}: 4gene test_AUC={last['t4_outer_test_auc']:.3f} "
            f"(train_oof={last['t4_train_inner_oof_auc']:.3f}) | "
            f"txwide test_AUC={last['tx_outer_test_auc']:.3f} "
            f"(train_oof={last['tx_train_inner_oof_auc']:.3f}, C={outer_best_C})",
            flush=True,
        )

    pd.DataFrame(diag_rows).to_csv(diag_path, sep="\t", index=False)
    print(f"[teacher] All 10 outer folds precomputed in {time.time()-t0:.1f}s", flush=True)
    return teachers


def train_partition_all_arms(d, train, test, teacher_dict, seed):
    """Train all 11 identical-backbone AttentionMIL arms on the EXACT same batches/tiles/init."""
    fr_cfg, st_cfg = d.conf["frmil"], d.conf["stroma"]
    width, size, batch = (fr_cfg[k] for k in ("hidden_dim", "max_tiles", "batch_cases"))
    rng = np.random.default_rng(seed)

    # Prepare training teacher vectors (with independent RNG for shuffled controls!)
    rng_shuf = np.random.default_rng(seed + 777777)
    train_targets = {}
    for t_key in ("4gene", "txwide"):
        vec = np.zeros(len(d.y), dtype=np.float32)
        vec[train] = teacher_dict[t_key][train].astype(np.float32)
        train_targets[(t_key, False)] = vec
        vec_shuf = np.zeros(len(d.y), dtype=np.float32)
        vec_shuf[train] = rng_shuf.permutation(teacher_dict[t_key][train]).astype(np.float32)
        train_targets[(t_key, True)] = vec_shuf

    models = {}
    optimizers = {}
    for arm_name, mode, _, _, _ in ARM_SPECS:
        torch.manual_seed(seed)
        net = AttentionMILPrivileged(d.features.shape[-1], width, use_aux=(mode == "multitask"))
        models[arm_name] = net
        optimizers[arm_name] = torch.optim.AdamW(net.parameters(), lr=fr_cfg["lr"], weight_decay=1e-4)

    mu, sd = MODEL.tile_scaler(d, train)
    class_weight = float((d.y[train] == 0).sum() / (d.y[train] == 1).sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([class_weight], dtype=torch.float32))

    for epoch in range(fr_cfg["epochs"]):
        shuffled = rng.permutation(train)
        for start in range(0, len(train), batch):
            cases = shuffled[start:start + batch]
            features, _, valid = MODEL.tile_batch(d, cases, size, rng)
            # Match exact Gate 2 / abmil_multiseed_benchmark RNG draw order!
            if epoch < st_cfg["epochs"] and len(cases) > 1:
                rng.beta(st_cfg["mixup_alpha"], st_cfg["mixup_alpha"])
            x = torch.from_numpy((features - mu) / sd)
            y_batch = torch.as_tensor(d.y[cases], dtype=torch.float32)
            for arm_name, mode, t_key, lam, is_shuf in ARM_SPECS:
                net = models[arm_name]
                opt = optimizers[arm_name]
                opt.zero_grad(set_to_none=True)
                logit, aux = net(x, valid)
                if mode == "direct":
                    loss = bce(logit, y_batch)
                elif mode == "distill":
                    t_batch = torch.from_numpy(train_targets[(t_key, False)][cases])
                    loss = F.smooth_l1_loss(logit, t_batch)
                else:
                    t_batch = torch.from_numpy(train_targets[(t_key, is_shuf)][cases])
                    loss = bce(logit, y_batch) + lam * F.smooth_l1_loss(aux, t_batch)
                loss.backward()
                opt.step()

    out_logits = {arm_name: [] for arm_name, *_ in ARM_SPECS}
    out_aux = {arm_name: [] for arm_name, *_ in ARM_SPECS}
    for net in models.values():
        net.eval()
    with torch.no_grad():
        for start in range(0, len(test), batch):
            features, _, valid = MODEL.tile_batch(d, test[start:start + batch], size)
            x = torch.from_numpy((features - mu) / sd)
            for arm_name, *_ in ARM_SPECS:
                logit, aux = models[arm_name](x, valid)
                out_logits[arm_name].extend(logit.numpy().astype(float))
                if aux is not None:
                    out_aux[arm_name].extend(aux.numpy().astype(float))
                else:
                    out_aux[arm_name].extend([np.nan] * len(logit))

    for arm_name, *_ in ARM_SPECS:
        arr = np.asarray(out_logits[arm_name], dtype=np.float64)
        assert np.isfinite(arr).all(), f"Nonfinite logits in {arm_name}"
        out_logits[arm_name] = arr
        out_aux[arm_name] = np.asarray(out_aux[arm_name], dtype=np.float64)
    return out_logits, out_aux


def init_worker(data_fields, features_file, teachers):
    global WORKER_DATA, WORKER_TEACHERS
    os.chdir(ROOT)
    WORKER_DATA = SimpleNamespace(**data_fields, features=np.load(features_file, mmap_mode="r", allow_pickle=False))
    WORKER_TEACHERS = teachers


def run_outer_seed_task(task):
    grouping, fold, train, test, inner, seed = task
    cache_file = SANDBOX / "fold_runs" / f"{grouping}_{fold}_{seed}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text())

    torch.set_num_threads(1)
    d = WORKER_DATA
    key = f"{grouping}_{fold}"
    t_bundle = WORKER_TEACHERS[key]
    partition_seed = seed + 1000 * fold + (10000 if grouping == "TSS" else 0)

    inner_oof = {arm_name: np.full(len(d.y), np.nan, dtype=np.float64) for arm_name, *_ in ARM_SPECS}
    for i, (tr_k, va_k) in enumerate(inner, start=1):
        logits_k, _ = train_partition_all_arms(
            d, tr_k, va_k, t_bundle["inner_train"][i - 1], partition_seed + i * 53
        )
        for arm_name, vals in logits_k.items():
            inner_oof[arm_name][va_k] = vals

    outer_logits, outer_aux = train_partition_all_arms(
        d, train, test, t_bundle["outer_train"], partition_seed + 15
    )

    pred_rows = []
    temps = {}
    for arm_name, mode, t_key, lam, is_shuf in ARM_SPECS:
        tr_raw = inner_oof[arm_name][train]
        te_raw = outer_logits[arm_name]
        assert np.isfinite(tr_raw).all() and np.isnan(inner_oof[arm_name][test]).all()
        if mode == "distill":
            # Continuous distilled score (like StRoMA), fuse directly without BCE temperature
            temp = np.nan
            tr_score = tr_raw
            te_score = te_raw
            standalone_prob = expit(te_raw)
        else:
            temp = float(MODEL.FRMIL._fit_temperature(tr_raw, d.y[train]))
            assert np.isfinite(temp) and temp > 0
            tr_score = tr_raw / temp
            te_score = te_raw / temp
            standalone_prob = expit(te_score)
        temps[arm_name] = None if np.isnan(temp) else temp

        fused_by_base = {}
        for baseline in BASELINES:
            x_tr, names = MODEL.Gate2Data.clinical_design(d, train, baseline)
            x_te, _ = MODEL.Gate2Data.clinical_design(d, test, baseline)
            m = MODEL.fit_logistic(np.column_stack([x_tr, tr_score]), d.y[train], [*names, arm_name])
            fused_by_base[baseline] = MODEL.predict(m, np.column_stack([x_te, te_score]))

        for idx_local, case_idx in enumerate(test):
            pred_rows.append({
                "grouping": grouping,
                "outer_fold": fold,
                "seed": seed,
                "case_id": str(d.ids[case_idx]),
                "TSS": str(d.sites[case_idx]),
                "pN_plus": int(d.y[case_idx]),
                "pT_anatomic": int(d.pt[case_idx]),
                "pT_source": int(d.source_t[case_idx]),
                "arm": arm_name,
                "mode": mode,
                "teacher": t_key if t_key else "none",
                "aux_lambda": lam,
                "shuffled": is_shuf,
                "raw_logit": float(te_raw[idx_local]),
                "aux_pred": None if np.isnan(outer_aux[arm_name][idx_local]) else float(outer_aux[arm_name][idx_local]),
                "temperature": None if np.isnan(temp) else float(temp),
                "standalone_prob": float(standalone_prob[idx_local]),
                "prob_biopsy_proxy": float(fused_by_base["biopsy_proxy"][idx_local]),
                "prob_specimen_ajcc8": float(fused_by_base["specimen_ajcc8"][idx_local]),
                "true_rna_4gene": float(t_bundle["outer_test_true_rna"]["4gene"][idx_local]),
                "true_rna_txwide": float(t_bundle["outer_test_true_rna"]["txwide"][idx_local]),
            })

    payload = {"grouping": grouping, "outer_fold": fold, "seed": seed, "temperatures": temps, "rows": pred_rows}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(cache_file)
    return payload


def within_pt_concordance(y, score, pt):
    """Exact covariate-adjusted concordance across all same-pT (pN+, pN0) pairs."""
    num = 0.0
    den = 0.0
    for stage in (1, 2, 3, 4):
        m = pt == stage
        if m.sum() == 0:
            continue
        ys = y[m]
        ss = score[m]
        n1 = int((ys == 1).sum())
        n0 = int((ys == 0).sum())
        if n1 > 0 and n0 > 0:
            auc_s = compute_auc(ys, ss)
            num += auc_s * (n1 * n0)
            den += (n1 * n0)
    return float(num / den) if den > 0 else np.nan


def compute_all_summaries(df_oof, d, seeds):
    """Compute Table 1 (single-arm summary), Table 2 (paired deltas), Table 3 (pT-stratified diagnostic)."""
    oof_wide = pd.read_csv(RESULTS / "gate2_oof_wide.tsv", sep="\t")
    main_seed = seeds[0]

    # Build clinical baseline lookup & archived FRMIL / StRoMA / RNA lookup
    arch_lookup = {}
    for grouping in GROUPINGS:
        bp = oof_wide.loc[oof_wide.grouping.eq(grouping) & oof_wide.baseline.eq("biopsy_proxy")].set_index("case_id")
        sp = oof_wide.loc[oof_wide.grouping.eq(grouping) & oof_wide.baseline.eq("specimen_ajcc8")].set_index("case_id")
        arch_lookup[grouping] = {"biopsy_proxy": bp, "specimen_ajcc8": sp}

    # --- 1. Single-arm summary (primary seed + 3-seed mean +/- SD) ---
    summary_rows = []
    arm_names = [spec[0] for spec in ARM_SPECS]
    for grouping in GROUPINGS:
        for stratum in ("all_pT1_T4", "anatomy_pT1_T2"):
            for arm in arm_names:
                sub = df_oof.loc[df_oof.grouping.eq(grouping) & df_oof.arm.eq(arm)].copy()
                if stratum == "anatomy_pT1_T2":
                    sub = sub[sub.pT_anatomic.isin([1, 2])]
                seed_stats = []
                for s in seeds:
                    qs = sub[sub.seed.eq(s)].sort_values("case_id")
                    y = qs.pN_plus.to_numpy(dtype=int)
                    sp_raw = qs.raw_logit.to_numpy(dtype=float)
                    sp_cal = np.clip(qs.standalone_prob.to_numpy(dtype=float), EPS, 1 - EPS)
                    p_bp = np.clip(qs.prob_biopsy_proxy.to_numpy(dtype=float), EPS, 1 - EPS)
                    p_aj = np.clip(qs.prob_specimen_ajcc8.to_numpy(dtype=float), EPS, 1 - EPS)

                    # Aux-to-RNA fidelity (Spearman rho between H&E aux_pred/distill_logit and held-out true RNA)
                    mode = qs["mode"].iloc[0]
                    t_key = qs["teacher"].iloc[0]
                    aux_rho = np.nan
                    if t_key in ("4gene", "txwide"):
                        true_r = qs[f"true_rna_{t_key}"].to_numpy(dtype=float)
                        pred_r = sp_raw if mode == "distill" else qs.aux_pred.to_numpy(dtype=float)
                        if np.isfinite(pred_r).all() and np.ptp(pred_r) > 1e-12:
                            aux_rho = float(spearmanr(pred_r, true_r).statistic)
                    seed_stats.append({
                        "seed": s,
                        "auc_he_cal": compute_auc(y, sp_cal),
                        "auc_he_raw": compute_auc(y, sp_raw),
                        "auc_bp": compute_auc(y, p_bp),
                        "auc_aj": compute_auc(y, p_aj),
                        "brier_bp": float(np.mean((y - p_bp) ** 2)),
                        "brier_aj": float(np.mean((y - p_aj) ** 2)),
                        "aux_rna_rho": aux_rho,
                    })
                sdf = pd.DataFrame(seed_stats)
                m0 = sdf.loc[sdf.seed.eq(main_seed)].iloc[0]
                summary_rows.append({
                    "grouping": grouping,
                    "stratum": stratum,
                    "N": int(len(qs)),
                    "pN_pos": int(qs.pN_plus.sum()),
                    "arm": arm,
                    "auc_he_cal_main": m0["auc_he_cal"],
                    "auc_he_cal_mean3": sdf["auc_he_cal"].mean(),
                    "auc_he_cal_sd3": sdf["auc_he_cal"].std(ddof=1),
                    "auc_he_raw_main": m0["auc_he_raw"],
                    "auc_he_raw_mean3": sdf["auc_he_raw"].mean(),
                    "auc_he_raw_sd3": sdf["auc_he_raw"].std(ddof=1),
                    "auc_bp_main": m0["auc_bp"],
                    "auc_bp_mean3": sdf["auc_bp"].mean(),
                    "auc_bp_sd3": sdf["auc_bp"].std(ddof=1),
                    "auc_aj_main": m0["auc_aj"],
                    "auc_aj_mean3": sdf["auc_aj"].mean(),
                    "auc_aj_sd3": sdf["auc_aj"].std(ddof=1),
                    "brier_bp_mean3": sdf["brier_bp"].mean(),
                    "brier_aj_mean3": sdf["brier_aj"].mean(),
                    "aux_rna_rho_mean3": sdf["aux_rna_rho"].mean(),
                })

            # Also add standalone RNA teacher rows & clinical-only / FR-MIL / StRoMA reference rows
            ref_base = df_oof.loc[
                df_oof.grouping.eq(grouping) & df_oof.arm.eq("A_HE_only") & df_oof.seed.eq(main_seed)
            ].copy()
            if stratum == "anatomy_pT1_T2":
                ref_base = ref_base[ref_base.pT_anatomic.isin([1, 2])]
            ref_base = ref_base.sort_values("case_id")
            y = ref_base.pN_plus.to_numpy(dtype=int)
            cids = ref_base.case_id.to_numpy()
            bp_df = arch_lookup[grouping]["biopsy_proxy"].loc[cids]
            sp_df = arch_lookup[grouping]["specimen_ajcc8"].loc[cids]
            for ref_name, he_val, bp_val, aj_val in [
                ("REF_clinical_only", np.nan, bp_df["clinical"].to_numpy(), sp_df["clinical"].to_numpy()),
                ("REF_RNA_4gene_only", ref_base["true_rna_4gene"].to_numpy(), bp_df["clinical_RNA"].to_numpy(), sp_df["clinical_RNA"].to_numpy()),
                ("REF_RNA_txwide_only", ref_base["true_rna_txwide"].to_numpy(), np.nan, np.nan),
                ("REF_archived_StRoMA", bp_df["stroma_score"].to_numpy(), bp_df["clinical_StRoMA"].to_numpy(), sp_df["clinical_StRoMA"].to_numpy()),
                ("REF_archived_FRMIL", bp_df["frmil_standalone_probability_calibrated"].to_numpy(), bp_df["clinical_FRMIL"].to_numpy(), sp_df["clinical_FRMIL"].to_numpy()),
            ]:
                summary_rows.append({
                    "grouping": grouping,
                    "stratum": stratum,
                    "N": int(len(y)),
                    "pN_pos": int(y.sum()),
                    "arm": ref_name,
                    "auc_he_cal_main": np.nan if np.all(np.isnan(he_val)) else compute_auc(y, he_val),
                    "auc_he_cal_mean3": np.nan,
                    "auc_he_cal_sd3": np.nan,
                    "auc_he_raw_main": np.nan if ref_name != "REF_archived_FRMIL" else compute_auc(y, bp_df["frmil_logit_raw"].to_numpy()),
                    "auc_he_raw_mean3": np.nan,
                    "auc_he_raw_sd3": np.nan,
                    "auc_bp_main": np.nan if np.all(np.isnan(bp_val)) else compute_auc(y, bp_val),
                    "auc_bp_mean3": np.nan,
                    "auc_bp_sd3": np.nan,
                    "auc_aj_main": np.nan if np.all(np.isnan(aj_val)) else compute_auc(y, aj_val),
                    "auc_aj_mean3": np.nan,
                    "auc_aj_sd3": np.nan,
                    "brier_bp_mean3": np.nan if np.all(np.isnan(bp_val)) else float(np.mean((y - bp_val) ** 2)),
                    "brier_aj_mean3": np.nan if np.all(np.isnan(aj_val)) else float(np.mean((y - aj_val) ** 2)),
                    "aux_rna_rho_mean3": np.nan,
                })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SANDBOX / "ablation_summary.tsv", sep="\t", index=False, na_rep="NA")

    # --- 2. Same-patient paired Delta-AUC contrasts ---
    contrasts = [
        ("B1_aux_4gene_L025",  "A_HE_only"),
        ("B1_aux_4gene_L050",  "A_HE_only"),
        ("C1_shuf_4gene_L025", "A_HE_only"),
        ("C1_shuf_4gene_L050", "A_HE_only"),
        ("B1_aux_4gene_L025",  "C1_shuf_4gene_L025"),
        ("B1_aux_4gene_L050",  "C1_shuf_4gene_L050"),
        ("B2_aux_txwide_L025", "A_HE_only"),
        ("B2_aux_txwide_L050", "A_HE_only"),
        ("C2_shuf_txwide_L025","A_HE_only"),
        ("C2_shuf_txwide_L050","A_HE_only"),
        ("B2_aux_txwide_L025", "C2_shuf_txwide_L025"),
        ("B2_aux_txwide_L050", "C2_shuf_txwide_L050"),
        ("A_HE_only",          "D1_distill_4gene"),
        ("A_HE_only",          "D2_distill_txwide"),
        ("B1_aux_4gene_L025",  "D1_distill_4gene"),
        ("B2_aux_txwide_L025", "D2_distill_txwide"),
    ]
    paired_rows = []
    for grouping in GROUPINGS:
        parent = df_oof.loc[df_oof.grouping.eq(grouping) & df_oof.arm.eq("A_HE_only") & df_oof.seed.eq(main_seed)]
        fold_sizes = {int(f): (len(g), len(parent) - len(g)) for f, g in parent.groupby("outer_fold")}

        for stratum in ("all_pT1_T4", "anatomy_pT1_T2"):
            sub_all = df_oof.loc[df_oof.grouping.eq(grouping)].copy()
            if stratum == "anatomy_pT1_T2":
                sub_all = sub_all[sub_all.pT_anatomic.isin([1, 2])]
            ref_meta = sub_all.loc[sub_all.arm.eq("A_HE_only") & sub_all.seed.eq(main_seed)].sort_values("case_id")
            y = ref_meta.pN_plus.to_numpy(dtype=int)
            sites = ref_meta.TSS.to_numpy(dtype=str)
            folds_arr = ref_meta.outer_fold.to_numpy(dtype=int)
            boot = high_boot_groups(sites, np.random.default_rng(20261128), 800)

            for eval_col, eval_label in [
                ("standalone_prob", "standalone_HE_cal"),
                ("raw_logit", "standalone_HE_raw"),
                ("prob_biopsy_proxy", "clinical_biopsy_proxy"),
                ("prob_specimen_ajcc8", "clinical_specimen_ajcc8"),
            ]:
                # Pivot by seed -> arm -> aligned array
                by_seed = {}
                for s in seeds:
                    piv = sub_all.loc[sub_all.seed.eq(s)].pivot(index="case_id", columns="arm", values=eval_col).loc[ref_meta.case_id]
                    by_seed[s] = piv

                for arm_a, arm_b in contrasts:
                    # 3-seed deltas
                    d_seeds = []
                    for s in seeds:
                        va = by_seed[s][arm_a].to_numpy(dtype=float)
                        vb = by_seed[s][arm_b].to_numpy(dtype=float)
                        d_seeds.append(compute_auc(y, va) - compute_auc(y, vb))
                    # Primary seed detailed inference + 3-seed averaged score inference
                    va_m = by_seed[main_seed][arm_a].to_numpy(dtype=float)
                    vb_m = by_seed[main_seed][arm_b].to_numpy(dtype=float)
                    # Also ensemble/mean across 3 seeds per patient (reduces seed noise for paired comparison!)
                    va_3 = np.mean([by_seed[s][arm_a].to_numpy(dtype=float) for s in seeds], axis=0)
                    vb_3 = np.mean([by_seed[s][arm_b].to_numpy(dtype=float) for s in seeds], axis=0)

                    auc_a = compute_auc(y, va_m)
                    auc_b = compute_auc(y, vb_m)
                    delta_m = auc_a - auc_b
                    draws = [compute_auc(y[ix], va_m[ix]) - compute_auc(y[ix], vb_m[ix]) for ix in boot]
                    lo, hi, pv, nb = ci_boot(draws, delta_m)
                    ov = corrected_cv(y, vb_m, va_m, folds_arr, fold_sizes)

                    # Per-fold deltas on primary seed AND on 3-seed-averaged score
                    fold_deltas_m = []
                    fold_deltas_3 = []
                    for f in range(1, 6):
                        mf = folds_arr == f
                        dm = compute_auc(y[mf], va_m[mf]) - compute_auc(y[mf], vb_m[mf])
                        d3 = compute_auc(y[mf], va_3[mf]) - compute_auc(y[mf], vb_3[mf])
                        fold_deltas_m.append(dm)
                        fold_deltas_3.append(d3)

                    # Cluster bootstrap & overlap t on 3-seed-averaged predictions
                    delta_3ens = compute_auc(y, va_3) - compute_auc(y, vb_3)
                    draws_3 = [compute_auc(y[ix], va_3[ix]) - compute_auc(y[ix], vb_3[ix]) for ix in boot]
                    lo3, hi3, pv3, _ = ci_boot(draws_3, delta_3ens)
                    ov3 = corrected_cv(y, vb_3, va_3, folds_arr, fold_sizes)

                    paired_rows.append({
                        "grouping": grouping,
                        "stratum": stratum,
                        "eval_mode": eval_label,
                        "contrast": f"{arm_a} - {arm_b}",
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "auc_a_main": auc_a,
                        "auc_b_main": auc_b,
                        "delta_main": delta_m,
                        "delta_mean3": float(np.mean(d_seeds)),
                        "delta_sd3": float(np.std(d_seeds, ddof=1)),
                        "cluster_ci_low_main": lo,
                        "cluster_ci_high_main": hi,
                        "cluster_p_main": pv,
                        "overlap_fold_mean_main": ov["delta_auc_fold_mean"],
                        "overlap_ci_low_main": ov["train_overlap_ci_low"],
                        "overlap_ci_high_main": ov["train_overlap_ci_high"],
                        "overlap_p_main": ov["train_overlap_p"],
                        "pos_folds_main": int(sum(np.isfinite(x) and x > 0 for x in fold_deltas_m)),
                        "valid_folds": int(sum(np.isfinite(x) for x in fold_deltas_m)),
                        "fold_deltas_main": ",".join(f"{x:+.4f}" if np.isfinite(x) else "NA" for x in fold_deltas_m),
                        "delta_3seed_ens": delta_3ens,
                        "cluster_ci_low_3ens": lo3,
                        "cluster_ci_high_3ens": hi3,
                        "cluster_p_3ens": pv3,
                        "overlap_ci_low_3ens": ov3["train_overlap_ci_low"],
                        "overlap_ci_high_3ens": ov3["train_overlap_ci_high"],
                        "overlap_p_3ens": ov3["train_overlap_p"],
                        "pos_folds_3ens": int(sum(np.isfinite(x) and x > 0 for x in fold_deltas_3)),
                        "fold_deltas_3ens": ",".join(f"{x:+.4f}" if np.isfinite(x) else "NA" for x in fold_deltas_3),
                    })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(SANDBOX / "ablation_paired_deltas.tsv", sep="\t", index=False, na_rep="NA")

    # --- 3. pT-Stratified Diagnostic (Does H&E mainly read invasion depth pT?) ---
    pt_rows = []
    for grouping in GROUPINGS:
        ref = df_oof.loc[df_oof.grouping.eq(grouping) & df_oof.arm.eq("A_HE_only") & df_oof.seed.eq(main_seed)].sort_values("case_id")
        cids = ref.case_id.to_numpy()
        y = ref.pN_plus.to_numpy(dtype=int)
        pt = ref.pT_anatomic.to_numpy(dtype=int)
        sites = ref.TSS.to_numpy(dtype=str)
        bp_df = arch_lookup[grouping]["biopsy_proxy"].loc[cids]
        sp_df = arch_lookup[grouping]["specimen_ajcc8"].loc[cids]
        boot = high_boot_groups(sites, np.random.default_rng(20261128), 800)

        # Collect predictor vectors (standalone H&E calibrated prob / raw score, or RNA score)
        score_map = {}
        for arm in ["A_HE_only", "B1_aux_4gene_L025", "B2_aux_txwide_L025", "D1_distill_4gene", "D2_distill_txwide"]:
            # Use 3-seed averaged standalone probability (and also record main seed separately)
            sub_a = df_oof.loc[df_oof.grouping.eq(grouping) & df_oof.arm.eq(arm)]
            piv_a = sub_a.pivot(index="case_id", columns="seed", values="standalone_prob").loc[cids]
            score_map[f"{arm}_main"] = piv_a[main_seed].to_numpy(dtype=float)
            score_map[f"{arm}_3ens"] = piv_a.mean(axis=1).to_numpy(dtype=float)

        score_map["archived_FRMIL_standalone"] = bp_df["frmil_standalone_probability_calibrated"].to_numpy(dtype=float)
        score_map["archived_StRoMA_standalone"] = bp_df["stroma_score"].to_numpy(dtype=float)
        score_map["RNA_4gene_standalone"] = ref["true_rna_4gene"].to_numpy(dtype=float)
        score_map["RNA_txwide_standalone"] = ref["true_rna_txwide"].to_numpy(dtype=float)
        score_map["clinical_biopsy_proxy"] = bp_df["clinical"].to_numpy(dtype=float)
        score_map["clinical_specimen_ajcc8"] = sp_df["clinical"].to_numpy(dtype=float)

        # Design matrix for pT-adjusted GLM (pT2, pT3, pT4 dummies + age + male + grade)
        dsub = d.d.loc[cids]
        X_pt_only = sm.add_constant(np.column_stack([(pt == k).astype(float) for k in (2, 3, 4)]))
        X_pt_clin = sm.add_constant(np.column_stack([
            (pt == k).astype(float) for k in (2, 3, 4)
        ] + [
            (dsub["age"].to_numpy(float) - dsub["age"].mean()) / dsub["age"].std(),
            dsub["male"].to_numpy(float),
            (dsub["grade"].to_numpy(float) - dsub["grade"].mean()) / dsub["grade"].std(),
        ]))

        for name, sc in score_map.items():
            auc_all = compute_auc(y, sc)
            auc_t1 = compute_auc(y[pt == 1], sc[pt == 1])
            auc_t2 = compute_auc(y[pt == 2], sc[pt == 2])
            auc_t3 = compute_auc(y[pt == 3], sc[pt == 3])
            auc_t4 = compute_auc(y[pt == 4], sc[pt == 4])
            auc_t12 = compute_auc(y[np.isin(pt, [1, 2])], sc[np.isin(pt, [1, 2])])
            auc_t34 = compute_auc(y[np.isin(pt, [3, 4])], sc[np.isin(pt, [3, 4])])
            w_pt = within_pt_concordance(y, sc, pt)
            w_draws = [within_pt_concordance(y[ix], sc[ix], pt[ix]) for ix in boot]
            w_lo, w_hi, _, _ = ci_boot(w_draws, w_pt)
            # Bootstrap p vs 0.50
            w_arr = np.asarray([x for x in w_draws if np.isfinite(x)])
            w_p = float((1 + np.count_nonzero(np.abs(w_arr - w_pt) >= abs(w_pt - 0.5))) / (len(w_arr) + 1)) if len(w_arr) >= 100 else np.nan
            rho_pt, p_rho_pt = spearmanr(sc, pt)

            # pT-adjusted OR per 1 SD (cluster-robust by TSS)
            z = (sc - np.mean(sc)) / (np.std(sc) if np.std(sc) > 1e-8 else 1.0)
            or_pt = or_pt_lo = or_pt_hi = p_or_pt = np.nan
            or_full = or_full_lo = or_full_hi = p_or_full = np.nan
            if name != "clinical_specimen_ajcc8":
                try:
                    m1 = fit_glm(y, np.column_stack([X_pt_only, z]), sites)
                    ci1 = m1.conf_int()[-1]
                    or_pt, or_pt_lo, or_pt_hi, p_or_pt = float(np.exp(m1.params[-1])), float(np.exp(ci1[0])), float(np.exp(ci1[1])), float(m1.pvalues[-1])
                except Exception:
                    pass
                try:
                    m2 = fit_glm(y, np.column_stack([X_pt_clin, z]), sites)
                    ci2 = m2.conf_int()[-1]
                    or_full, or_full_lo, or_full_hi, p_or_full = float(np.exp(m2.params[-1])), float(np.exp(ci2[0])), float(np.exp(ci2[1])), float(m2.pvalues[-1])
                except Exception:
                    pass

            pt_rows.append({
                "grouping": grouping,
                "model": name,
                "AUC_all_322": auc_all,
                "AUC_within_pT": w_pt,
                "within_pT_ci_low": w_lo,
                "within_pT_ci_high": w_hi,
                "within_pT_p_vs_05": w_p,
                "depth_drop_all_minus_within_pT": auc_all - w_pt,
                "AUC_pT1_n13_4pos": auc_t1,
                "AUC_pT2_n52_27pos": auc_t2,
                "AUC_pT3_n164_118pos": auc_t3,
                "AUC_pT4_n93_76pos": auc_t4,
                "AUC_pT1_T2_n65": auc_t12,
                "AUC_pT3_T4_n257": auc_t34,
                "spearman_rho_with_pT": float(rho_pt),
                "spearman_p_with_pT": float(p_rho_pt),
                "pT_adj_OR_per_SD": or_pt,
                "pT_adj_OR_lo": or_pt_lo,
                "pT_adj_OR_hi": or_pt_hi,
                "pT_adj_OR_p": p_or_pt,
                "pT_clin_adj_OR_per_SD": or_full,
                "pT_clin_adj_OR_lo": or_full_lo,
                "pT_clin_adj_OR_hi": or_full_hi,
                "pT_clin_adj_OR_p": p_or_full,
            })

    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(SANDBOX / "pt_stratified_diagnostic.tsv", sep="\t", index=False, na_rep="NA")
    return summary_df, paired_df, pt_df


def main():
    t_start = time.time()
    SANDBOX.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    d = MODEL.Gate2Data()
    folds = read_archived_folds(d)
    print(f"[init] Verified {len(folds)} archived outer folds (N={len(d.y)}, pos={int(d.y.sum())}, sites={len(set(d.sites))})", flush=True)

    X_bulk, _ = load_or_build_bulk_log2cpm(d)
    teachers = build_all_teachers(d, X_bulk, folds)

    seeds = [int(d.conf["seed"]) + i for i in range(3)]
    tasks = [(g, f, tr, te, inn, s) for (g, f, tr, te, inn, _) in folds for s in seeds]
    workers = min(12, max(1, (os.cpu_count() or 4) - 2))
    print(f"[mil] Running {len(tasks)} outer-fold x seed tasks across {len(ARM_SPECS)} arms with {workers} workers...", flush=True)

    all_rows = []
    with TemporaryDirectory(prefix="path1_feats_") as scratch:
        feats_file = Path(scratch) / "features.npy"
        np.save(feats_file, d.features, allow_pickle=False)
        fields = {k: v for k, v in vars(d).items() if k != "features"}
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(fields, feats_file, teachers),
        ) as pool:
            for done_idx, res in enumerate(pool.map(run_outer_seed_task, tasks), start=1):
                all_rows.extend(res["rows"])
                if done_idx % 5 == 0 or done_idx == len(tasks):
                    print(f"[mil] Completed {done_idx}/{len(tasks)} ({res['grouping']} fold={res['outer_fold']} seed={res['seed']}) elapsed={time.time()-t_start:.1f}s", flush=True)

    df_oof = pd.DataFrame(all_rows)
    expected_n = len(GROUPINGS) * len(seeds) * len(d.y) * len(ARM_SPECS)
    assert len(df_oof) == expected_n, f"Expected {expected_n} rows, got {len(df_oof)}"
    df_oof.sort_values(["grouping", "seed", "arm", "case_id"]).to_csv(
        SANDBOX / "ablation_oof.tsv", sep="\t", index=False, na_rep="NA"
    )
    print(f"[eval] Saved ablation_oof.tsv ({len(df_oof)} rows). Computing statistical summaries...", flush=True)

    summary_df, paired_df, pt_df = compute_all_summaries(df_oof, d, seeds)
    print(f"[DONE] Total elapsed {time.time()-t_start:.1f}s", flush=True)

    print("\n=== QUICK VIEW: TSS ALL-STAGE (N=322) SINGLE-ARM SUMMARY ===")
    cols_s = ["arm", "auc_he_cal_main", "auc_he_cal_mean3", "auc_he_cal_sd3", "auc_bp_mean3", "auc_aj_mean3", "aux_rna_rho_mean3"]
    print(summary_df.query("grouping == 'TSS' and stratum == 'all_pT1_T4'")[cols_s].to_string(index=False))

    print("\n=== QUICK VIEW: TSS ALL-STAGE STANDALONE H&E PAIRED DELTAS ===")
    cols_p = ["contrast", "delta_main", "delta_mean3", "delta_sd3", "cluster_ci_low_main", "cluster_ci_high_main", "cluster_p_main", "overlap_p_main", "pos_folds_main", "delta_3seed_ens", "cluster_p_3ens", "overlap_p_3ens", "pos_folds_3ens"]
    print(paired_df.query("grouping == 'TSS' and stratum == 'all_pT1_T4' and eval_mode == 'standalone_HE_cal'")[cols_p].to_string(index=False))

    print("\n=== QUICK VIEW: TSS pT-STRATIFIED DIAGNOSTIC ===")
    cols_t = ["model", "AUC_all_322", "AUC_within_pT", "within_pT_ci_low", "within_pT_ci_high", "AUC_pT1_n13_4pos", "AUC_pT2_n52_27pos", "AUC_pT3_n164_118pos", "AUC_pT4_n93_76pos", "spearman_rho_with_pT", "pT_adj_OR_per_SD", "pT_adj_OR_p"]
    print(pt_df.query("grouping == 'TSS'")[cols_t].to_string(index=False))


if __name__ == "__main__":
    main()
