"""Refit the authorized MIL seed comparisons on the archived Gate 2 splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

# Import PyTorch before the scientific stack in the local ARM environment.
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pandas as pd
from scipy.special import expit

import gate2_prepare as prep

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNTIME = ROOT / "metadata/gate2/runtime"
WORK = ROOT / "metadata/r1_a2/mil_folds"
BASELINES = ("biopsy_proxy", "specimen_ajcc8", "specimen_source")
GROUPINGS = ("TSS", "patient")
DATA = MODEL = TOKEN = None


class AttentionMIL(nn.Module):
    """Ilse et al. gated pooling of projected tiles with a linear bag logit."""

    def __init__(self, in_dim, width):
        super().__init__()
        self.project = nn.Linear(in_dim, width)
        self.attention_value = nn.Linear(width, width, bias=False)
        self.attention_gate = nn.Linear(width, width, bias=False)
        self.attention_score = nn.Linear(width, 1, bias=False)
        self.bag_head = nn.Linear(width, 1)

    def forward(self, features, valid):
        tiles = self.project(features).relu()
        gated = self.attention_value(tiles).tanh() * self.attention_gate(tiles).sigmoid()
        weights = self.attention_score(gated).squeeze(-1)
        weights = weights.masked_fill(~valid, -torch.inf).softmax(dim=1)
        return self.bag_head((weights.unsqueeze(-1) * tiles).sum(dim=1)).squeeze(-1)


def train_partition(d, train, test, seed, include_frmil):
    fr_cfg, st_cfg = d.conf["frmil"], d.conf["stroma"]
    width, size, batch = (fr_cfg[key] for key in ("hidden_dim", "max_tiles", "batch_cases"))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    models = {}
    if include_frmil:
        # Match the order of initializers in Gate 2. The StRoMA model is never fitted.
        MODEL.STROMA.StRoMAModel(d.features.shape[-1], **{
            key: st_cfg[key] for key in ("d_model", "nhead", "dim_ff", "dropout")
        })
        models["FRMIL"] = MODEL.FRMIL.FRMILBagNet(in_dim=d.features.shape[-1], hidden_dim=width)
    torch.manual_seed(seed)
    models["ABMIL"] = AttentionMIL(d.features.shape[-1], width)

    mu, sd = MODEL.tile_scaler(d, train)
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=fr_cfg["lr"], weight_decay=1e-4)
                  for name, net in models.items()}
    class_weight = (d.y[train] == 0).sum() / (d.y[train] == 1).sum()
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([class_weight], dtype=torch.float32))
    for epoch in range(fr_cfg["epochs"]):
        shuffled = rng.permutation(train)
        for start in range(0, len(train), batch):
            cases = shuffled[start:start + batch]
            features, _, valid = MODEL.tile_batch(d, cases, size, rng)
            # Gate 2 consumed a beta draw for StRoMA mixup after sampling each batch.
            if epoch < st_cfg["epochs"] and len(cases) > 1:
                rng.beta(st_cfg["mixup_alpha"], st_cfg["mixup_alpha"])
            x = torch.from_numpy((features - mu) / sd)
            target = torch.as_tensor(d.y[cases], dtype=torch.float32)
            for name, net in models.items():
                optimizers[name].zero_grad(set_to_none=True)
                if name == "ABMIL":
                    loss = bce(net(x, valid), target)
                else:
                    logits, instance, pooled = MODEL.frmil_forward(net, x, valid)
                    loss = bce(logits, target) + 0.5 * bce(instance, target)
                    positive = target == 1
                    if positive.any() and (~positive).any():
                        norm = pooled.norm(p=2, dim=1)
                        loss = loss + 0.25 * F.relu(fr_cfg["margin_tau"] - (
                            norm[positive].mean() - norm[~positive].mean()))
                loss.backward()
                optimizers[name].step()

    output = {name: [] for name in models}
    for net in models.values():
        net.eval()
    with torch.no_grad():
        for start in range(0, len(test), batch):
            features, _, valid = MODEL.tile_batch(d, test[start:start + batch], size)
            x = torch.from_numpy((features - mu) / sd)
            for name, net in models.items():
                logits = net(x, valid) if name == "ABMIL" else MODEL.frmil_forward(net, x, valid)[0]
                output[name].extend(logits.numpy().astype(float))
    assert all(np.isfinite(values).all() for values in output.values())
    return {name: np.asarray(values) for name, values in output.items()}


def read_archived_folds(d):
    path = RESULTS / "gate2_fold_assignments.tsv"
    recorded = pd.read_csv(path, sep="\t")
    cases = d.d.assign(TSS=d.sites).loc[:, ["TSS", "pN_plus"]]
    joined = recorded.join(cases, on="case_id", rsuffix="_cached", validate="m:1")
    assert joined["pN_plus"].eq(joined["pN_plus_cached"]).all()
    assert joined["TSS"].eq(joined["TSS_cached"]).all()
    assert not recorded.duplicated(["grouping", "outer_fold", "case_id"]).any()
    assert len(d.y) == 322 and int(d.y.sum()) == 225 and len(set(d.sites)) == 22
    assert d.features.shape == (322, 512, 1536)
    all_members = set(d.all)
    for grouping in GROUPINGS:
        grouping_rows = recorded[recorded.grouping.eq(grouping)]
        assert set(grouping_rows.outer_fold) == set(range(1, 6))
        outer = grouping_rows[grouping_rows.assignment.eq("outer_test")]
        assert outer.case_id.is_unique and set(outer.case_id) == set(d.ids)
        for fold, rows in grouping_rows.groupby("outer_fold"):
            checkpoint = json.loads((RESULTS / f"gate2_models/{grouping}_{fold}.json").read_text())
            assert set(rows.case_id) == set(d.ids)
            assert set(rows.inner_fold) == {0, 1, 2, 3}
            assert rows.assignment.eq("outer_test").eq(rows.inner_fold.eq(0)).all()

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
            assert all(np.ptp(d.y[ix]) == 1 for pair in [(train, test), *inner] for ix in pair)
            yield grouping, int(fold), train, test, inner


def fit_outer(task):
    grouping, fold, train, test, inner, seed = task
    output = WORK / f"{grouping}_{fold}_{seed}.json"
    if output.exists():
        old = json.loads(output.read_text())
        if old["input_token"] != TOKEN:
            raise ValueError(f"Provenance mismatch for existing {output.name}")
        return old
    torch.set_num_threads(1)
    d = DATA
    partition_seed = seed + 1000 * fold + (10000 if grouping == "TSS" else 0)
    include_frmil = seed != d.conf["seed"]
    inner_oof = {name: np.full(len(d.y), np.nan) for name in (("ABMIL", "FRMIL") if include_frmil else ("ABMIL",))}
    for i, (training, validation) in enumerate(inner, start=1):
        logits = train_partition(d, training, validation, partition_seed + i * 53, include_frmil)
        for name, scores in logits.items():
            inner_oof[name][validation] = scores
    outer_raw = train_partition(d, train, test, partition_seed + 15, include_frmil)
    payload = {"input_token": TOKEN, "grouping": grouping, "outer_fold": fold, "seed": seed,
               "train_ids_sha256": MODEL.sha_members(d.ids[train]),
               "test_ids_sha256": MODEL.sha_members(d.ids[test]), "temperature_fit_n": len(train),
               "temperatures": {}, "predictions": []}
    for name, logits in outer_raw.items():
        tr_raw = inner_oof[name][train]
        assert np.isfinite(tr_raw).all() and np.isnan(inner_oof[name][test]).all()
        temperature = MODEL.FRMIL._fit_temperature(tr_raw, d.y[train])
        assert np.isfinite(temperature) and temperature > 0
        payload["temperatures"][name] = temperature
        tr_score, test_score = tr_raw / temperature, logits / temperature
        for baseline in BASELINES:
            x_train, names = MODEL.Gate2Data.clinical_design(d, train, baseline)
            x_test, _ = MODEL.Gate2Data.clinical_design(d, test, baseline)
            model = MODEL.fit_logistic(np.column_stack([x_train, tr_score]), d.y[train], [*names, name])
            fused = MODEL.predict(model, np.column_stack([x_test, test_score]))
            for i, case in enumerate(test):
                payload["predictions"].append({
                    "grouping": grouping, "outer_fold": fold, "seed": seed, "baseline": baseline,
                    "case_id": d.ids[case], "model": f"clinical_{name}", "score_raw": logits[i],
                    "standalone_probability": float(expit(test_score[i])), "probability": fused[i],
                })
    prep.save_json(output, payload)
    return payload


def load_original(runners):
    # The archived source expects a server-side sibling for runner imports.
    # Redirect its dependency lookup without modifying the source or cached inputs.
    with TemporaryDirectory(prefix="r1_a2_gate2_") as scratch:
        shared = Path(scratch) / "00_shared_tools"
        shared.mkdir()
        (shared / "breakthrough_runners").symlink_to(runners, target_is_directory=True)
        prep.ROOT, prep.RT, prep.RES = Path(scratch) / "project", RUNTIME, RESULTS
        import gate2_model as original
    prep.ROOT = ROOT
    return original


def initialize_worker(runners, data_fields, features_file, token):
    global DATA, MODEL, TOKEN
    MODEL = load_original(runners)
    DATA = SimpleNamespace(**data_fields, features=np.load(features_file, mmap_mode="r", allow_pickle=False))
    TOKEN = token


def main():
    global MODEL, TOKEN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runners", type=Path, default=ROOT.parent / "00_shared_tools/breakthrough_runners")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    names = ("23_run_FRMIL_WSI_BagClassifier.py", "45_run_StRoMA_WSI_StiffnessRegressor.py")
    runners = args.runners.resolve()
    if not all((runners / name).is_file() for name in names):
        parser.error(f"Required runner modules are missing under {runners}")
    MODEL = load_original(runners)

    paths = [Path(__file__), ROOT / "scripts/gate2_model.py", ROOT / "scripts/gate2_prepare.py",
             RUNTIME / "analysis_frame.tsv", RUNTIME / "model_tiles.npz",
             *(RESULTS / name for name in ("gate2_preanalysis_config.json", "gate2_fold_assignments.tsv",
                                           "gate2_oof_wide.tsv")),
             *(runners / name for name in names), *sorted((RESULTS / "gate2_models").glob("*.json"))]
    hashes = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name): prep.file_sha(p) for p in paths}
    receipt = ROOT / "metadata/gate3_5/gate3_5_sync_readback.json"
    if receipt.is_file():
        archived = json.loads(receipt.read_text())["artifacts_sha256"]
        for key in hashes.keys() & archived.keys():
            assert archived[key]["sha256"] == hashes[key], f"Archived hash mismatch for {key}"
    TOKEN = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    data = MODEL.Gate2Data()
    seeds = [data.conf["seed"] + i for i in range(3)]
    tasks = [(*fold, seed) for fold in read_archived_folds(data) for seed in seeds]
    WORK.mkdir(parents=True, exist_ok=True)
    prep.save_json(WORK.parent / "mil_training_spec.json", {
        "input_token": TOKEN, "source_sha256": hashes, "seeds": seeds, "n_cases": len(data.y),
        "n_fits_outer_seed": len(tasks), "n_sites": len(set(data.sites)),
        "runtime": {"os": os.uname().sysname, "torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu"},
        "ABMIL": "Linear 1536 to 48 plus ReLU, tanh times sigmoid attention, masked softmax, linear bag logit; class-weighted bag BCE",
        "schedule": "Gate 2 torch/NumPy seed offsets, 20 epochs, AdamW, 12 cases, train-only normalization, archived 512-to-128 tile sampling",
        "FRMIL_main_seed": "reuse archived predictions; no refit",
        "partition_protocol": "exact archived 5 outer and 3 inner folds, verified against Gate 2 membership hashes",
    })
    print(f"Verified {len(tasks)} archived fold and seed combinations", flush=True)
    rows = []
    with TemporaryDirectory(prefix="r1_a2_features_") as scratch:
        features = Path(scratch) / "features.npy"
        np.save(features, data.features, allow_pickle=False)
        fields = {k: v for k, v in vars(data).items() if k != "features"}
        del data
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(runners, fields, features, TOKEN)) as pool:
            for result in pool.map(fit_outer, tasks):
                print(result["grouping"], result["outer_fold"], result["seed"], flush=True)
                rows.extend(result["predictions"])
    data = pd.DataFrame(rows)
    keys = ["grouping", "outer_fold", "seed", "baseline", "case_id", "model"]
    assert not data.duplicated(keys).any() and len(data) == 2 * 3 * 322 * 5
    output = ROOT / "plot_data/r1_a2_mil_oof.tsv"
    temporary = WORK / "oof.tmp"
    data.sort_values(keys).to_csv(temporary, sep="\t", index=False)
    temporary.replace(output)


if __name__ == "__main__":
    main()
