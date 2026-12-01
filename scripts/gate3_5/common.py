"""Shared I/O and frozen scoring for the Gate 3–5 express run."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / '00_shared_tools'
WORK = ROOT / 'metadata/gate3_5'
INPUTS = WORK / 'inputs'
RESULTS = ROOT / 'results'
PLOT = ROOT / 'plot_data'
SCOUT = ROOT / 'metadata/stage1_manifest.json'
SPEC = RESULTS / 'gate2_frozen_score_spec.json'
SPEC_HASH = '4ac973a6c0cdbad75c8e852b27ea31885b007a53ba4fe69a9fa88125feeb809f'
PLAN = ROOT / 'metadata/plan_versions/LOCKED_MASTER_PLAN_v1.md'
SMC = ['MYH11', 'DES', 'CNN1', 'ACTA2']
HOUSE = ['GAPDH', 'ACTB', 'PPIA']
CAF = ['COL11A1', 'FAP', 'PDPN', 'LOXL2']
COHORTS = {'GSE62254':'GPL570', 'GSE84437':'GPL6947', 'GSE13861':'GPL6884'}

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    digest = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def freeze():
    if sha(SPEC) != SPEC_HASH:
        raise RuntimeError('Frozen score specification hash mismatch')
    spec = load(SPEC)
    if sha(PLAN) != spec['lock_plan_sha256']:
        raise RuntimeError('Frozen plan hash mismatch')
    return spec

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def tsv(path, data, **kwargs):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    pd.DataFrame(data).to_csv(tmp, sep='\t', index=False, na_rep='NA', **kwargs)
    tmp.replace(path)

def external_score(genes, spec):
    formula = spec['frozen_scoring']
    anchor = formula['required_candidate_rank_anchor']
    rank = rankdata(genes[anchor], method='average', axis=1, nan_policy='propagate')
    t = pd.DataFrame((rank-1)/(len(anchor)-1), index=genes.index, columns=anchor)
    z = (t - pd.Series(formula['mean_by_gene']))/pd.Series(formula['SD_by_gene'])
    value = (z[spec['selected_genes']] @ pd.Series(spec['signed_weights'])
             - formula['axis_center']) / formula['axis_SD']
    return value, t

def zscore(frame):
    return (frame-frame.mean())/frame.std(ddof=1).replace(0, np.nan)

def weighted_axis(frame, spec):
    z = zscore(frame[CAF])
    return z @ pd.Series(spec['signed_weights'])

def official(log, *args):
    command = [sys.executable, str(SHARED/'audit_calculation_and_design_sanity.py'), *map(str,args)]
    result = subprocess.run(command, capture_output=True, text=True)
    Path(log).write_text(result.stdout+result.stderr)
    return result.returncode

def t_stage(series):
    return pd.to_numeric(series.astype(str).str.extract(r'^\s*(?:p?T)?([1-4])(?:[a-d])?\s*$', flags=2)[0],
                         errors='coerce')

def n_stage(series):
    return pd.to_numeric(series.astype(str).str.extract(r'^\s*(?:p?N)?([0-3])(?:[a-c]|\(i[+-]\))?\s*$',flags=2)[0],
                         errors='coerce').map({0:0,1:1,2:1,3:1})

def male(series):
    return series.astype(str).str.strip().str.lower().map({'m':1, 'male':1, 'f':0, 'female':0})

def residual(x, design):
    d = np.column_stack((np.ones(len(x)), np.asarray(design)))
    return np.asarray(x) - d @ np.linalg.lstsq(d, x, rcond=None)[0]

def contrasts_summary(effects, family, *, seed=741):
    from scipy import stats
    v = np.asarray(effects)
    v = v[np.isfinite(v)]
    info = {'family':family, 'N_independent':len(v)}
    if len(v)<3 or np.all(v==0):
        return {**info, 'status':'NOT_ESTIMABLE_NA', 'effect':float(np.median(v)) if len(v) else np.nan}
    b = np.random.default_rng(seed).choice(v, size=(5000, len(v)), replace=True)
    low, high = np.quantile(np.median(b,axis=1), [.025,.975])
    test = stats.wilcoxon(v, method='exact' if not np.any(v==0) else 'auto')
    return {**info, 'status':'ESTIMATED', 'effect':float(np.median(v)), 'ci_low':low,'ci_high':high,
            'p_value':test.pvalue, 'positive':int((v>0).sum()), 'negative':int((v<0).sum())}
