from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import chain
import hashlib, importlib.util, json, math, multiprocessing, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.nn import functional as F

from gate2_prepare import ROOT, RT, RES, PLATFORMS, SMC, NEG, PLEIO, file_sha, utc, save_json

RUNNERS=ROOT.parent/"00_shared_tools/breakthrough_runners"
OUT=RES/"gate2_models"
DATA=None
STANDARD_LIMIT=1e-8

def import_runner(name, basename):
    spec=importlib.util.spec_from_file_location(name,RUNNERS/basename)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

STROMA=import_runner("stroma45","45_run_StRoMA_WSI_StiffnessRegressor.py")
FRMIL=import_runner("frmil23","23_run_FRMIL_WSI_BagClassifier.py")

def standardize(x):
    mu=np.asarray(x).mean(0)
    sd=np.asarray(x).std(0)
    sd=np.where(sd>STANDARD_LIMIT,sd,1.)
    return mu,sd

def sha_members(a):
    return hashlib.sha256("\n".join(sorted(map(str,a))).encode()).hexdigest()

class Gate2Data:
    def __init__(self):
        self.d=pd.read_csv(RT/"analysis_frame.tsv",sep="\t",index_col="case_id")
        self.conf=json.loads((RES/"gate2_preanalysis_config.json").read_text())
        self.genes=list(self.conf["shared_rank_panel"])
        self.Xgene=(rankdata(self.d[self.genes].to_numpy(),axis=1,method="average")-1)/(len(self.genes)-1)
        self.age=self.d["age"].to_numpy()
        self.male=self.d["male"].to_numpy()
        self.grade=self.d["grade"].to_numpy()
        self.pt=self.d["pT_anatomic"].to_numpy()
        self.source_t=self.d["pT_source"].to_numpy()
        self.y=self.d["pN_plus"].to_numpy(dtype=np.int8)
        self.sites=self.d["TSS"].to_numpy(dtype=str)
        self.ids=self.d.index.to_numpy(dtype=str)
        self.SMC=self.d[SMC].to_numpy()
        self.purity=self.d["purity"].to_numpy()
        with np.load(RT/"model_tiles.npz",allow_pickle=False) as values:
            self.features=values["feats"]
            self.coords=values["coords"]
            self.lengths=values["lengths"]
            assert np.array_equal(values["case_ids"],self.ids)
        self.tile_mu=np.vstack([self.features[i,:m].mean(0,dtype=np.float64) for i,m in enumerate(self.lengths)])
        self.tile_var=np.vstack([self.features[i,:m].var(0,dtype=np.float64) for i,m in enumerate(self.lengths)])
        self.all=np.arange(len(self.y))
        self.technical=np.array([np.linalg.norm(self.features[i,:m],axis=1).mean() for i,m in enumerate(self.lengths)])

    def clinical_design(self, idx, mode):
        base=[self.age[idx],self.male[idx]]
        cols=["age","male"]
        if mode!="shared_external":
            base.append(self.grade[idx]);cols.append("histologic_grade_ordinal")
        if mode!="biopsy_proxy":
            t=self.source_t[idx] if mode=="specimen_source" else self.pt[idx]
            base.extend(t==k for k in (2,3,4));cols.extend(f"pT{k}" for k in (2,3,4))
        return np.column_stack(base).astype(float),cols

def make_folds(d, members, how, k, seed):
    groups=d.ids if how=="patient" else d.sites
    labels=d.y+2*np.isin(d.pt,[1,2])
    for kk in range(min(k,len(set(groups[members]))),1,-1):
        for j in range(8):
            split=StratifiedGroupKFold(kk,shuffle=True,random_state=seed+j)
            with np.errstate(all="ignore"):
                result=[(members[a],members[b]) for a,b in split.split(members,labels[members],groups[members])]
            if all(len(set(d.y[a]))==2 and len(set(d.y[b]))==2 for a,b in result):
                for a,b in result: assert not set(groups[a])&set(groups[b])
                assert sorted(chain.from_iterable(b.tolist() for _,b in result))==sorted(members.tolist())
                return result
    raise ValueError("No complete case grouped split with both outcomes: "+how)

def residual(D, x):
    return x-D@np.linalg.lstsq(D,x,rcond=None)[0]

def standard_dot(x,y):
    x=x-x.mean(0)
    y=y-y.mean()
    den=np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y))
    return np.divide(x.T@y,den,out=np.zeros(x.shape[1]),where=den>STANDARD_LIMIT)

def optical_oof(d, indices, how, seed):
    selector_folds=make_folds(d,indices,how,3,seed)
    oof=np.full((d.y.size,len(d.genes)),np.nan)
    for i,j in selector_folds:
        mu,sd=standardize(d.tile_mu[i])
        A=(d.tile_mu[i]-mu)/sd
        B=(d.tile_mu[j]-mu)/sd
        y=d.Xgene[i]
        baseline=y.mean(0)
        gram=(A@A.T)/A.shape[1]+np.eye(len(A))
        oof[j]=baseline+((B@A.T)/A.shape[1])@np.linalg.solve(gram,y-baseline)
    assert np.isfinite(oof[indices]).all()
    r=[]
    for a,b in zip(oof[indices].T,d.Xgene[indices].T):
        v=spearmanr(a,b).statistic if np.ptp(a)>STANDARD_LIMIT and np.ptp(b)>STANDARD_LIMIT else np.nan
        r.append(float(v) if np.isfinite(v) else None)
    return r

def select_axis(d, idx, how, seed):
    mu,sd=standardize(d.Xgene[idx])
    SMC_mean,SMC_sd=standardize(d.SMC[idx])
    smc=((d.SMC[idx]-SMC_mean)/SMC_sd).mean(1)
    des=np.column_stack([np.ones(len(idx)),*(d.pt[idx]==k for k in (2,3,4)),smc,d.purity[idx]])
    z=(d.Xgene[idx]-mu)/sd
    rX=residual(des,z)
    rY=residual(des,d.y[idx].astype(float))
    eff=standard_dot(rX,rY)
    rhos=optical_oof(d,idx,how,seed)
    valid=np.flatnonzero(rX.std(0)>STANDARD_LIMIT)
    eligible=[j for j in valid if rhos[j] is not None and rhos[j]>=d.conf["optical_screen_rho"]]
    support=eligible if len(eligible)>=3 else list(valid)
    selected=sorted(support,key=lambda j:(-abs(eff[j]),d.genes[j]))[:4]
    if len(selected)<3: raise ValueError("Fewer than three estimable prespecified signed genes in a training partition")
    scaled=rX[:,selected]/rX[:,selected].std(0)
    # The ridge term stabilizes the joint deconfounded partial-regression weights.
    w=np.linalg.solve(scaled.T@scaled+0.15*len(idx)*np.eye(len(selected)),scaled.T@rY)
    # Convert residual-SD coefficients to portable training Z-scale coefficients.
    w=w/rX[:,selected].std(0)
    if np.linalg.norm(w,ord=1)<STANDARD_LIMIT: raise ValueError("Degenerate joint signed axis")
    w=w/np.linalg.norm(w,ord=1)
    combined=z[:,selected]@w
    cm,cs=standardize(combined)
    assert np.all(np.isfinite(w)) and np.std(combined)>1e-8
    return {"genes":[d.genes[j] for j in selected],"indices":[int(j) for j in selected],
            "weights":w.tolist(),"rank_means":mu.tolist(),"rank_SDs":sd.tolist(),
            "axis_center":float(cm),"axis_SD":float(cs),"past_rank_support":d.genes,
            "smc_training_means":SMC_mean.tolist(),"smc_training_sds":SMC_sd.tolist(),
            "train_n":len(idx),"train_ids_sha256":sha_members(d.ids[idx]),
            "train_grouping":how,
            "fallback_signed_composite":len(eligible)<3,"n_single_genes_above_optical_cutoff":len(eligible),
            "screen":[{"gene":g,"partial_r_train":float(e),"optical_rho_train_oof":r,
                       "selected":i in selected,"training_group":how} for i,(g,e,r) in enumerate(zip(d.genes,eff,rhos))]}

def score_axis(d, idx, f):
    columns=f["indices"]
    z=(d.Xgene[idx]-np.array(f["rank_means"]))/np.array(f["rank_SDs"])
    return (z[:,columns]@np.asarray(f["weights"])-f["axis_center"])/f["axis_SD"]

def tile_scaler(d, idx):
    n=d.lengths[idx].astype(float)
    mu=np.average(d.tile_mu[idx],axis=0,weights=n)
    var=np.average(d.tile_var[idx]+(d.tile_mu[idx]-mu)**2,axis=0,weights=n)
    return mu.astype("float32"),np.sqrt(np.maximum(var,1e-8)).astype("float32")

def tile_batch(d, idx, size, rng=None):
    ix=np.zeros((len(idx),size),dtype=np.int64)
    valid=np.zeros((len(idx),size),dtype=bool)
    for i,n in enumerate(d.lengths[idx]):
        k=min(size,n)
        chosen=np.linspace(0,n-1,k,dtype=np.int64) if rng is None else np.sort(rng.choice(n,k,replace=False))
        ix[i,:k]=chosen
        valid[i,:k]=True
    return d.features[idx[:,None],ix],d.coords[idx[:,None],ix],torch.from_numpy(valid)

def batched_position(coords, valid, dim=64):
    # Algebraically identical to runner 45 per-bag sinusoidal_2d_encoding on the valid tiles.
    c=torch.as_tensor(coords,dtype=torch.float32)
    mask=valid.unsqueeze(-1)
    lo=c.masked_fill(~mask,torch.inf).amin(dim=1,keepdim=True)
    hi=c.masked_fill(~mask,-torch.inf).amax(dim=1,keepdim=True)
    c=(c-lo)/(hi-lo).clamp_min(1.0)*100.0
    n=dim//4
    div=torch.exp(torch.arange(n,dtype=torch.float32)*(-math.log(10000.)/n))
    a,b=c[:,:,0:1]*div,c[:,:,1:2]*div
    return torch.cat([a.sin(),a.cos(),b.sin(),b.cos()],dim=-1)

def stroma_pool(model, x, coords, valid):
    h=model.encoder(model.proj(x)+batched_position(coords,valid,model.d_model),src_key_padding_mask=~valid)
    token=model.cls_token.expand(h.shape[0],-1,-1)
    h2,_=model.cross_attn(token,h,h,key_padding_mask=~valid,need_weights=False)
    return model.norm_out(h2[:,0,:])

def frmil_forward(model,x,mask):
    # Batched algebraic adapter for runner 23 with invalid padded instances masked.
    h=F.relu(model.proj(x))
    inst=model.inst_scorer(h).squeeze(-1).masked_fill(~mask,-torch.inf)
    max_logit,pick=inst.max(dim=1)
    a=h[torch.arange(h.size(0)),pick].unsqueeze(1)
    h2=model.norm(F.relu((h-a)+model.recalib_w(h)))
    q,k,v=model.q_proj(a),model.k_proj(h2),model.v_proj(h2)
    logits=((q@k.transpose(1,2))/math.sqrt(h2.shape[-1])).masked_fill(~mask[:,None,:],-torch.inf)
    pooled=(logits.softmax(-1)@v).squeeze(1)
    return model.bag_head(pooled).squeeze(-1),max_logit,pooled

def test_adapter(d):
    torch.manual_seed(731)
    i=np.flatnonzero(d.lengths>=16)[:3]
    x,c,m=tile_batch(d,i,16)
    x=torch.from_numpy(x)
    a=STROMA.StRoMAModel(1536).eval()
    b=FRMIL.FRMILBagNet(in_dim=1536,hidden_dim=48).eval()
    with torch.no_grad():
        s=stroma_pool(a,x,c,m)
        compare=torch.cat([a.encode_bag(x[j:j+1],torch.as_tensor(c[j],dtype=torch.float32))[0] for j in range(len(i))])
        b_hat=frmil_forward(b,x,m)[0]
        old_b=torch.stack([b(x[j])[0] for j in range(len(i))])
    assert torch.allclose(s,compare,atol=2e-5,rtol=1e-5),(s-compare).abs().max().item()
    assert torch.allclose(b_hat,old_b,atol=2e-5,rtol=1e-5),(b_hat-old_b).abs().max().item()
    return {"StRoMA_max_abs_error":float((s-compare).abs().max()),
            "FRMIL_max_abs_error":float((b_hat-old_b).abs().max()),"uses_native_runner_classes_and_loss":True}

def train_pair(d, tr, va, axis, seed, save_path=None):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    mu,sd=tile_scaler(d,tr)
    zs=np.zeros(len(d.y),np.float32)
    zs[tr]=score_axis(d,tr,axis)
    s_cfg=d.conf["stroma"];f_cfg=d.conf["frmil"]
    st=STROMA.StRoMAModel(1536,d_model=s_cfg["d_model"],nhead=s_cfg["nhead"],
                          dim_ff=s_cfg["dim_ff"],dropout=s_cfg["dropout"])
    fr=FRMIL.FRMILBagNet(in_dim=1536,hidden_dim=f_cfg["hidden_dim"])
    opt_s=torch.optim.AdamW(st.parameters(),lr=s_cfg["lr"],weight_decay=1e-4)
    opt_f=torch.optim.AdamW(fr.parameters(),lr=f_cfg["lr"],weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt_s,T_max=s_cfg["epochs"])
    pw=float((d.y[tr]==0).sum()/(d.y[tr]==1).sum())
    bce=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw],dtype=torch.float32))
    size=s_cfg["max_tiles"];batch=s_cfg["batch_cases"]
    seen=0
    for epoch in range(max(s_cfg["epochs"],f_cfg["epochs"])):
        ids=rng.permutation(tr)
        for i in range(0,len(tr),batch):
            take=ids[i:i+batch]
            f,c,mask=tile_batch(d,take,size,rng)
            x=torch.from_numpy((f-mu)/sd)
            if epoch<s_cfg["epochs"]:
                opt_s.zero_grad(set_to_none=True)
                pooled=stroma_pool(st,x,c,mask)
                target=torch.from_numpy(zs[take])
                if len(take)>1:
                    a=float(rng.beta(s_cfg["mixup_alpha"],s_cfg["mixup_alpha"]))
                    perm=torch.randperm(len(take))
                    pooled=a*pooled+(1-a)*pooled[perm]
                    target=a*target+(1-a)*target[perm]
                loss=STROMA.stroma_composite_loss(st.head(pooled).squeeze(-1),target,
                                                  lambda_rank=s_cfg["ranking_lambda"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(st.parameters(),2.0)
                opt_s.step()
            if epoch<f_cfg["epochs"]:
                opt_f.zero_grad(set_to_none=True)
                logits,inst,poi=frmil_forward(fr,x,mask)
                target=torch.as_tensor(d.y[take],dtype=torch.float32)
                loss=bce(logits,target)+0.5*bce(inst,target)
                norms=poi.norm(p=2,dim=1)
                pos=target==1
                if pos.any() and (~pos).any():
                    loss=loss+0.25*F.relu(f_cfg["margin_tau"]-(norms[pos].mean()-norms[~pos].mean()))
                loss.backward()
                opt_f.step()
            seen+=len(take)
        if epoch<s_cfg["epochs"]: sch.step()
    st.eval();fr.eval()
    a=[];b=[]
    with torch.no_grad():
        for i in range(0,len(va),batch):
            f,c,mask=tile_batch(d,va[i:i+batch],size)
            x=torch.from_numpy((f-mu)/sd)
            a.append(st.head(stroma_pool(st,x,c,mask)).squeeze(-1).numpy())
            b.append(frmil_forward(fr,x,mask)[0].numpy())
    if save_path:
        torch.save({"StRoMA":st.state_dict(),"FRMIL":fr.state_dict(),
                    "feature_mean":torch.from_numpy(mu),"feature_SD":torch.from_numpy(sd),
                    "seed":seed,"n_seen":seen},save_path)
    values=np.column_stack((np.concatenate(a),np.concatenate(b)))
    if not np.isfinite(values).all(): raise ValueError("Nonfinite base prediction")
    return values

def fit_logistic(X,y,names):
    mu,sd=standardize(X)
    lr=LogisticRegression(C=10.,solver="lbfgs",max_iter=1600,tol=1e-8)
    lr.fit((X-mu)/sd,y)
    weight=lr.coef_[0]/sd
    intercept=lr.intercept_[0]-np.dot(weight,mu)
    return {"variables":names,"intercept":float(intercept),
            "coefficients":{k:float(v) for k,v in zip(names,weight)},
            "train_scale_mean":mu.tolist(),"train_scale_SD":sd.tolist(),"ridge_C":10.}
def predict(model,X):
    return expit(model["intercept"]+X@np.array([model["coefficients"][x] for x in model["variables"]]))

def manifest_token(d):
    return hashlib.sha256((file_sha(RES/"gate2_input_reconciliation.json")+file_sha(RES/"gate2_preanalysis_config.json")
                          +file_sha(Path(__file__))).encode()).hexdigest()

def validate_folds(d, how, tr, te, inner):
    assert not set(d.ids[tr])&set(d.ids[te])
    if how=="TSS": assert not set(d.sites[tr])&set(d.sites[te])
    assert sorted(chain.from_iterable(b.tolist() for _,b in inner))==sorted(tr.tolist())
    for a,b in inner:
        assert not set(a)&set(b) and set(a)|set(b)==set(tr) and not set(a)&set(te) and not set(b)&set(te)
        if how=="TSS": assert not set(d.sites[a])&set(d.sites[b]) and not set(d.sites[a])&set(d.sites[te])

def fold_job(task):
    d=DATA
    grouping,k,tr,te=task
    torch.set_num_threads(2)
    seed=int(d.conf["seed"])+1000*k+(10000 if grouping=="TSS" else 0)
    token=manifest_token(d)
    checkpoint=OUT/f"{grouping}_{k}.json"
    if checkpoint.exists():
        cached=json.loads(checkpoint.read_text())
        if cached["current_inputs"]==token and cached["test_ids_sha256"]==sha_members(d.ids[te]):
            return cached
        raise ValueError("Existing fold belongs to a different execution")
    axis=select_axis(d,tr,grouping,seed)
    inner=make_folds(d,tr,grouping,d.conf["inner_folds"],seed+77)
    validate_folds(d,grouping,tr,te,inner)
    inner_oof=np.full((d.y.size,3),np.nan)
    inner_audit=[]
    fold_rows=[]
    for i,(a,b) in enumerate(inner):
        ai=select_axis(d,a,grouping,seed+(i+1)*101)
        pair=train_pair(d,a,b,ai,seed+(i+1)*53)
        inner_oof[b,:]=np.column_stack((score_axis(d,b,ai),pair))
        inner_audit.append({"inner_fold":i+1,"axis":ai,"test_ids_sha256":sha_members(d.ids[b]),
                            "train_case_n":len(a),"test_case_n":len(b),
                            "n_test_positive":int(d.y[b].sum())})
        fold_rows.extend({"case_id":case,"grouping":grouping,"TSS":site,"outer_fold":k,
                          "inner_fold":i+1,"assignment":"inner_validation","pN_plus":int(d.y[j])}
                         for case,site,j in zip(d.ids[b],d.sites[b],b))
    assert np.isfinite(inner_oof[tr]).all() and np.isnan(inner_oof[te]).all()
    test_base=train_pair(d,tr,te,axis,seed+15,save_path=OUT/f"{grouping}_{k}.pt")
    temperature=float(FRMIL._fit_temperature(inner_oof[tr,2],d.y[tr]))
    assert np.isfinite(temperature) and temperature>0
    base_te=np.column_stack((score_axis(d,te,axis),test_base[:,0],test_base[:,1]/temperature))
    base_tr=inner_oof[tr].copy()
    base_tr[:,2]/=temperature
    rows=[]
    downstream={}
    for mode in ("biopsy_proxy","specimen_ajcc8","specimen_source"):
        Atr,names=d.clinical_design(tr,mode)
        Ate,_=d.clinical_design(te,mode)
        models={"clinical":fit_logistic(Atr,d.y[tr],names)}
        pred={"clinical":predict(models["clinical"],Ate)}
        for i,model_name in enumerate(("clinical_RNA","clinical_StRoMA","clinical_FRMIL")):
            models[model_name]=fit_logistic(np.column_stack((Atr,base_tr[:,i])),d.y[tr],[*names,model_name+"_score"])
            pred[model_name]=predict(models[model_name],np.column_stack((Ate,base_te[:,i])))
        downstream[mode]=models
        for c,j in enumerate(te):
            entry={"grouping":grouping,"outer_fold":k,"baseline":mode,"case_id":str(d.ids[j]),"TSS":str(d.sites[j]),
                   "pN_plus":int(d.y[j]),"pT_source":int(d.source_t[j]),"pT_anatomic":int(d.pt[j]),
                   "mol_score":float(base_te[c,0]),"stroma_score":float(base_te[c,1]),
                   "frmil_logit_raw":float(test_base[c,1]),"frmil_temperature":temperature,
                   "frmil_standalone_probability_calibrated":float(expit(base_te[c,2]))}
            entry.update({name:float(v[c]) for name,v in pred.items()})
            rows.append(entry)
    add_rows=[
        {"case_id":str(d.ids[j]),"grouping":grouping,"TSS":str(d.sites[j]),
         "outer_fold":k,"inner_fold":0,"assignment":"outer_test","pN_plus":int(d.y[j])}
        for j in te
    ]
    payload={"trained_utc":utc(),"current_inputs":token,"grouping":grouping,"fold":k,
             "n_train":len(tr),"n_test":len(te),"n_test_positive":int(d.y[te].sum()),
             "train_ids_sha256":sha_members(d.ids[tr]),"test_ids_sha256":sha_members(d.ids[te]),
             "train_site_ids":sorted(set(d.sites[tr])),"test_site_ids":sorted(set(d.sites[te])),
             "outer_axis":axis,"inner_axes":inner_audit,"frmil_temperature_inner_oof":temperature,
             "temperature_calibration_n":len(tr),"models":downstream,
             "test_used_in_fitting":False,"checkpoint_sha256":file_sha(OUT/f"{grouping}_{k}.pt"),
             "predictions":rows,"assignments":fold_rows+add_rows}
    save_json(checkpoint,payload)
    return payload

def freeze_full(d):
    axis=select_axis(d,d.all,"patient",int(d.conf["seed"])+76298)
    S=score_axis(d,d.all,axis)
    X,cols=d.clinical_design(d.all,"shared_external")
    probe={p:{g:d.conf["probe_metadata"][p][g] for g in axis["past_rank_support"]} for p in PLATFORMS}
    assert all(probe[p][g] for p in PLATFORMS for g in axis["past_rank_support"])
    return {"schema_version":"1.0","gate":"Gate2","frozen_utc":utc(),"lock_plan_sha256":d.conf["plan_sha256"],
            "configuration_sha256":file_sha(RES/"gate2_preanalysis_config.json"),
            "analysis_input_sha256":file_sha(RES/"gate2_input_reconciliation.json"),
            "assay_scope":"TCGA discovery fit. All held-out and external outcomes unused for final-rule design. The final fitting itself uses all eligible discovery pN labels.",
            "selected_genes":axis["genes"],"signed_weights":dict(zip(axis["genes"],axis["weights"])),
            "selection":axis,"exact_single_symbol_probes":probe,
            "frozen_scoring":{
                "required_candidate_rank_anchor":axis["past_rank_support"],
                "probe_rule":"For each gene use only its explicit frozen single-symbol probe IDs and median across all listed probes within that patient on the author-released assay scale. If any frozen required gene lacks finite measurement the patient score is NA. Do not replace absent genes by zero or adapt weights.",
                "case_rank_rule":"Compute average tied within-sample ranks on the full fixed rank anchor. Transform (rank-1)/(number_of_genes-1). Use the frozen per-gene TCGA rank mean and SD. Combine only selected genes using signed weights. Subtract frozen axis_center and divide by frozen axis_SD. No external cohort scaling or fitting.",
                "mean_by_gene":dict(zip(axis["past_rank_support"],axis["rank_means"])),
                "SD_by_gene":dict(zip(axis["past_rank_support"],axis["rank_SDs"])),
                "axis_center":axis["axis_center"],"axis_SD":axis["axis_SD"],
                "transport_boundary":"Per-sample rank/Z is directly computable under frozen parameters. Probe-specific scale and case mix may change the measured score, to be checked under Gate 4 C1 and outcome-free validation."
            },
            "external_predictors":{
              "clinical_baseline":fit_logistic(X,d.y,cols),
              "clinical_plus_RNA":fit_logistic(np.column_stack((X,S)),d.y,[*cols,"Frontier_Crosslink_RNA"]),
              "age":"years, same decision-time definition as shared TCGA clinical source",
              "male":"male=1 female=0 unknown=NA",
              "pT":"T1 reference, indicator pT2/pT3/pT4; use anatomic mapping when documented; preserve unknown-edition cases for explicit evaluation.",
              "probability":"expit(intercept + dot(coefficients, encoded predictors)). Primary evaluation no intercept adaptation. Cohort calibration sensitivity separate.",
              "locked_risk_thresholds":d.conf["risk_thresholds"]
            },
            "discovery_case_count":len(d.y),"positive_count":int(d.y.sum()),
            "discovery_ids_sha256":sha_members(d.ids),"external_expression_values_accessed":0,"external_outcomes_accessed":0,
            "frozen_before_external_access":True}

def main():
    global DATA
    if not (RT/"prep_done.json").is_file(): raise SystemExit("Preparation receipt missing")
    checkpoint=RT/"model_done.json"
    if checkpoint.exists(): raise SystemExit("Completed model run exists")
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DATA=Gate2Data()
    d=DATA
    # Fork worker processes before any parent torch computation.
    tasks=[]
    for grouping in ("patient","TSS"):
        folds=make_folds(d,d.all,grouping,d.conf["outer_folds"],int(d.conf["seed"]))
        tasks.extend((grouping,i+1,a,b) for i,(a,b) in enumerate(folds))
    print("DATA_READY",len(d.y),"scheduled_folds",len(tasks),flush=True)
    results=[]
    workers=min(6,max(1,(os.cpu_count() or 2)//2))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as executor:
        futures=[executor.submit(fold_job,t) for t in tasks]
        for f in as_completed(futures):
            piece=f.result()
            print("FOLD_COMPLETE",piece["grouping"],piece["fold"],utc(),flush=True)
            results.append(piece)
    results.sort(key=lambda r:(r["grouping"],r["fold"]))
    p=pd.DataFrame(chain.from_iterable(q["predictions"] for q in results))
    assignments=pd.DataFrame(chain.from_iterable(q["assignments"] for q in results))
    assert not p.duplicated(["case_id","grouping","baseline"]).any()
    assert len(p)==2*3*len(d.y)
    for g in p["grouping"].unique():
        assert set(p.loc[p["grouping"]==g,"case_id"])==set(d.ids)
    p.to_csv(RES/"gate2_oof_wide.tsv",sep="\t",index=False)
    assignments.to_csv(RES/"gate2_fold_assignments.tsv",sep="\t",index=False)
    pd.DataFrame({"case_id":d.ids,"UNI2h_feature_norm_mean":d.technical}).to_csv(RT/"tile_technical.tsv",sep="\t",index=False)
    full=freeze_full(d)
    save_json(RES/"gate2_frozen_score_spec.json",full)
    save_json(RES/"gate2_adapter_equivalence.json",test_adapter(d))
    save_json(checkpoint,{"status":"COMPLETED","utc":utc(),"inputs":manifest_token(d),
                         "outer_folds":len(tasks),"spec_sha256":file_sha(RES/"gate2_frozen_score_spec.json"),
                         "n_cases":len(d.y),"oof_rows":len(p)})
    print("MODELS_COMPLETE",utc(),flush=True)
if __name__=="__main__":
    main()
