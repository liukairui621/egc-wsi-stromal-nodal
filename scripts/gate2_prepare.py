from pathlib import Path
import csv, gzip, hashlib, json, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import h5py
import numpy as np
import pandas as pd

ROOT=Path(".")
P=ROOT.parent
SIB=P/"GC_PureDry_P1_2026"
WSI=SIB/"data/wsi_uni2h_stad"
QC=SIB/"results/gate2/tcga_wsi_dx1_375_qc.tsv"
RNA=SIB/"data/gate2_tcga_expression/TCGA-STAD.star_counts.tsv.gz"
HGNC=RNA.parent/"hgnc_complete_set.tsv"
CLIN=P/"GC_P1_PeritonealMet_CAF_Lipid_Spatial/data/gate2/TCGA_STAD_clinicalMatrix.tsv"
PURITY=P/"HCC_QUESTION_DISCOVERY_20261001/production/HCC_V52_FIG_REVISION_20261104/cache/TCGA_mastercalls.abs_tables_JSedit.fixed.txt"
RT=ROOT/"metadata/gate2/runtime"
RES=ROOT/"results"
JSON_KW={"ensure_ascii":False,"indent":2,"allow_nan":False}
PLATFORMS=("GPL570","GPL6947","GPL6884")
CANDIDATES="FAP PLOD2 COL11A1 MMP11 COL12A1 LOXL2 INHBA THBS2 LYVE1 PDPN PROX1".split()
SMC="MYH11 DES CNN1 ACTA2".split()
NEG="GAPDH ACTB PPIA".split()
PLEIO="MKI67 TOP2A".split()
FRAMEWORK={
    "seed":8022026,"outer_folds":5,"inner_folds":3,
    "optical_screen_rho":0.25,"optical_screen_surrogate":"inner patient/TSS grouped OOF ridge on mean UNI2-h, rank teacher scale",
    "fallback":"If optical qualified count <3, train the prespecified signed composite of the four strongest nuisance-adjusted site/patient-train effects and compare FR-MIL. Record fallback per fold.",
    "target_candidates":CANDIDATES,"rank_scale":"Average within-case ranks across fixed cross-platform candidate panel, divided by panel count minus 1 after subtracting 1; freeze rank support across all folds.",
    "axis":"Residualize pN and ranked expression on pT categories, SMC z-mean and ABSOLUTE purity in training. Select by magnitude of signed partial association. Train joint ridge coefficients on standardized residualized selected features (penalty 0.15*n); apply signed weights to unresidualized training-standardized ranks for transferable assay. Audit residual score separately.",
    "stroma":{"epochs":16,"batch_cases":12,"max_tiles":128,"d_model":64,"nhead":8,"dim_ff":512,
              "dropout":0.5,"lr":0.0003,"mixup_alpha":0.2,"ranking_lambda":0.5},
    "frmil":{"epochs":20,"batch_cases":12,"max_tiles":128,"hidden_dim":48,"lr":0.002,"margin_tau":1.5},
    "tile_read":"Outcome-free deterministic systematic spatial coverage reservoir up to 512 native tiles per slide, train subsampling and deterministic OOF subsampling 128 tiles, pinned untouched grid; adapter preserves raw features/coordinates including stride 256/512.",
    "fusion":"Inner grouped out-of-fold base logits (pre-temperature) and teacher scores; logistic main-effects fusion fit on outer training only, covariates standardized inside each fusion fit. Cross-fit temperature for FR-MIL; StRoMA regression target scaled to fold teacher SD.",
    "risk_thresholds":[0.05,0.10,0.15],"low_risk_primary":0.10,"dca_grid":"0.01,0.02,...,0.50",
    "primary_stratum":"anatomy_pT1_T2","primary_grouping":"patient","primary_baseline":"specimen",
    "primary_contrasts":["clinical+RNA vs clinical","clinical+StRoMA vs clinical"],
    "precision":"Estimated OOF performance with site cluster bootstrap holding oof predictions fixed. Separate corrected paired fold t interval accounts for training-set overlap under approximate corrected cross-validation variance. ROC AUC SE is not substituted for paired improvement.",
    "multiplicity":"Report Holm correction across primary RNA and StRoMA comparisons. Other contrasts labeled secondary.",
    "stages":["anatomy_pT1_T2","source_pT1_T2","all_pT1_T4"],
    "external_lock":"Stage 1 exact single-symbol platform gene identifiers exclusively. No external values/pN accessed."
}
def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**21),b""): h.update(b)
    return h.hexdigest()
def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00","Z")
def save_json(p,v):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,**JSON_KW)+"\n")
    tmp.replace(p)
def stage(raw,kind):
    t=str(raw).strip().upper().replace(" ","")
    if re.fullmatch(rf"(?:P)?{kind}[0-4](?:MI|IS|[A-D])?",t):
        num=int(re.search(r"\d",t).group())
        if kind=="T" and (num not in {1,2,3,4} or t.endswith(("IS","MI"))): return None
        if kind=="N" and (num not in {0,1,2,3} or t.endswith("IS")): return None
        return num
    return None
def writable_root():
    plan=ROOT/"metadata/plan_versions/LOCKED_MASTER_PLAN_v1.md"
    chain=json.loads((plan.parent/"PLAN_CHAIN.json").read_text())["versions"]
    sha=file_sha(plan)
    assert chain[-1]["plan_sha256"]==sha
    access=json.loads((ROOT/"DATA_ACCESS_LOCK.json").read_text())
    names={x["name"] for x in access["datasets"]}
    assert "TCGA_open" in names and "HuggingFace_TCGA_UNI2h_features" in names
    assert json.loads((ROOT/"ETHICS_LOCK.json").read_text())["ethics_class"]=="E0"
    reg=json.loads((ROOT/"ENTITY_PANEL_LOCK.json").read_text())
    assert set(CANDIDATES[:8])==set(reg["axes"]["Frontier_Crosslink_Candidate_Pool"])
    assert set(CANDIDATES[8:])<=set(reg["axes"]["Lymphangiogenic_Coupling_Readout"])
    frozen_inputs=[
        plan, ROOT/"metadata/plan_versions/PLAN_CHAIN.json", ROOT/"DATA_ACCESS_LOCK.json",
        ROOT/"ETHICS_LOCK.json",ROOT/"ENTITY_PANEL_LOCK.json",ROOT/"TRIAL_SPACE_LEDGER.tsv",
        ROOT/"metadata/stage1_manifest.json", ROOT/"metadata/stage1_audit_receipt.json",
        ROOT/"metadata/stage1_scout_summary.json", ROOT/"PROJECT_STATE.md", ROOT/"CODEX_AGY_BRIDGE.md",
        ROOT/"metadata/plan_feasibility/PLAN_FEASIBILITY_REVIEW_方案A.md",
    ]
    save_json(RT/"protected_start.json",{p.relative_to(ROOT).as_posix():file_sha(p) for p in frozen_inputs})
    maps=json.loads((ROOT/"metadata/stage1_manifest.json").read_text())["layer_B"]["exact_platform_probe_maps"]
    hits={p:{g:maps[p]["exact_single_symbol_probes"].get(g,[]) for g in CANDIDATES} for p in PLATFORMS}
    shared=[g for g in CANDIDATES if all(hits[p][g] for p in PLATFORMS)]
    assert len(shared)>=4 and set(CANDIDATES[:8])<=set(shared),hits
    save_json(RES/"gate2_preanalysis_config.json",
              {**FRAMEWORK,"frozen_utc_before_gate2_clinical_ingest":utc(),"plan_sha256":sha,
               "shared_rank_panel":shared,"probe_metadata":hits})
    return shared

def read_slide(entry):
    tss,case,stem=entry["tss"],entry["patient"],entry["slide"]
    expected=entry["tree_lfs_sha256"]
    size=int(entry["byte_count"])
    paths=[WSI/(stem+s) for s in ("",".part")]+[ROOT/"data/gate2_uni2h"/stem]
    base={"case_id":case,"TSS":tss,"slide_id":stem,"expected_sha256":expected,"expected_bytes":size}
    path=next((p for p in paths if p.is_file() and p.stat().st_size==size),None)
    if path is None:
        return {**base,"status":"SIZE_OR_FILE_MISSING","observed_path":""},None
    readback=file_sha(path)
    row={**base,"source_path":str(path),"sha256":readback,"part_suffix":path.name.endswith(".part")}
    if readback!=expected:
        return {**row,"status":"SHA256_MISMATCH"},None
    try:
        with h5py.File(path,"r") as f:
            v=f["features"]; co=f["coords"][:].reshape(-1,2); cp=f["coords_patching"][:].reshape(-1,2)
            assert v.ndim in (2,3) and v.shape[-1]==1536 and v.shape[-2]>0
            assert v.ndim==2 or v.shape[0]==1
            assert len(co)==v.shape[-2] and np.array_equal(co,cp)
            assert np.array_equal(co,np.rint(co)) and len(np.unique(co,axis=0))==len(co)
            native=[]
            for d in range(2):
                dx=np.diff(np.unique(co[:,d]))
                if len(dx): native.append(int(np.gcd.reduce(dx)))
            stride=int(np.gcd.reduce(native)) if native else None
            if not stride or stride<1: raise ValueError("coordinate grid lacks nonzero step")
            order=np.lexsort((co[:,0],co[:,1]))
            amount=min(512,len(co))
            sample=np.sort(order[np.linspace(0,len(order)-1,amount,dtype=np.int64)])
            sampled=v[0,sample,:] if v.ndim==3 else v[sample,:]
            assert np.isfinite(sampled).all()
            row.update(status="PASS",n_tiles=len(co),features_shape=str(v.shape),
                       coords_shape=str(f["coords"].shape),native_step=stride,cache_tiles=amount)
            return row,(sampled.astype(np.float32,copy=False),co[sample].astype(np.int64,copy=False),sample)
    except (AssertionError, KeyError, OSError, ValueError) as e:
        return {**row,"status":"H5_SCHEMA_OR_GRID_ERROR","detail":str(e)},None

def rna_ingest(gene_symbols):
    with HGNC.open() as f:
        mappings={a["ensembl_gene_id"]:a["symbol"] for a in csv.DictReader(f,delimiter="\t")
                  if a["ensembl_gene_id"] and a["symbol"] in gene_symbols}
    with gzip.open(RNA,"rt") as f:
        h=next(f).rstrip("\n").split("\t")
        chosen={}
        for pos,s in sorted(enumerate(h[1:]),key=lambda a:a[1]):
            if re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01[A-Z]",s):
                chosen.setdefault(s[:12],(s,pos))
        cols=np.array([v[1] for v in chosen.values()])
        depth=np.zeros(len(cols))
        genes={}
        found=[]
        checked=0
        for line in f:
            name,_,tail=line.partition("\t")
            if not name.startswith("ENSG"): continue
            whole=np.fromstring(tail,sep="\t")
            assert len(whole)==len(h)-1
            x=whole[cols]
            if not np.isfinite(x).all(): raise ValueError(f"Nonfinite expression on the primary RNA axis: {name}")
            vals=np.expm1(x*np.log(2.0))
            rounded=np.rint(vals)
            if checked<350:
                if np.max(np.abs(vals-rounded))>0.0001: raise ValueError("STAR matrix fails log2(count+1) inversion")
                checked+=1
            depth+=rounded
            if name.split(".",1)[0] in mappings:
                g=mappings[name.split(".",1)[0]]
                if g in genes: raise ValueError("Duplicate Ensembl source for "+g)
                genes[g]=x
                found.append({"gene":g,"ensembl_source":name})
    assert set(gene_symbols)==set(genes),sorted(set(gene_symbols)-set(genes))
    assert np.all(depth>0)
    x=pd.DataFrame(genes,index=list(chosen))
    x["RNA_sample"]=[v[0] for v in chosen.values()]
    x["RNA_library_depth"]=depth
    return x,found

def clinical_ingest():
    columns=["_PATIENT","pathologic_T","pathologic_N","sample_type","neoplasm_histologic_grade",
             "age_at_initial_pathologic_diagnosis","gender"]
    raw=pd.read_csv(CLIN,sep="\t",dtype=str,usecols=columns)
    raw=raw.loc[raw["sample_type"].eq("Primary Tumor"),columns].drop_duplicates()
    ct={}
    for case,group in raw.groupby("_PATIENT",sort=True):
        values=[(stage(t,"T"),stage(n,"N"),str(t).strip(),str(n).strip()) for t,n in zip(group["pathologic_T"],group["pathologic_N"])]
        valid=[x for x in values if x[0] is not None and x[1] is not None]
        if len(set((t,n) for t,n,_,_ in valid))!=1: continue
        t,n,source_t,source_n=sorted(valid)[0]
        historical=any(t2.upper() in {"T2B","PT2B"} for _,_,t2,_ in valid)
        def unique(keys):
            use={str(val).strip() for val in keys if pd.notna(val) and str(val).strip().upper() not in {"NA","GX","UNKNOWN","[NOT AVAILABLE]","[NOT APPLICABLE]"}}
            return next(iter(use)) if len(use)==1 else None
        age=pd.to_numeric(unique(group[columns[-2]]),errors="coerce")
        grade=unique(group[columns[4]])
        match=re.fullmatch(r"G([1-4])",grade or "")
        sex=unique(group[columns[-1]])
        ct[case]={"pT_source_raw":source_t,"pN_source_raw":source_n,"pT_source":t,
                  "pT_anatomic":3 if historical else t,"explicit_T2b":historical,
                  "unqualified_T2":source_t.upper() in {"T2","PT2"},"pN_plus":int(n>0),
                  "age":age,"male":{"MALE":1,"FEMALE":0}.get(str(sex).upper(),np.nan),
                  "grade":int(match[1]) if match else np.nan}
    return pd.DataFrame.from_dict(ct,orient="index")

def purity_ingest():
    p=pd.read_csv(PURITY,sep="\t",usecols=["sample","call status","purity"])
    p=p.loc[p["sample"].str[13:15].eq("01") & p["call status"].eq("called")].copy()
    p["case_id"]=p["sample"].str[:12]
    p=p.loc[p.groupby("case_id")["purity"].transform("nunique").eq(1)].drop_duplicates("case_id")
    return p.set_index("case_id")["purity"]

def margins(fr):
    ans={}
    for label,keys in [("anatomy_pT1_T2",fr["pT_anatomic"].isin([1,2])),
                       ("source_pT1_T2",fr["pT_source"].isin([1,2])),
                       ("all_pT1_T4",fr["pT_source"].isin(range(1,5))),
                       ("pT1",fr["pT_source"].eq(1))]:
        q=fr.loc[keys]
        ct=pd.to_numeric(q["pN_plus"])
        n1=int(ct.sum())
        tss=q["TSS"].nunique()
        ans[label]={"N":len(q),"pN0":len(q)-n1,"pN_positive":n1,"TSS":tss,
                    "unqualified_T2_n":int(q["unqualified_T2"].sum())}
    return ans

def main():
    shared=writable_root()
    print("LOCK_AND_RULES",utc(),flush=True)
    rows=list(csv.DictReader(QC.open(),delimiter="\t"))
    assert len(rows)==375 and all(r["integrity"]=="PASS" and r["file_sha256"]==r["tree_lfs_sha256"] for r in rows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        slide_data=list(pool.map(read_slide,rows))
    audit=pd.DataFrame([x[0] for x in slide_data])
    audit.to_csv(RES/"gate2_feature_integrity.tsv",sep="\t",index=False)
    if any(x is None for _,x in slide_data):
        print("ACQUISITION_NEEDS_RECOVERY",audit["status"].value_counts().to_dict(),flush=True)
        raise SystemExit(21)
    print("H5_READY",audit["status"].value_counts().to_dict(),audit["native_step"].value_counts().to_dict(),flush=True)
    genes=list(dict.fromkeys(CANDIDATES+SMC+NEG+PLEIO+"COL1A1 DCN EPCAM LUM VIM".split()))
    x,gene_map=rna_ingest(genes)
    clinical=clinical_ingest()
    slide_by_case={q["case_id"]:(q,x) for q,x in slide_data}
    assert len(slide_by_case)==len(slide_data),"DX1 case duplicates"
    ix=sorted(set(x.index)&set(clinical.index)&set(slide_by_case))
    frame=clinical.loc[ix].join(x.loc[ix])
    frame["TSS"]=[slide_by_case[p][0]["TSS"] for p in ix]
    frame["slide_id"]=[slide_by_case[p][0]["slide_id"] for p in ix]
    frame["purity"]=purity_ingest().reindex(ix)
    frame.index.name="case_id"
    keep=frame[["age","male","grade","purity","RNA_library_depth",*shared,*SMC,*NEG,*PLEIO]].notna().all(axis=1)
    complete=frame[keep].copy()
    case_features=[slide_by_case[case][1] for case in complete.index]
    maximum=max([len(z[0]) for z in case_features])
    feats=np.zeros((len(complete),maximum,1536),dtype=np.float32)
    coords=np.zeros((len(complete),maximum,2),dtype=np.int64)
    lengths=np.array([len(z[0]) for z in case_features],dtype=np.int32)
    original_tile=np.full((len(complete),maximum),-1,dtype=np.int32)
    for i,(fea,co,idx) in enumerate(case_features):
        feats[i,:len(fea)]=fea
        coords[i,:len(fea)]=co
        original_tile[i,:len(fea)]=idx
    shape=feats.shape
    np.savez(RT/"model_tiles.npz",feats=feats,coords=coords,lengths=lengths,native_indices=original_tile,
             case_ids=np.asarray(complete.index,dtype=str))
    complete.to_csv(RT/"analysis_frame.tsv",sep="\t")
    frame.drop(columns=genes).assign(model_complete_case=keep).to_csv(RES/"gate2_case_manifest.tsv",sep="\t")
    pd.DataFrame(gene_map).to_csv(RES/"gate2_gene_symbols.tsv",sep="\t",index=False)
    x.loc[complete.index,genes].T.rename_axis("gene").to_csv(RT/"tcga_C1_matrix.tsv",sep="\t")
    result={
        "generated_utc":utc(),"features_verified":int(len(audit)),"verified_suffix_part":int(audit["part_suffix"].sum()),
        "native_steps":{str(x):int(n) for x,n in audit["native_step"].value_counts().items()},
        "case_grid_coordinates_are_unmodified":True,"external_association_rows_read":0,"raw_svs_fetched":0,"new_feature_files_fetched":0,
        "all_pair_margins":margins(frame),"common_complete_model_margins":margins(complete),
        "variable_missing_within_all_pairs":{g:int(frame[g].isna().sum()) for g in ["age","male","grade","purity"]},
        "completeness_rule":"Any missing age, sex, tumor grade, ABSOLUTE purity, RNA assay target/control, or library depth omitted for common complete-case evaluation; pair enumeration before this exclusion.",
        "rna_primary_patients_before_pairing":int(len(x)), "input_shape":[int(z) for z in shape],
        "source_sha256":{str(p):file_sha(p) for p in (QC,RNA,HGNC,CLIN,PURITY)},
        "sources":{k:str(p) for k,p in {"wsi":WSI,"feature_pin":QC,"rna":RNA,"clinical":CLIN,"purity":PURITY}.items()},
        "interpretation":"Confirmed .h5.part entries are full SHA-256 matched read-only assets. The Stage 1 309 complete-name files excluded those full suffix-retained assets from its preflight data scope.",
    }
    save_json(RES/"gate2_input_reconciliation.json",result)
    save_json(RT/"prep_done.json",{"status":"PASS","receipt":file_sha(RES/"gate2_input_reconciliation.json"),"utc":utc()})
    print("PREP_DONE",result["all_pair_margins"],result["common_complete_model_margins"],flush=True)
if __name__=="__main__":
    main()
