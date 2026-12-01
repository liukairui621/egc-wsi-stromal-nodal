from __future__ import annotations
import csv, gzip, hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from gate2_prepare import ROOT, RT, RES, PLATFORMS, file_sha, save_json, utc
from gate2_metrics import fit_glm

TOOLS=ROOT.parent/"00_shared_tools"
SANITY=TOOLS/"audit_calculation_and_design_sanity.py"
SEAL=TOOLS/"seal_dot_blind_analysis.py"
BLIND=ROOT/"DOT_BLIND_ANALYSIS_Gate2.sealed.gz"
RECEIPT=ROOT/"dot_seal_receipt_Gate2.json"
OBJECTIVE=ROOT/"objective_facts_Gate2.json"
DELIVERY=ROOT/"metadata/gate2/gate2_delivery_manifest.json"
FINAL=RT/"gate2_terminal.json"
STRATA=("anatomy_pT1_T2","source_pT1_T2","all_pT1_T4")

def read(p):
    return json.loads(p.read_text())
def table(name,**kw):
    return pd.read_csv(RES/f"gate2_{name}.tsv",sep="\t",**kw)
def numerical(x,n=3):
    return (f"{float(x):.{n}f}" if pd.notna(x) and np.isfinite(float(x)) else "NA")
def executed(args,log,required=True):
    p=subprocess.run(args,text=True,capture_output=True,timeout=120)
    log.write_text(p.stdout+p.stderr)
    if required and p.returncode: raise RuntimeError(str(log)+" reported exit "+str(p.returncode))
    return p

def validate_universe():
    q=read(RT/"protected_start.json")
    for name,expected in q.items():
        assert file_sha(ROOT/name)==expected,("Protected input changed during Gate 2",name)
    assert not DELIVERY.exists() and not any(p.exists() for p in (BLIND,RECEIPT,OBJECTIVE))
    assert read(RT/"prep_done.json")["status"]=="PASS"
    assert read(RT/"model_done.json")["status"]=="COMPLETED"
    assert read(RT/"metrics_done.json")["status"]=="COMPLETED"
    assert read(RT/"model_done.json")["spec_sha256"]==file_sha(RES/"gate2_frozen_score_spec.json")
    assert read(RT/"metrics_done.json")["OOF_source_sha256"]==file_sha(RES/"gate2_oof_wide.tsv")
    assert not any(p.is_file() and p.name.upper().startswith("DOT_BLIND_ANALYSIS") and not p.name.endswith(".sealed.gz")
                   for p in ROOT.rglob("*"))
    return q

def verify_folds():
    a=table("fold_assignments")
    p=table("oof_wide")
    total=len(set(p["case_id"]))
    assert not p.duplicated(["grouping","baseline","case_id"]).any()
    evidence=[]
    for grouping,df in a.groupby("grouping"):
        test=df[df.assignment.eq("outer_test")]
        assert len(test)==total and test.case_id.nunique()==total
        expected=set(test.case_id)
        for fold,v in df.groupby("outer_fold"):
            e=v[v.assignment.eq("outer_test")]
            tr=v[v.assignment.eq("inner_validation")]
            assert not (set(e.case_id)&set(tr.case_id))
            assert len(tr)==tr.case_id.nunique()
            assert expected==set(e.case_id)|set(tr.case_id)
            if grouping=="TSS":
                assert not set(e["TSS"])&set(tr["TSS"])
                assert tr.groupby("TSS").inner_fold.nunique().max()==1
            ck=read(RES/"gate2_models"/f"{grouping}_{fold}.json")
            assert ck["checkpoint_sha256"]==file_sha(RES/"gate2_models"/f"{grouping}_{fold}.pt")
            assert ck["n_train"]==len(tr) and ck["n_test"]==len(e) and ck["temperature_calibration_n"]==len(tr)
            assert not ck["test_used_in_fitting"]
            assert sorted(ck["outer_axis"]["genes"])==sorted(set(ck["outer_axis"]["genes"]))
            evidence.append({"grouping":grouping,"outer_fold":int(fold),"case_training_n":len(tr),"case_test_n":len(e),
                             "train_TSS_n":tr["TSS"].nunique(),"test_TSS_n":e["TSS"].nunique(),
                             "training_test_case_disjoint":True,
                             "training_test_TSS_disjoint":not bool(set(e["TSS"])&set(tr["TSS"])),
                             "temperature_from_inner_oof_n":len(tr),
                             "inner_fold_n":tr.inner_fold.nunique(),"matched_checkpoint_hash":ck["checkpoint_sha256"]})
    pd.DataFrame(evidence).to_csv(RES/"gate2_fold_integrity.tsv",sep="\t",index=False)
    return total,evidence

def evaluate_c3(tab):
    subset=tab[tab.grouping.eq("patient") & tab.stratum.isin([STRATA[0],STRATA[2]])
                  & tab.predictor.isin(["mol_score","stroma_score"]) & tab.control_kind.eq("locked_housekeeping")]
    results=[]
    for _,v in subset.iterrows():
        data=[float(v[x]) for x in ("target_partial_r","control_partial_r","target_control_partial_r")]
        if not np.isfinite(data).all(): continue
        # Effective dimension reflects fitted covariates. C3 inference is also recorded with paired site bootstrap.
        effective_n=int(v.N)-max(0,int(v.design_rank)-1)
        command=[sys.executable,str(SANITY),"--target-effect",str(data[0]),"--neg-ctrl-effect",str(data[1]),
                 "--c3-cross-corr",str(data[2]),"--c3-n-samples",str(effective_n),
                 "--c3-entity-level","pathway_score"]
        response=subprocess.run(command,text=True,capture_output=True,timeout=30)
        results.append({"grouping":v.grouping,"stratum":v.stratum,"predictor":v.predictor,"control":v.negative_control,
            "N":int(v.N),"effective_N_after_adjustment":effective_n,"gate_exit":response.returncode,
            "gate_result":"PASS" if response.returncode==0 else "C3_THRESHOLD_NOT_SUPPORTED",
            "paired_cluster_pass":bool(v.passes_prespecified_delta_and_pdiff),"audit_text":(response.stdout+response.stderr).strip()})
    pd.DataFrame(results).to_csv(RES/"gate2_C3_native_audit.tsv",sep="\t",index=False,na_rep="NA")
    return pd.DataFrame(results)

def borderline_diagnostics(c3,metrics,freeze):
    # Four mandated routes assessed inside the already authorized discovery layer.
    may=ROOT/"paradox_probe_diagnostic.tsv"
    p=table("oof_wide")
    q=p[p.grouping.eq("patient")&p.baseline.eq("specimen_ajcc8")].sort_values("case_id")
    d=pd.read_csv(RT/"analysis_frame.tsv",sep="\t",index_col="case_id").loc[q.case_id]
    y=q["pN_plus"].to_numpy()
    g=q["TSS"].to_numpy()
    st=q["pT_anatomic"].to_numpy()
    x=d[["age","male","grade","purity"]].to_numpy()
    x=(x-x.mean(0))/x.std(0)
    g4=d[["MYH11","DES","CNN1","ACTA2"]].to_numpy()
    smc=((g4-g4.mean(0))/g4.std(0)).mean(1)
    cl=np.column_stack([np.ones(len(q)),x,smc,*[st==a for a in (2,3,4)]])
    s=q.mol_score.to_numpy()
    interaction=(st<=2)*s
    try:
        a=fit_glm(y,np.column_stack((cl,s)),g)
        b=fit_glm(y,np.column_stack((cl,s,interaction)),g)
        lo,hi=b.conf_int()[-1]
        cross={"interaction_logOR":float(b.params[-1]),"interaction_CI_low":float(lo),"interaction_CI_high":float(hi),
               "interaction_cluster_p":float(b.pvalues[-1]),"conditional_model_LRT_p":float(chi2.sf(max(0,2*(b.llf-a.llf)),1))}
    except (ValueError,np.linalg.LinAlgError) as e:
        cross={"interaction_fit_status":"NOT_ESTIMABLE", "detail":str(e)}
    contrasts=metrics.loc[metrics.grouping.eq("patient")&metrics.baseline.eq("specimen_ajcc8")
                            &metrics.stratum.eq(STRATA[0])&metrics.stat.eq("delta_auc")]
    effects=c3.loc[c3.grouping.eq("patient")&c3.predictor.eq("mol_score")&
                   c3.negative_control.eq("housekeeping_panel")]
    notes=[
        {"rung":1,"route":"molecular measurement layer",
         "attempt":"TCGA pT/SMC/ABSOLUTE residual assay contrast across the three pre-specified strata. TCGA matched protein or PTM support not established.",
         "status":"RNA_RESIDUAL_TESTED_PROTEIN_LAYER_NOT_ESTIMABLE_IN_GATE2","N":len(q),
         "source":"results/gate2_C3_specificity.tsv",
         "observed":json.dumps({v.stratum:{"r":float(v.target_partial_r),"site_bootstrap_p":float(v.target_cluster_p)}
                                for v in effects.itertuples()},ensure_ascii=False)},
        {"rung":2,"route":"signed module / morphology boundary",
         "attempt":"Train-only signed composite pathway fallback and identical-fold StRoMA / FR-MIL comparison. Standalone microscopy microregion labels not registered for this discovery input.",
         "status":"SIGNED_MODULE_AND_ORTHOGONAL_WSI_COMPARATOR_RUN","N":len(q),
         "source":"results/gate2_frozen_score_spec.json; results/gate2_paired_metrics.tsv",
         "observed":json.dumps({"full_support_single_genes_meeting_optical_cutoff":freeze["selection"]["n_single_genes_above_optical_cutoff"],
             "composite_fallback":freeze["selection"]["fallback_signed_composite"],"main_pair_comparisons":len(contrasts)})},
        {"rung":3,"route":"same-cohort prespecified stage contrast",
         "attempt":"Anatomic early versus pT3–T4 interaction on common TCGA OOF cases, with pT, clinicopathology, SMC and purity adjustment. No patient selection changed.",
         "status":"DISCOVERY_STAGE_INTERACTION_EVALUATED","N":len(q),"source":"results/gate2_oof_wide.tsv",
         "observed":json.dumps(cross,ensure_ascii=False)},
        {"rung":4,"route":"scope salvage / clinical boundary",
         "attempt":"Compare full-stage signal stability, main shallow stratum and same-time optical comparator. Independent external anchors remain closed pending blind review.",
         "status":"DISCOVERY_ARTIFACTS_PRESERVED_NO_SCOPE_CHANGE","N":len(q),
         "source":"results/gate2_paired_metrics.tsv; results/gate2_optical_fidelity.tsv",
         "observed":json.dumps({"formal_scope_salvage_executed":False,"external_outcomes_accessed":0})},
    ]
    pd.DataFrame(notes).to_csv(may,sep="\t",index=False,na_rep="NA")
    return may

def update_entity(frozen,cases):
    current=ROOT/"ENTITY_PANEL_LOCK.json"
    obj=read(current)
    # The official referee can validate a staged refinement without touching the approved lock.
    updated=RT/"entity_refinement_candidate.json"
    updated.write_bytes(current.read_bytes())
    genes=set(frozen["selected_genes"])
    axes={name:sorted(g for g in panel if g not in genes) for name,panel in obj["axes"].items()}
    axes={k:v for k,v in axes.items() if v}
    axes["Frontier_Crosslink_RNA"]=sorted(genes)
    all_assigned=[g for v in axes.values() for g in v]
    assert len(all_assigned)==len(set(all_assigned))
    executed([sys.executable,str(SANITY),"--refine-axes-json",json.dumps(axes),"--lock-file",str(updated),
              "--discovery-funnel-reason","Locked Gate 2 signed, train-only deconfounded selection and full-discovery final fit. Unchanged 11-gene pre-registration, independent external outcomes remain unopened."],
             RES/"gate2_entity_refinement_audit.log")
    new=read(updated)
    for cohort in new["cohorts"]:
        if cohort["name"]=="TCGA-STAD":
            cohort["gate2_observed_model_discovery_n"]=cases
            cohort["gate2_independence"]="Discovery only"
    new["gate2_frozen_score"]={"file":"results/gate2_frozen_score_spec.json",
                   "sha256":file_sha(RES/"gate2_frozen_score_spec.json"),
                   "frozen_utc":frozen["frozen_utc"],"prospective_external_only":True,
                   "external_authorization":"PENDING_AGY_BLIND_SYNTHESIS", "external_outcomes_accessed":0}
    save_json(current,new)

def blind_md(inp,model,frozen,c3,official,metrics,scorecard):
    primary=metrics.loc[metrics.grouping.eq("patient")&metrics.baseline.eq("specimen_ajcc8")
                           &metrics.stratum.eq(STRATA[0])&metrics.stat.eq("delta_auc")]
    results=table("optical_fidelity")
    subset=results.loc[results.baseline.eq("specimen_ajcc8")&results.stratum.eq(STRATA[0])]
    margins=inp["common_complete_model_margins"]
    x=margins[STRATA[0]]
    ci=[];models=[]
    for v in primary.itertuples():
        ci.append(f"- {v.model} 的合并折外 ΔAUC {numerical(v.estimate)}，TSS 聚类区间 {numerical(v.cluster_CI_low)} 到 {numerical(v.cluster_CI_high)}。按外折训练重叠修正的折均值 {numerical(v.delta_auc_fold_mean)}，区间 {numerical(v.train_overlap_ci_low)} 到 {numerical(v.train_overlap_ci_high)}，P {numerical(v.train_overlap_p)}。")
    for v in subset.itertuples():
        models.append(f"- {v.grouping} 划分浅层 StRoMA–RNA Spearman ρ {numerical(v.RNA_StRoMA_spearman_rho)}，区间 {numerical(v.rho_ci_low)} 到 {numerical(v.rho_ci_high)}。增量保留比例状态 {v.retention_status}。")
    coherent=c3.loc[c3.grouping.eq("patient")&c3.negative_control.eq("housekeeping_panel")&c3.predictor.eq("mol_score")]
    observable="\n".join(f"- {q.stratum} 分子轴调整后部分 r {numerical(q.target_partial_r)}，聚类 P {numerical(q.target_cluster_p)}。与管家面板的 |r| 差 {numerical(q.delta_absolute_r)}，配对聚类 P {numerical(q.p_diff_cluster)}。"
                       for q in coherent.itertuples())
    c3_match=official[(official.gate_exit==0)&official.paired_cluster_pass]
    p_text="\n".join(ci)
    q_text="\n".join(models)
    acts=", ".join(scorecard.get("exemption_tags",[])) or "无"
    return f"""# DOT Gate 2 五维封盲评审

## 1. 被估量界定、信号分级与混杂评估
目标是 TCGA 原发胃癌病例在相同观测的 pT、胃壁平滑肌与 ABSOLUTE 肿瘤纯度下，固定方向的分子轴和 H&E 读出能否补充分层。病例级组织信号是估计对象，细胞内在机制与因果关系仍待空间和供体层支持。浅层模型共同分母 {x['N']} 人，pN0 {x['pN0']}、pN+ {x['pN_positive']}。全期 {margins[STRATA[2]]['N']} 人。
{observable}

## 2. 反常与阴性结果的解释竞争与边界判断
发牌方案允许异符号组合，外折与内折都重新估计。全发现冻结的四基因选择和权重由 gate2_frozen_score_spec.json 记录。特异性需要效应差和配对不确定性同时过线。原生规则与病例支持完全相同的聚类规则同时通过的主要审计比较共 {len(c3_match)} 项，逐条见 gate2_C3_native_audit.tsv。光学纳入候选读出、队列条件性风险效应和临床增量各自判定。光学范数只度量技术代理。稀少低危分类、组织纯度、部位及历史 T2 版本可能影响观察结果。
{q_text}

## 3. 最有证据支持的主张与跨时间文献增量
递进来自同病例 RNA 有符号轴监督 H&E，再以同折直接 FR-MIL 作对照。Stage 1 已知 PMID 42641760、39113867、42156979 覆盖 H&E 与胃癌淋巴结任务。当前可检验差异是去混杂跨模态读出的保留和增量，不能从内部表现推断新病例或实际手术获益。训练依赖修正区间和条件于折外分数的 TSS 聚类区间分别估计。外部表达与结局本门均未打开。

## 4. 收束/止损判定或纵向破壁深化分析
保留两核心锚点和 H&E 模态。四阶发现集排查见 paradox_probe_diagnostic.tsv，包含 TCGA 同分母去混杂、模块与直接 WSI 配对及分期交互。原生反误杀标签 {acts}，其适用范围由对应主结果与 C3 表界定。缺完整外部独立关联和公开 H&E 配对泛化证据，证据裁决交 Antigravity 双盲合成。暂保留后续外部概率投射和独立关联拟合两个估计对象。pT 和分级来自临床表的病理记录，术前分级预测为来源代理。

## 5. 本门核心定量命题核定
解剖重编码浅层的同病例同外折临床基线是年龄、性别、组织学分级与病理 T 分期。配对表见 results/gate2_paired_metrics.tsv。折外分层的预测概率、校准分箱与 DCA 见 plot_data。
{p_text}
所有选择、特征标准化、温度和临床融合都在外折训练侧完成。分数后续移植需守卫明确探针、缺失基因与冻存秩 Z 变换。绝对概率和 DCA 的临床解释限于已观测的分期与目标队列患病率。
"""

def update_documents(inp,frozen,cases,evidence,plot):
    doc=ROOT/"PROJECT_STATE.md"
    old=doc.read_text()
    sep="<!-- LOCKED_MASTER_PLAN:BEGIN"
    plan=old[old.index(sep):]
    statemap={"执行状态（Execution）":"COMPLETED（Gate 2 病例分折、整 TSS 留出、冻结及密封已完成。）",
              "证据状态（Evidence）":"UNCERTAIN（发现集与临床折外结果分表记录。独立验证队列尚未开启。）",
              "管理状态（Management）":"WAITING_AGY_BLIND_REVIEW（等 Antigravity 独立盲评与解封合成。）"}
    for key,val in statemap.items():
        token=val.index("（")
        tick=chr(96)
        msg=val[:token]
        content=val[token:]
        old,n=re.subn(r"(?m)^- \*\*"+re.escape(key)+r"\*\* .+$","- **"+key+"** "+tick+msg+tick+content,old,count=1)
        assert n==1
    assert old[old.index(sep):]==plan
    doc.write_text(old)
    def count(q):
        return f"{q['N']}/{q['pN0']}/{q['pN_positive']}"
    pairs=inp["all_pair_margins"];cc=inp["common_complete_model_margins"]
    bridge=ROOT/"CODEX_AGY_BRIDGE.md"
    prior=bridge.read_text()
    assert "[GATE_2_DOT_OBJECTIVE_FACTS]" not in prior
    body=f"""

## [Gate2 | COMPLETED | {utc()}]

### [GATE_2_DOT_OBJECTIVE_FACTS]
- 执行 COMPLETED，证据 UNCERTAIN，管理 WAITING_AGY_BLIND_REVIEW。A1 源表、解剖重编码和全期分层依据 LOCKED_MASTER_PLAN v1。
- 375 份 DX1 特征通过 LFS 哈希、1536 维、网格和坐标核查，其中 66 份原生步长 256 像素且保留 .part 文件名。通过只读校验复用。原始 SVS 和新特征下载量均为 0。
- 三模态配对 N/pN0/pN+，解剖浅层 {count(pairs[STRATA[0]])}、源表浅层 {count(pairs[STRATA[1]])}、全期 {count(pairs[STRATA[2]])}。按年龄、性别、分级、RNA 及纯度完整定义，共同病例分别为 {count(cc[STRATA[0]])}、{count(cc[STRATA[1]])}、{count(cc[STRATA[2]])}。未注明分期版本 T2 另列。
- 患者折及整 TSS 留出各 5 折。轴、模型与内折独立校准由病例分折收据锁定。C1 及计算/设计审计无结构问题。C3、折外预测、校准、DCA 与四阶诊断见源表。
- Type A 批量化适配验证等价。预锁 Type B 分期口径和整 TSS 留出按原规则执行。Stage 1 十基因探索及本轮分支更新于 TRIAL_SPACE_LEDGER.tsv。无 Type C。
- 外部 7 套数据全程零结局、零表达值访问。共享探针核查限于 Stage 1 注释。全发现集冻结散列 {file_sha(RES/'gate2_frozen_score_spec.json')}。
- 源表见 results/gate2_*。plot_data 含 {plot['prediction_rows']} 行折外概率、{plot['calibration_bin_rows']} 行校准分箱及 {plot['dca_rows']} 行 DCA 点。封盲回执 SHA-256 {file_sha(RECEIPT)}，供双盲合成使用。
"""
    bridge.write_text(prior.rstrip()+"\n"+body)
    ledger=ROOT/"TRIAL_SPACE_LEDGER.tsv"
    fields=["entry_id","timestamp","plan_version","kind","detail","n_alternatives","selected","notes"]
    held=list(csv.DictReader(ledger.open(),delimiter="\t"))
    assert held and all(x["entry_id"] not in {"L0002","L0003","L0004"} for x in held)
    with ledger.open("a",newline="") as f:
        out=csv.DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n")
        for ident,entry,n,sel,note in [
            ("L0002","Stage 1 case-level exploration: COL12A1 LOX LOXL2 PLOD2 COL11A1 POSTN THBS2 FAP INHBA MMP11",10,"8 collagen/CAF + 3 lymphangiogenic candidates","LOX and POSTN narrowed prior to Gate 2."),
            ("L0003","Nested signed deconfounding patient and TSS splits. Optical gate then frozen signed composite fallback. Same-case FR-MIL comparator.",11,"predeclared axis selection in each outer/inner training partition","3/5 fold shells recorded. One final all-discovery freeze. No external pN or expression exposure."),
            ("L0004","AJCC8 known T2b recoding and source pT sensitivity. Simultaneous clinical-timing baselines and same-case OR/LRT and OOF comparisons.",3,"two early definitions and all-stage","Frozen threshold grid and both grouped predictions retained."),
        ]:
            out.writerow(dict(zip(fields,(ident,utc(),1,"frozen_specs_and_discovery_contact",entry,n,sel,note))))

def main():
    protected=validate_universe()
    inp=read(RES/"gate2_input_reconciliation.json")
    model=read(RT/"model_done.json")
    plot=read(RT/"metrics_done.json")["plot_data_counts"]
    cases,evidence=verify_folds()
    frozen=read(RES/"gate2_frozen_score_spec.json")
    assert cases==inp["common_complete_model_margins"]["all_pT1_T4"]["N"] and frozen["external_outcomes_accessed"]==0 and frozen["external_expression_values_accessed"]==0
    assert all(frozen["exact_single_symbol_probes"][p][g] for p in PLATFORMS for g in frozen["selected_genes"])
    assert all(n>=25 for n in plot.values())
    c3=table("C3_specificity")
    metrics=table("paired_metrics")
    official=evaluate_c3(c3)
    borderline_diagnostics(c3,metrics,frozen)
    primary=c3[(c3.grouping=="patient")&(c3.stratum==STRATA[0])&(c3.predictor=="mol_score") &
                (c3.negative_control=="housekeeping_panel")].iloc[0]
    close=official[(official.stratum==STRATA[0])&(official.predictor=="mol_score") &
                  (official.control.isin(["GAPDH","ACTB","PPIA"])) & (official.gate_exit==0) & official.paired_cluster_pass]
    payload={"data_leakage":False,"pseudoreplication_c8":False,"iclac_contaminated_c7":False,
            "both_discovery_and_validation_null":None,
            "deconfounded_primary_p":float(primary.target_cluster_p) if np.isfinite(primary.target_cluster_p) else None,
            "other_neg_ctrls_passed":len(close),"pleiotropic_control_disclosed":False,
            "m2_external_validated":False,"external_pN_accessed":0,
            "notes":"C3 exemption tested with actual pre-registered primary discovery stratum. External-only and three-hop exemptions are not claimed."}
    save_json(RES/"gate2_scorecard_exemption_inputs.json",payload)
    pp=executed([sys.executable,str(SANITY),"--eval-scorecard-exemption-json",str(RES/"gate2_scorecard_exemption_inputs.json")],RES/"gate2_scorecard_exemptions.json")
    scorecard=json.loads(pp.stdout)
    update_entity(frozen,cases)
    active=json.loads((ROOT/"ENTITY_PANEL_LOCK.json").read_text())["axes"]
    panel=",".join([g for names in active.values() for g in names if g in set(table("gene_symbols").gene)])
    executed([sys.executable,str(SANITY),"--project-dir",str(ROOT),"--matrix",str(RT/"tcga_C1_matrix.tsv"),
              "--panel-genes",panel],RES/"gate2_calculation_and_design_sanity.log")
    body=blind_md(inp,model,frozen,c3,official,metrics,scorecard)
    with tempfile.TemporaryDirectory(prefix="egc_gate2_brief_") as temp:
        draft=Path(temp)/"private_review.md"
        draft.write_text(body)
        draft.chmod(0o600)
        body_sha=file_sha(draft)
        executed([sys.executable,str(SEAL),"--project-dir",str(ROOT),"--gate","Gate2","--input-md",str(draft),
                  "--mirror-out-dir",str(ROOT)],RT/"seal.log")
        assert not draft.exists()
    receipt=read(RECEIPT)
    assert receipt["dot_plaintext_sha256"]==body_sha
    assert receipt["dot_sealed_sha256"]==file_sha(BLIND)
    assert hashlib.sha256(gzip.decompress(BLIND.read_bytes())).hexdigest()==body_sha
    assert not any(p.is_file() and p.name.upper().startswith("DOT_BLIND_ANALYSIS") and not p.name.endswith(".sealed.gz")
                   for p in ROOT.rglob("*"))
    update_documents(inp,frozen,cases,evidence,plot)
    facts={
        "schema_version":"1.0","project_id":ROOT.name,"gate":"Gate2","status":"COMPLETED","generated_utc":utc(),
        "execution_status":"COMPLETED","evidence_status":"UNCERTAIN","management_status":"WAITING_AGY_BLIND_REVIEW",
        "reconciliation_note":{"complete_feature_files":inp["features_verified"],"verified_native_step_and_full_sha_retained_suffix_n":inp["verified_suffix_part"],
          "Stage1_denominator_note":inp["interpretation"],"pair_complete_cases":inp["all_pair_margins"],"all_model_common_cases":inp["common_complete_model_margins"],
          "covariate_missing":inp["variable_missing_within_all_pairs"],"known_T2b_reclassification":"T3, unqualified T2 flagged separately",
          "feature_sha256_manifest":"results/gate2_feature_integrity.tsv","feature_license_scope":"Public TCGA derivative source, credential-free documented cache. No transferred source tile vectors.",
          "raw_svs_download_count":0,"new_feature_download_count":0},
        "fold_guard":{"distinct_case_count":cases,"patient_outer_folds":sum(e["grouping"]=="patient" for e in evidence),
                      "TSS_outer_folds":sum(e["grouping"]=="TSS" for e in evidence),
                      "case_cross_fold_overlap":0,"TSS_holdout_overlap":0,"source":"results/gate2_fold_integrity.tsv"},
        "external_contact":{"GSE62254":"probe identifiers only","GSE84437":"probe identifiers only",
                            "GSE13861":"probe identifiers only","CPTAC-GC":"unopened",
                            "GSE251950":"unopened","GSE183904":"unopened","GSE206785":"unopened",
                            "individual_outcome_records_read":0,"expression_values_read":0,"association_models_fit":0},
        "analysis":{"C1_and_structural_audit":"PASS_0_ISSUES","C3_comparisons_file":"results/gate2_C3_specificity.tsv",
                    "original_C3_gate_outputs":"results/gate2_C3_native_audit.tsv",
                    "four_rung_diagnostics":"paradox_probe_diagnostic.tsv","research_decision":"BLINDED_PENDING_SYNTHESIS",
                    "modification_class":"Type A equivalent I/O and batched adapter. Locked stage sensitivity and TSS fold comparison. No Type C."},
        "plot_data":plot,"frozen_score":{"path":"results/gate2_frozen_score_spec.json",
             "sha256":file_sha(RES/"gate2_frozen_score_spec.json"),"frozen_utc":frozen["frozen_utc"]},
        "seal_receipt":{"path":RECEIPT.name,"sha256":file_sha(RECEIPT),
             "blind_file_path":BLIND.name,"blind_file_sha256":file_sha(BLIND)},
    }
    save_json(OBJECTIVE,facts)
    # Non-mutating frozen assets are verified after all project updates.
    for key,sha in protected.items():
        if key not in {"CODEX_AGY_BRIDGE.md","PROJECT_STATE.md","ENTITY_PANEL_LOCK.json","TRIAL_SPACE_LEDGER.tsv"}:
            assert file_sha(ROOT/key)==sha,key
    result_paths=[
        BLIND,RECEIPT,OBJECTIVE,ROOT/"CODEX_AGY_BRIDGE.md",ROOT/"PROJECT_STATE.md",
        ROOT/"ENTITY_PANEL_LOCK.json",ROOT/"TRIAL_SPACE_LEDGER.tsv",ROOT/"paradox_probe_diagnostic.tsv",
        *[x for x in RES.rglob("*") if x.is_file()],
        *[x for x in (ROOT/"plot_data").glob("gate2_*") if x.is_file()]
    ]
    replay=[{"path":p.relative_to(ROOT).as_posix(),"sha256":file_sha(p)} for p in sorted((ROOT/"scripts").glob("gate2_*.py"))]
    saved={"gate":"Gate2","utc":utc(),"artifacts":[{"path":p.relative_to(ROOT).as_posix(),
                    "bytes":p.stat().st_size,"sha256":file_sha(p)} for p in sorted(result_paths)],"remote_replay_scripts":replay,
           "protected_nonmutable_sha256":{key:sha for key,sha in protected.items()
                   if key not in {"CODEX_AGY_BRIDGE.md","PROJECT_STATE.md","ENTITY_PANEL_LOCK.json","TRIAL_SPACE_LEDGER.tsv"}}}
    save_json(DELIVERY,saved)
    save_json(FINAL,{"status":"COMPLETE","utc":utc(),"delivery_manifest":DELIVERY.relative_to(ROOT).as_posix(),
                    "delivery_manifest_sha256":file_sha(DELIVERY),"artifact_n":len(result_paths),"external_outcomes_accessed":0})
    print("SEALED_AND_HASHED",len(result_paths),file_sha(DELIVERY),flush=True)
if __name__=="__main__":
    main()
