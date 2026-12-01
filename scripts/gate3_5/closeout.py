"""Verify saved Gate 3–5 assets and publish the factual handoff."""
import argparse
from collections import Counter
from datetime import datetime
import importlib.util
import math
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from common import ROOT, SHARED, WORK, RESULTS, PLOT, SCOUT, PLAN, SPEC, SPEC_HASH, utc, sha, load, dump, freeze, official, tsv

GATE = 'Gate3_5_Express'
SEAL = ROOT/f'DOT_BLIND_ANALYSIS_{GATE}.sealed.gz'
RECEIPT = ROOT/f'dot_seal_receipt_{GATE}.json'
FACTS = ROOT/f'objective_facts_{GATE}.json'

def read_table(rel):
    data = pd.read_csv(ROOT/rel, sep='\t')
    data.insert(0,'source_line',data.index+2)
    return data

def rows(frame, sel, fields=None):
    data = frame.loc[sel] if sel is not None else frame
    if fields:
        data=data[['source_line',*fields]]
    return data.astype(object).where(data.notna(),None).to_dict('records')

def single(frame, sel, fields):
    data=rows(frame,sel,fields)
    if len(data)!=1:
        raise ValueError(f'Unexpected source cardinality: {len(data)}')
    return data[0]

def scope_audit():
    spec=freeze()
    entity=load(ROOT/'ENTITY_PANEL_LOCK.json')
    assert set(entity['axes']['Frontier_Crosslink_Locked_4Gene'])==set(spec['selected_genes'])
    started=load(WORK/'gate4_precontact_receipt.json')
    contact=load(WORK/'gate4_endpoint_contact_receipt.json')
    assert started['outcomes_decoded']==0 and contact['state']=='COMPLETE'
    assert contact['precontact_sha256']==sha(WORK/'gate4_precontact_receipt.json')
    assert datetime.fromisoformat(spec['frozen_utc'].replace('Z','+00:00'))<datetime.fromisoformat(started['timestamp'])<datetime.fromisoformat(contact['release_utc'])
    for approval,endpoint in zip(started['cohorts'],contact['cohorts']):
        name=approval['cohort']
        assert name==endpoint['cohort'] and approval['C1_pass'] and approval['outcome_values_decoded']==0
        assert approval['scores_sha256']==sha(WORK/f'{name}_precontact_scores.tsv')
        assert endpoint['join_sha256']==sha(WORK/f'{name}_external_join.tsv')
    counts = read_table('results/gate4_denominators.tsv')
    assert (counts.N==counts.source_n).all() and (counts.N==counts.pN0+counts.pN_positive).all()
    assert counts[['cohort','stratum']].duplicated().sum()==0
    for _,row in counts.iterrows():
        if row.stratum=='anatomical_pT1_T2' and row.cohort=='GSE13861':
            expected=(6,5,1)
        else:
            expected={
                ('GSE62254','source_T2'):(186,31,155),('GSE62254','all_source_pT'):(298,38,260),
                ('GSE84437','all_source_pT'):(433,80,353),('GSE84437','source_pT1_T2'):(49,18,31),
                ('GSE13861','all_source_pT'):(60,17,43),('GSE13861','source_pT1_T2'):(25,12,13),
            }[(row.cohort,row.stratum)]
        assert (row.N,row.pN0,row.pN_positive)==expected
    for gate in (3,4):
        text=(RESULTS/f'gate{gate}_calculation_and_design_sanity.log').read_text()
        assert 'PASS (0 ISSUES)' in text
    assert all(v['native_panel_rc']==0 for v in load(WORK/'gate3_scrna_done.json')['c1_audit'].values())
    assert load(WORK/'gate3_cptac_done.json')['C1_rc']==0
    stages = read_table('results/gate3_visium_section_C1.tsv')
    assert len(stages)==10 and stages[stages.lesion.eq('primary')].donor_id.nunique()==9
    assert len(stages[stages.lesion.ne('primary')])==1 and (stages.active_frozen_rank_genes==10).all()
    sc=read_table('plot_data/gate3_scrna_donor_compartments.tsv')
    assert not sc.duplicated(['source','donor_id','compartment']).any()
    spa=read_table('plot_data/gate3_visium_interface_spots.tsv')
    assert not spa.duplicated(['sample_id','barcode']).any()
    assert set(spa[spa.lesion.ne('primary')].donor_id)=={'GC6'}
    proteins=read_table('plot_data/gate3_cptac_protein_patients.tsv')
    assert proteins.Case.is_unique and proteins.Sample.is_unique
    ext=read_table('plot_data/gate4_patient_probabilities.tsv')
    assert not ext.duplicated(['cohort','stratum','track','person_id']).any()
    assert ext[['probability_baseline','probability_plus']].apply(lambda s:s.between(0,1).all()).all()
    ws=read_table('plot_data/gate5_wsi_tile_attention_examples.tsv')
    assert not ws.duplicated(['slide_id','tile_native_index']).any()
    assert ws.case_id.nunique()==load(WORK/'gate5_optical_done.json')['cases']==8
    eps=read_table('results/gate5_wsi_attention_readback.tsv')
    assert (eps[['abs_stroma_logit_error','abs_frmil_logit_error']]<5e-5).all().all()
    assert eps.TSS_kept_out_training_and_calibration.all()
    nk=read_table('results/gate5_inhouse_esd_power_design.tsv')
    assert len(nk)==60 and (nk.attained_exact_power>=nk.desired_power).all()
    assert (nk.one_sided_CP_lower_at_boundary>=nk.lower_sensitivity_limit_S0).all()
    assert (nk.exact_joint_count_assurance>=nk.desired_power).all()
    assert (nk.max_exact_specificity_CI_halfwidth<=nk.specificity_CI_halfwidth_target).all()
    wet=read_table('results/gate5_wetlab_relay_bait.tsv')
    expr=wet[wet.row_type.eq('DepMap verified expression')]
    assert len(expr)==5 and expr.DepMap_ModelID.is_unique
    assert expr[['COL11A1','FAP','PDPN','LOXL2']].notna().all().all()
    assert load(WORK/'gate5_relay_done.json')['hard_exclusions_verified']==4
    assert load(WORK/'gate5_relay_done.json')['publisher_MD5_verified']
    audited=load(WORK/'gate3_5_plot_data_audit.json')
    assert not audited['violations']
    for file in PLOT.glob('*.tsv'):
        with file.open() as s:
            assert sum(1 for _ in s)-1>=25,file
    return spec,started,contact,counts

def tier_audit(denominators):
    path=SHARED/'audit_calculation_and_design_sanity.py'
    module=importlib.util.spec_from_file_location('firewall',path)
    source=importlib.util.module_from_spec(module)
    module.loader.exec_module(source)
    scout=load(SCOUT)['layer_B']['cohorts']
    auc=read_table('results/gate4_prediction_increment.tsv')
    assoc=read_table('results/gate4_adjusted_OR_LRT.tsv')
    out=[]
    for row in denominators.itertuples():
        ok=(auc.cohort==row.cohort)&(auc.stratum==row.stratum)&(auc.track=='A_frozen_no_refit')
        p=auc.loc[ok].iloc[0]
        m=assoc.loc[(assoc.cohort==row.cohort)&(assoc.stratum==row.stratum)&
                    (assoc.specification=='main')&(assoc.exposure=='Frontier_Crosslink_RNA')].iloc[0]
        if row.stratum=='anatomical_pT1_T2':
            original=scout[row.cohort]['anatomy_harmonized_T2b_to_T3']['pT1-T2']
        else:
            lookup={'all_source_pT':'pT1-T4','source_T2':'pT2','source_pT1_T2':'pT1-T2'}
            original=scout[row.cohort]['strata'][lookup[row.stratum]]
        preflight_hw=original['CI95_halfwidth_auc_at_0_5']
        common={'name':row.cohort,'matrix_source':'author_processed','c1_pass':True,
            'contact_history':'metadata_only','min_events_per_stratum':min(row.pN0,row.pN_positive),
            'n_total':row.N}
        a_tier,a_reas=source.classify_cohort_tier({**common,'ci_metric':'auc','ci_halfwidth':preflight_hw})
        o_tier,o_reas=source.classify_cohort_tier({**common,'ci_metric':'or','ci_halfwidth':m.log_OR_CI_halfwidth,
                                                                  'multivariable_adjusted':True,'n_covariates':3})
        out.append({'cohort':row.cohort,'stratum':row.stratum,'N':row.N,'pN0':row.pN0,'pN_positive':row.pN_positive,
                    'pre_pN_contact_history':'metadata_only','post_pN_contact_history':'used_in_Gate4_validation',
                    'prespecified_role':row.C6_role,'source_AUC_design95_CI_halfwidth':preflight_hw,
                    'C6_design_tier':a_tier,'C6_design_reasons':' | '.join(a_reas),
                    'observed_AUC95_CI_halfwidth':(p.auc_plus_ci_high-p.auc_plus_ci_low)/2,
                    'observed_delta_AUC95_CI_halfwidth':(p.delta_auc_ci_high-p.delta_auc_ci_low)/2,
                    'observed_log_OR95_CI_halfwidth':m.log_OR_CI_halfwidth,'C6_log_OR_precision_tier':o_tier,
                    'C6_log_OR_precision_reasons':' | '.join(o_reas),
                    'GSE13861_cohort_role_cap':'supporting' if row.cohort=='GSE13861' else None})
    tsv(RESULTS/'gate4_C6_evidence_tiers.tsv',out)

def rescue_readback():
    table=read_table('paradox_probe_diagnostic.tsv')
    if len(table)>4:
        assert table.at[4,'route'].startswith('Gate3–5')
        return
    old=table.drop(columns=['source_line']).to_csv(sep='\t',index=False,na_rep='NA')
    original=(ROOT/'paradox_probe_diagnostic.tsv').read_text()
    assert old.splitlines()[0]==original.splitlines()[0]
    details = [
        (1,'Gate3–5 discovery molecular measurement','Check same-patient protein input and read back frozen TCGA RNA after confounder adjustment',
         'DISCOVERY_RNA_RESIDUAL_REUSED_PROTEIN_PAIR_NOT_ESTIMABLE','322',
         'results/gate2_C3_specificity.tsv; metadata/gate2/runtime/analysis_frame.tsv',
         'No matched four-protein discovery input. Planned CPTAC total-protein boundary used only its specified pT models.'),
        (2,'Gate3–5 spatial or compartment scale','Check spatial resolution and read back both same-fold TSS optical models and signed module',
         'DISCOVERY_OPTICAL_ASSAY_REUSED_SUB25UM_INPUT_UNAVAILABLE','322',
         'results/gate5_optical_attenuation.tsv; results/gate5_crossmodal_performance.tsv',
         'Cached embeddings do not supply sub-25 μm molecular localization. Visium mixed-spot resolution is 55 μm. No feature reselection.'),
        (3,'Gate3–5 clinical effect modification','Read back locked TCGA stage-by-score interaction and both recorded stage definitions',
         'DISCOVERY_STAGE_INTERACTION_REUSED','322',
         'paradox_probe_diagnostic.tsv Gate2 rung 3; results/gate2_model_based_OR_LRT.tsv',
         'Existing same-case stage interaction P=0.33454. Cohort membership, primary endpoint, and clinical cutoff untouched.'),
        (4,'Gate3–5 review scope','Check scope-salvage precondition against retained discovery and registered external core outcomes',
         'PREREQUISITE_UNMET_EXTERNAL_CORE_DIRECTION_DISAGREEMENT','731',
         'results/gate4_fixed_effect_independent_centers.tsv; results/gate4_adjusted_OR_LRT.tsv',
         'External core cross-center sign disagreement; no Type C. Keep validated internal readouts and retain full external results for blind synthesis.'),
    ]
    import csv
    from io import StringIO
    io=StringIO()
    csv.writer(io,delimiter='\t',lineterminator='\n').writerows(details)
    atomic_text(ROOT/'paradox_probe_diagnostic.tsv',original.rstrip('\n')+'\n'+io.getvalue())

def atomic_text(path,new):
    path=Path(path)
    import os
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(new)
    tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    tmp.replace(path)

def audit():
    spec,started,contact,denom=scope_audit()
    tier_audit(denom)
    rescue_readback()
    tests=[]
    for gate in (3,4,5):
        values={
            'C1':{3:'SC, Visium and CPTAC feature, variance and identity checks',
                  4:'Three author matrices and X/Y positive controls verified before endpoint access',
                  5:'Saved external-fold predictions and tile score parity'}[gate],
            'C2':'Locked signed four-gene axis and ten-gene rank anchor hash verified',
            'C3':{3:'Boundary-specific controls, no inferential label above measured compartment or spot',
                  4:'Three confirmatory-candidate strata lack housekeeping specificity pass; nominal supporting result retained',
                  5:'Discovery C3 and technical proxy readbacks retained without external specificity claim'}[gate],
            'C4':'Not applicable: no molecular dynamics calculation',
            'C5':'Model and stratum denominators reconciled to their individual complete-case masks',
            'C6':{3:'Boundary evidence, direct totals and paired donor counts reported',
                  4:'Three eligible candidate strata; role and observed association precision recorded separately',
                  5:'Twenty-two TSS held out within TCGA; ESD is planning only'}[gate],
            'C7':{3:'Not applicable: clinical tissue only',4:'Not applicable: clinical tissue only',
                  5:'DepMap file identity and ICLAC v14 aliases/accessions verified'}[gate],
            'C8':'Statistical inference uses donors or patients; spots, tiles and wells have subordinate units',
        }
        for key,reason in values.items():
            status='NOT_APPLICABLE' if reason.startswith('Not applicable') else 'VERIFIED'
            if key=='C3' and gate==4:
                status='REVIEW_BOUNDARY_NOT_SUPPORTED_IN_CONFIRMATORY_CANDIDATES'
            tests.append({'gate':gate,'firewall':key,'status':status,'verification':reason})
    tsv(RESULTS/'gate5_C1_C8_readback.tsv',tests)
    ret=official(RESULTS/'gate5_calculation_and_design_sanity.log','--project-dir',ROOT)
    if ret:
        raise RuntimeError('Final project firewall failed')
    terminal=subprocess.run([sys.executable,str(SHARED/'plan_lock.py'),'verify','--project-dir',str(ROOT)],
                            check=True,capture_output=True,text=True)
    verified=load(WORK/'gate3_5_plot_data_audit.json')
    dump(WORK/'gate3_5_final_readback.json',{
      'verified_utc':utc(),'gate':GATE,'project_audit_exit_code':ret,'project_audit_issues':0,
      'plan_lock_verify':terminal.stdout.strip(),'frozen_score_sha256':SPEC_HASH,
      'entity_lock_sha256':sha(ROOT/'ENTITY_PANEL_LOCK.json'),
      'gate3_C1_and_project_audit_source':'results/gate3_calculation_and_design_sanity.log',
      'gate4_project_audit_source':'results/gate4_calculation_and_design_sanity.log',
      'gate5_project_audit_source':'results/gate5_calculation_and_design_sanity.log',
      'C3_distinct_scientific_resolution':'Candidate strata lack specificity pass. No anti-false-kill waiver activated.',
      'plot_data_richness':verified,
      'outcomes_frozen_prior_to_access':started['outcomes_decoded']==0,
      'outcome_extract_sha256':sha(WORK/'gate4_endpoint_contact_receipt.json'),
    })
    print('Verified saved tables, the 24 per-gate firewall entries, and the locked plan.',flush=True)

def publish(compactor):
    proof=load(WORK/'gate3_5_final_readback.json')
    assert proof['entity_lock_sha256']==sha(ROOT/'ENTITY_PANEL_LOCK.json')
    assert proof['frozen_score_sha256']==sha(SPEC)
    seal=load(RECEIPT)
    assert SEAL.stat().st_size>0 and seal['dot_sealed_sha256']==sha(SEAL)
    assert not FACTS.exists()
    assoc=read_table('results/gate4_adjusted_OR_LRT.tsv')
    metrics=read_table('results/gate4_prediction_increment.tsv')
    cal=read_table('results/gate4_calibration_metrics.tsv')
    c3=read_table('results/gate4_C3_specificity.tsv')
    sp=read_table('results/gate3_visium_donor_tests.tsv')
    prot=read_table('results/gate3_cptac_protein_pN.tsv')
    ws=read_table('results/gate5_crossmodal_performance.tsv')
    rc=read_table('results/gate5_optical_attenuation.tsv')
    pwr=read_table('results/gate5_inhouse_esd_power_design.tsv')
    strata=read_table('results/gate4_denominators.tsv')
    tiers=read_table('results/gate4_C6_evidence_tiers.tsv')
    h=m='Frontier_Crosslink_RNA'
    tss=lambda q:q.grouping.eq('TSS')&q.baseline.eq('specimen_ajcc8')&q.stratum.eq('all_pT1_T4')
    measures=['OR','OR_ci_low','OR_ci_high','OR_p','LRT_p']
    af=metrics.track.eq('A_frozen_no_refit')
    ledger=ROOT/'TRIAL_SPACE_LEDGER.tsv'
    ledger_old=ledger.read_text()
    assert 'Gate3_5_Express closeout' not in ledger_old
    nextid=max(int(m) for m in re.findall(r'^L(\d+)\t',ledger_old,flags=re.M))+1
    timestamp=utc()
    entries=[
      ['boundary_analysis','Gate3_5_Express closeout Step 2 CAF/SMC/epithelium, spatial and TMT',3,
       'Donor pseudobulk, nine primary Visium donors, pT-adjusted CPTAC complete cases',
       'Paired metastasis and source-epithelium proxy designated separately. No tumor-stage label inferred for single-cell sources.'],
      ['external_validation_contact','Gate3_5_Express closeout Step 3 frozen probability and adjusted association',3,
       'Locked expression probes/ranks before pN outcomes. All three source cohorts and locked strata',
       'Source stages reconcile exactly. C1 preflight and pN first-contact receipt in metadata/gate3_5. No outcomes from excluded extension.'],
      ['predeclared_sensitivity','Gate3_5_Express closeout Stage 3 clinical and scale boundaries',3,
       'ACRG Lauren, ACRG SMC, fixed-sign external feature-row Z contrast',
       'Same-cohort prior shift was a separately specified Track A output. No gene, probe or coefficient re-selection.'],
      ['discovery_readback_and_design','Gate3_5_Express closeout Step 4 optical attenuation and proposed handoffs',3,
       'Saved OOF fold predictions, exact ESD design, ICLAC filtered DepMap plus lab parameter proposal',
       'Saved Gate 2 checkpoints reused. No new model training, cohort redesign or clinical recommendation.'],
    ]
    new_table=''.join('\t'.join(map(str,[f'L{nextid+i:04d}',timestamp,1,*e]))+'\n' for i,e in enumerate(entries))
    state=ROOT/'PROJECT_STATE.md'
    old=state.read_text()
    plan_marker='<!-- LOCKED_MASTER_PLAN:BEGIN'
    plan_before=old[old.index(plan_marker):]
    model_notes=(
      '- **执行状态（Execution）** `COMPLETED`（Gate 3–5 Express 核验、密封与双端交付。）\n'
      '- **证据状态（Evidence）** `EXTERNAL_CROSS_CENTER_GENERALIZATION_NOT_SUPPORTED`（ACRG 源表 T2 调整关联正向，延世 GSE84437 全期反向。两个中心的全期冻结预测增量区间均跨零。）\n'
      '- **管理状态（Management）** `WAITING_AGY_BLIND_REVIEW`（待 Antigravity 锁定独立盲评后解封。）\n\n'
    )
    head='## 一、当前三维状态（Orthogonal 3D State）\n'
    header,rest=old.split(head,1)
    new_state=header+head+model_notes+rest[rest.index('## 二、已锁定灵魂方向'):]
    assert new_state[new_state.index(plan_marker):]==plan_before
    bridge=ROOT/'CODEX_AGY_BRIDGE.md'
    prior=bridge.read_text()
    assert '[GATE_5_DOT_OBJECTIVE_FACTS]' not in prior
    # Keep the rollup objective marker inside a single current gate section.
    section=f"""## [Gate3_5_Express | COMPLETED | {timestamp}]

**[GATE_5_DOT_OBJECTIVE_FACTS]**

- 执行 COMPLETED，证据 EXTERNAL_CROSS_CENTER_GENERALIZATION_NOT_SUPPORTED，管理 WAITING_AGY_BLIND_REVIEW。冻结评分 SHA-256 和计划 v1 复核通过。
- Gate 3。GSE183904／GSE206785 有 26／24 名原发供体。按每区室 ≥10 细胞，肿瘤来源上皮代理的三联配对有 5／2 名。逐细胞恶性标签不可核实。GSE251950 主分析 9 名供体，GC6 转移片单列。CPTAC 158 例已分期，四蛋白共同可用 65 例，浅层共同可用 4 例。
- Gate 4。三套矩阵在评分固定后、pN 开启前通过 C1。ACRG 源表 T2，调整 OR 1.42（95% CI 1.01–2.01）。ACRG 全期 1.34（0.99–1.81），GSE84437 全期 0.53（0.31–0.91）。两中心固定效应汇总 OR 1.07（0.82–1.39），I² 88.4%。两主中心未重校准预测及 C3 与免拉闸结果见源表。
- Gate 5。TCGA 整中心留出共 322 人、22 个 TSS，临床基线 AUC 0.585，加 RNA 0.634，加 StRoMA 0.591，加 FR-MIL 0.639。8 个病例共 1,024 块瓦片通过已有折外权重回读。ESD 60 个规划情景和 5 个 DepMap 实测细胞系已出表。
- 项目结构审计 0 项，14 张作图源表通过行数与密度审计。三件套及源表路径见 objective_facts_{GATE}.json。封盲回执标记等待独立盲评。
"""
    compactor_path=Path(compactor)
    assert compactor_path.is_file()
    atomic_text(ledger,ledger_old.rstrip('\n')+'\n'+new_table)
    atomic_text(state,new_state)
    atomic_text(bridge,prior.rstrip()+'\n\n'+section)
    p=subprocess.run([sys.executable,str(compactor_path),'--project-dir',str(ROOT)],check=True,capture_output=True,text=True)
    dump(WORK/'gate3_5_bridge_compaction.json',load_json(p.stdout))
    result={
      'schema_version':'1.0','project_id':ROOT.name,'gate':GATE,'status':'COMPLETED',
      'execution_state':'COMPLETED','evidence_state':'EXTERNAL_CROSS_CENTER_GENERALIZATION_NOT_SUPPORTED',
      'management_state':'WAITING_AGY_BLIND_REVIEW','generated_utc':timestamp,
      'frozen_score':{'path':str(SPEC.relative_to(ROOT)),'sha256':SPEC_HASH,'plan_v1_sha256':sha(PLAN)},
      'handoff':{'seal':SEAL.name,'receipt':RECEIPT.name,'sealed_sha256':sha(SEAL),
                 'native_readback':'metadata/gate3_5/gate3_5_final_readback.json'},
      'reconciliation_note':[
        'GSE62254 source T2 186/31/155 and all-stage 298/38/260; GSE84437 all-stage 433/80/353 and shallow 49/18/31; GSE13861 60/17/43. Counts are N/pN0/pN+. All reproduced.',
        'ACRG source T2 column cannot resolve muscularis-only cases. GSE13861 legacy T2b recoding yields 6/5/1 early cases and limits adjustment.',
        'GSE84437 483 source profiles include 50 extension arrays withheld from original-cohort outcome processing. GSE13861 sources include 19 normals and 6 GIST arrays excluded before endpoint access.',
        'CPTAC 158 joint clinically staged tumors, four-protein common mask 65, and 4 early complete cases out of 19 clinically staged early cases.',
        'GSE183904 marker-qualified mural smooth-muscle proxy and GSE206785 author L07 SMC. Observed same-donor epithelial proxies lack cell-level malignant assignment.',
      ],
      'gate3':{
          'scrna':{'source':'results/gate3_scrna_donor_denominators.tsv','counts':rows(read_table('results/gate3_scrna_donor_denominators.tsv'),None),
                   'pairs':'results/gate3_scrna_paired_contrasts.tsv','status':'BOUNDARY_WITH_MALIGNANT_LABEL_NOT_ESTIMABLE'},
          'visium':{'source':'results/gate3_visium_donor_tests.tsv','primary_donors':9,'paired_metastatic_sections':1,
                    'readouts':rows(sp,sp.contrast.isin(['axis_vs_StiffCalc','axis_vs_lymphatic4',
                       'FAP_relative_spatial_distribution','PDPN_relative_spatial_distribution','LOXL2_relative_spatial_distribution']),
                       ['contrast','N_independent','effect','ci_low','ci_high','p_value','p_holm']),
                    'status':'MIXED_SPOT_COLOCALIZATION_BOUNDARY'},
          'CPTAC':{'source':'results/gate3_cptac_protein_pN.tsv','n_clinically_staged':158,
                   'n_four_protein_complete':65,'early_clinically_staged':19,'early_complete':4,
                   'signed_protein_axis_main':single(prot,(prot.model=='pT')&(prot.exposure=='protein_signed_weighted_Z'),
                      ['common_cases','n_pN0','n_pN_positive','OR_per_protein_SD','ci_low','ci_high','p_value'])},
      },
      'gate4':{
        'C1':'metadata/gate3_5/gate4_precontact_receipt.json','outcome_contact':'metadata/gate3_5/gate4_endpoint_contact_receipt.json',
        'denominators':{'source':'results/gate4_denominators.tsv','rows':rows(strata,None)},
        'C6':{'source':'results/gate4_C6_evidence_tiers.tsv','rows':rows(tiers,None)},
        'track_A':{'source':'results/gate4_prediction_increment.tsv','rows':rows(metrics,af,
                    ['cohort','stratum','N','auc_baseline','auc_plus','delta_auc','delta_auc_ci_low','delta_auc_ci_high','delta_auc_delong_p','status'])},
        'calibration':{'source':'results/gate4_calibration_metrics.tsv','plus_frozen':rows(cal,cal.track.eq('A_frozen_no_refit')&cal.model.eq('plus'),
                       ['cohort','stratum','N','Brier','calibration_intercept_slope1','calibration_slope','calibration_ok'])},
        'track_B':{'source':'results/gate4_adjusted_OR_LRT.tsv','axis_rows':rows(assoc,assoc.exposure.eq(h),
                     ['cohort','stratum','specification','N','status',*measures]),
                   'same_center_sensitivity':'results/gate4_yonsei_overlap_audit.json'},
        'specificity':{'source':'results/gate4_C3_specificity.tsv','panel_rows':rows(c3,c3.control.eq('housekeeping_panel'),
                    ['cohort','stratum','specification','N','r_target','absolute_effect_diff','native_C3_diff_P','C3_pass']),
                    'candidate_strata_passed':0,'exemption_source':'results/gate4_scorecard_exemption_summary.tsv'},
        'fixed_effect':{'source':'results/gate4_fixed_effect_independent_centers.tsv',
                        'rows':rows(read_table('results/gate4_fixed_effect_independent_centers.tsv'),None)},
      },
      'gate5':{
          'center_holdout':{'source':'results/gate5_crossmodal_performance.tsv','all_stages':rows(ws,tss(ws),
                                     ['model','N','TSS_n','AUC','delta_auc','Brier'])},
          'optical_readout':{'source':'results/gate5_optical_attenuation.tsv',
             'full_TSS':single(rc,tss(rc),['N','TSS_n','RNA_StRoMA_spearman_rho','rho_ci_low','rho_ci_high','retention_status'])},
          'tile_attention':{'path':'plot_data/gate5_wsi_tile_attention_examples.tsv','examples':8,'tiles':1024},
          'ESD':{'source':'results/gate5_inhouse_esd_power_design.tsv','scenarios':len(pwr),
                 'min_events':int(pwr.pN_positive_min.min()),'max_events':int(pwr.pN_positive_min.max()),
                 'planning_example':rows(pwr,pwr.assumed_pN_positive_prevalence.eq(.12)&pwr.true_sensitivity_S1.eq(.92)&pwr.lower_sensitivity_limit_S0.eq(.85),
                        ['desired_power','pN_positive_min','pN0_min_for_specificity','archival_total_by_expected_evaluable_counts','archival_total_joint_count_assurance']),
                 'specificity_precision_assumption':'Worst-case two-sided 95% Clopper–Pearson halfwidth set to S1–S0 because no independent target halfwidth was specified.'},
          'wetlab_relay':{'source':'results/gate5_wetlab_relay_bait.tsv','measured_cell_lines':5,'assay_executed':False},
      },
      'audit':proof,
      'scope_diagnostics':'paradox_probe_diagnostic.tsv',
    }
    dump(FACTS,result)
    print('Published one objective facts block and retained the locked plan bytes.',flush=True)

def load_json(text):
    import json
    return json.loads(text)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['audit','publish'])
    parser.add_argument('--compactor')
    args=parser.parse_args()
    audit() if args.action=='audit' else publish(args.compactor)
