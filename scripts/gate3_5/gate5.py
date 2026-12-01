"""Readback of saved WSI folds, exact ESD design, and a cell-line assay handoff."""
import argparse
import csv
import hashlib
import math
import re
import sys
import warnings
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, WORK, RESULTS, PLOT, CAF, SPEC_HASH, utc, sha, load, dump, tsv, freeze

BASE = ROOT.parent
RELEASE = 'https://doi.org/10.25452/figshare.plus.27993248.v1'
ICLAC = 'https://iclac.org/databases/cross-contaminations/archive/'
STIFF = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12712361/'
LEC = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8011948/'

def read(name):
    return pd.read_csv(RESULTS/name,sep='\t')

def optical():
    sys.path.insert(0,str(ROOT/'scripts'))
    import torch
    import torch.nn.functional as F
    from gate2_model import Gate2Data, STROMA, FRMIL, tile_batch, batched_position
    torch.set_num_threads(3)
    cases = Gate2Data()
    performance, pair, fidelity = map(read,['gate2_single_model_metrics.tsv','gate2_paired_metrics.tsv','gate2_optical_fidelity.tsv'])
    join_cols=['grouping','baseline','stratum','N','pN0','pN_positive','TSS_n','model']
    a=pair[pair.contrast.eq('model_minus_clinical')] if pair.contrast.eq('model_minus_clinical').any() else pair
    fields=['delta_auc','delta_log_loss','delta_brier','delta_net_benefit_pt0_10']
    summaries=a[a.stat.isin(fields)][join_cols+['stat','estimate']].drop_duplicates(join_cols+['stat'])
    overlay=summaries.pivot(index=join_cols,columns='stat',values='estimate').reset_index()
    tsv(RESULTS/'gate5_crossmodal_performance.tsv',performance.merge(overlay,on=join_cols,how='left',validate='1:1'))
    tsv(RESULTS/'gate5_crossmodal_increment_inference.tsv',pair)
    tsv(RESULTS/'gate5_optical_attenuation.tsv',fidelity)
    tsv(RESULTS/'gate5_technical_proxy_partial.tsv',read('gate2_technical_proxy_partial.tsv'))
    q=read('gate2_oof_wide.tsv')
    tsv(PLOT/'gate5_crossmodal_oof_patients.tsv',q)
    choices=q[q.grouping.eq('TSS')&q.baseline.eq('specimen_ajcc8')].sort_values(['clinical_FRMIL','case_id'])
    # Examples are ranked by held-out probability only. Outcome was not used to select them.
    selected=[*[(v,'low_risk') for _,v in choices.head(4).iterrows()],
              *[(v,'high_risk') for _,v in choices.tail(4).iterrows()]]
    available=np.load(ROOT/'metadata/gate2/runtime/model_tiles.npz',allow_pickle=False)
    original_indices=available['native_indices']
    available.close()
    manifest=read('gate2_case_manifest.tsv').set_index('case_id')
    summaries, tiles, parity = [], [], []
    sc, fc=cases.conf['stroma'],cases.conf['frmil']
    for row,risk in selected:
        k=int(row.outer_fold)
        kpath=RESULTS/'gate2_models'/f'TSS_{k}.pt'
        proof=load(kpath.with_suffix('.json'))
        assert proof['checkpoint_sha256']==sha(kpath)
        assert row.TSS not in proof['train_site_ids'] and row.TSS in proof['test_site_ids']
        state=torch.load(kpath,map_location='cpu',weights_only=True)
        st=STROMA.StRoMAModel(1536,d_model=sc['d_model'],nhead=sc['nhead'],dim_ff=sc['dim_ff'],dropout=sc['dropout'])
        fr=FRMIL.FRMILBagNet(in_dim=1536,hidden_dim=fc['hidden_dim'])
        st.load_state_dict(state['StRoMA'])
        fr.load_state_dict(state['FRMIL'])
        st.eval()
        fr.eval()
        ii=int(np.flatnonzero(cases.ids==row.case_id)[0])
        f,coords,mask=tile_batch(cases,np.array([ii]),sc['max_tiles'])
        x=(torch.as_tensor(f)-state['feature_mean'])/state['feature_SD']
        with torch.no_grad():
            h=st.encoder(st.proj(x)+batched_position(coords,mask,st.d_model),src_key_padding_mask=~mask)
            pool,weight=st.cross_attn(st.cls_token.expand(1,-1,-1),h,h,key_padding_mask=~mask,
                          need_weights=True,average_attn_weights=False)
            reg=st.head(st.norm_out(pool[:,0,:])).item()
            compact=F.relu(fr.proj(x))
            logits=fr.inst_scorer(compact).squeeze(-1).masked_fill(~mask,-torch.inf)
            ix=logits.argmax(dim=1)
            anchor=compact[torch.arange(len(compact)),ix].unsqueeze(1)
            recal=fr.norm(F.relu(compact-anchor+fr.recalib_w(compact)))
            query,key,value=fr.q_proj(anchor),fr.k_proj(recal),fr.v_proj(recal)
            ws=((query@key.transpose(1,2))/math.sqrt(recal.shape[-1])).masked_fill(~mask[:,None,:],-torch.inf).softmax(-1)
            direct=fr.bag_head((ws@value).squeeze(1)).item()
        dr,df=abs(reg-row.stroma_score),abs(direct-row.frmil_logit_raw)
        if max(dr,df)>5e-5:
            raise ValueError(f'Frozen WSI attention readback does not reproduce Gate 2 scores {dr} {df}')
        ok=mask.numpy()[0]
        ix=np.linspace(0,cases.lengths[ii]-1,int(ok.sum()),dtype=int)
        raw_norm=np.linalg.norm(f[0,ok],axis=1)
        # Use unambiguous head and tile indexing for the original CLS attention.
        st_weights=weight[0,:,0,:].mean(0).numpy()[ok]
        fr_weights=ws[0,0,:].numpy()[ok]
        assert abs(st_weights.sum()-1)<1e-5 and abs(fr_weights.sum()-1)<1e-5
        meta={'case_id':row.case_id,'source_TSS':row.TSS,'outer_fold':k,
              'slide_id':manifest.loc[row.case_id,'slide_id'],'example_group':risk,
              'risk_selection':'held-out Clinical plus FR-MIL probability rank',
              'risk_probability':row.clinical_FRMIL,'pN_plus':int(row.pN_plus)}
        for j,(xy,raw_id) in enumerate(zip(coords[0,ok],original_indices[ii,ix])):
            tiles.append({**meta,'tile_native_index':int(raw_id),'grid_x_source_px':int(xy[0]),
                          'grid_y_source_px':int(xy[1]),'StRoMA_cls_attention':st_weights[j],
                          'FR_MIL_attention':fr_weights[j],'FR_MIL_instance_logit':float(logits[0,j]),
                          'FR_MIL_anchor':int(torch.argmax(logits[0]))==j,'UNI2h_feature_L2_norm':raw_norm[j]})
        summaries.append({**meta,'tiles':len(ix),'StRoMA_norm_rank_r':stats.spearmanr(st_weights,raw_norm).statistic,
                          'FR_MIL_norm_rank_r':stats.spearmanr(fr_weights,raw_norm).statistic,
                          'StRoMA_vs_FR_MIL_attention_rank_r':stats.spearmanr(st_weights,fr_weights).statistic,
                          'status':'WITHIN_CASE_DESCRIPTION'})
        parity.append({'case_id':row.case_id,'checkpoint_sha256':sha(kpath),'abs_stroma_logit_error':dr,
                       'abs_frmil_logit_error':df,'TSS_kept_out_training_and_calibration':True})
    tile_frame=pd.DataFrame(tiles)
    assert not tile_frame.duplicated(['slide_id','tile_native_index']).any()
    tsv(PLOT/'gate5_wsi_tile_attention_examples.tsv',tile_frame)
    tsv(RESULTS/'gate5_wsi_attention_case_summary.tsv',summaries)
    tsv(RESULTS/'gate5_wsi_attention_readback.tsv',parity)
    dump(WORK/'gate5_optical_done.json',{'timestamp':utc(),'cases':len(selected),'tiles':len(tiles),
                 'TSS_in_oof_testing':int(choices.TSS.nunique()),'status':'INFERENCE_ONLY_WEIGHTS_REUSED',
                 'g2_source_SHA256':{k:sha(RESULTS/k) for k in ('gate2_oof_wide.tsv','gate2_paired_metrics.tsv','gate2_optical_fidelity.tsv')}})

def binomial_design():
    alpha=.05
    sample=np.arange(1,10001)
    tables=[]
    max_neg={}
    def specificity_n(gap):
        gap=round(gap,12)
        if gap not in max_neg:
            # Worst equal-tailed interval width over every possible specificity numerator.
            for n in range(2,5000):
                k=np.arange(n+1)
                lows=np.r_[0.,stats.beta.ppf(.025,k[1:],n-k[1:]+1)]
                highs=np.r_[stats.beta.ppf(.975,k[:-1]+1,n-k[:-1]),1.]
                hw=float(np.max(highs-lows)/2)
                if hw<=gap:
                    max_neg[gap]=(n,hw)
                    break
        return max_neg[gap]
    def counts_assurance(total,p_event,p_nonevent,n_pos,n_neg):
        xs=np.arange(n_pos,total-n_neg+1)
        return float(np.dot(stats.binom.pmf(xs,total,p_event),
                        stats.binom.sf(n_neg-1,total-xs,p_nonevent/(1-p_event))))
    def assured_min(start,pp,p0,np_,n0_,power):
        lo=np_+n0_-1
        hi=max(start,lo+1)
        while counts_assurance(hi,pp,p0,np_,n0_)<power:
            hi=hi+max(10,hi//10)
        while hi-lo>1:
            md=(lo+hi)//2
            if counts_assurance(md,pp,p0,np_,n0_)>=power:
                hi=md
            else:
                lo=md
        return hi,counts_assurance(hi,pp,p0,np_,n0_)
    for s1,s0 in product([.90,.92,.95],[.80,.85]):
        critical=stats.binom.isf(alpha,sample,s0).astype(int)+1
        attained=stats.binom.sf(critical-1,sample,s1)
        n0,width=specificity_n(s1-s0)
        for power in (.80,.90):
            j=int(np.flatnonzero(attained>=power)[0])
            n1=int(sample[j])
            k=int(critical[j])
            assert stats.binom.sf(k-1,n1,s0)<=alpha+1e-12
            assert not (attained[:j]>=power).any()
            for prevalence in (.08,.10,.12,.15,.20):
                q=.9
                np_,n0_=q*prevalence,q*(1-prevalence)
                study_total=max(math.ceil(n1/np_),math.ceil(n0/n0_))
                m,assurance=assured_min(study_total,np_,n0_,n1,n0,power)
                tables.append({'target_population':'eCuraC-2 ESD with reference additional gastrectomy',
                    'assumed_pN_positive_prevalence':prevalence,'evaluable_proportion':q,
                    'true_sensitivity_S1':s1,'lower_sensitivity_limit_S0':s0,'desired_power':power,
                    'pN_positive_min':n1,'min_true_positives_to_pass':k,'one_sided_alpha':alpha,
                    'attained_exact_power':attained[j],'one_sided_CP_lower_at_boundary':stats.beta.ppf(.05,k,n1-k+1),
                    'pN0_min_for_specificity':n0,'specificity_CI_halfwidth_target':round(s1-s0,12),
                    'max_exact_specificity_CI_halfwidth':width,'specificity_CI_rule':'95% Clopper-Pearson worst case',
                    'archival_total_by_expected_evaluable_counts':study_total,
                    'archival_total_joint_count_assurance':m,'exact_joint_count_assurance':assurance,
                    'assurance_conditions':'Independent participants, q constant across pN classes',
                    'reference_standard':'Surgical pathology pN. Follow-up-only patients not counted as pN0.',
                    'clinical_context_source':'https://pubmed.ncbi.nlm.nih.gov/28397873/',
                    'status':'DESIGN_SCENARIO'})
    tsv(RESULTS/'gate5_inhouse_esd_power_design.tsv',tables)
    tsv(PLOT/'gate5_inhouse_esd_power_grid.tsv',tables)
    dump(WORK/'gate5_esd_done.json',{'timestamp':utc(),'scenarios':len(tables),
       'minimum_event_n':min(row['pN_positive_min'] for row in tables),'maximum_event_n':max(row['pN_positive_min'] for row in tables),
       'assumptions':'Specificity objective set to two-sided exact worst-case halfwidth ≤ S1−S0; both expected and exact count-assured retrieval totals shown.'})

def md5(path):
    digest=hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()

def normalized(value):
    return re.sub(r'[^A-Z0-9]','',str(value).upper())

def relay():
    expression=BASE/'CRC_DryWet_P1_2026/data/stage1_scout/f5m5_DepMap24Q4_TPMLogp1.csv'
    model=BASE/'CRC_P1_MSS_ColdToHot_Spatial_Perturb/data/gate2/DepMap_24Q4_Model.csv'
    register=BASE/'IBD_DryWet_P1_2026/data/ICLAC_v14.xlsx'
    expected={expression:'71794802b750ce77c422dad0720a40af',model:'675210d17675f3517b0ce39a3c274f16'}
    for path,code in expected.items():
        if md5(path)!=code:
            raise RuntimeError('Public DepMap 24Q4 source MD5 mismatch')
    roster=pd.read_csv(model,dtype=str)
    selected=roster[roster.CellLineName.map(normalized).isin({'AGS','MKN45','NCIN87','SNU1','KATOIII'})].copy()
    assert selected.ModelID.is_unique and len(selected)==5
    book=pd.ExcelFile(register)
    blocked={}
    blocked_accessions=set()
    for sheet in book.sheet_names[:2]:
        table=pd.read_excel(book,sheet_name=sheet,header=None,dtype=str)
        rows=table[table.iloc[:,1].str.match(r'^ICLAC-\d+',na=False)]
        for _,line in rows.iterrows():
            cell=str(line.iloc[0])
            for concept in [cell,*re.split(r'[,;()/\n]',cell)]:
                if normalized(concept):
                    blocked[normalized(concept)]=str(line.iloc[1])
            blocked_accessions.update(re.findall(r'CVCL_[A-Z0-9]+',str(line.iloc[4])))
    hard=['SGC7901','BGC823','MGC803','MKN28']  # ICLAC hard exclusions
    if not all(c in blocked for c in hard):
        raise RuntimeError('ICLAC parsing did not find all locked exclusion names')
    selected=selected[~selected.CellLineName.map(normalized).isin(set(hard)|set(blocked))]
    assert len(selected)==5
    with expression.open() as f:
        cols=next(csv.reader(f))
    target={g:next(v for v in cols if v.startswith(g+' (')) for g in CAF}
    expr=pd.read_csv(expression,usecols=[0,*[cols.index(c) for c in target.values()]],index_col=0)
    assert expr.index.is_unique
    rows=[]
    for _,line in selected.sort_values('CellLineName').iterrows():
        alias={normalized(line.CellLineName),normalized(line.StrippedCellLineName)}
        if alias&set(blocked) or set(re.findall(r'CVCL_[A-Z0-9]+',str(line.RRID))) & blocked_accessions:
            raise RuntimeError('C7 candidate matched misidentification register')
        e=expr.loc[line.ModelID]
        assert e.notna().all()
        rows.append({'row_type':'DepMap verified expression','label':line.CellLineName,'DepMap_ModelID':line.ModelID,
           'Cellosaurus_RRID':line.RRID,**{g:e[v] for g,v in target.items()},'expression_unit':'log2(TPM+1)',
           'status':'ICLAC v14 exact-name screen clear; verify stock STR and mycoplasma pre-use',
           'source':RELEASE,'notes':line.OncotreePrimaryDisease})
    assay=[
      ('Producer cells','Human primary gastric fibroblasts × independently sourced authenticated gastric carcinoma stocks',
       'Pilot 3 independent gastric fibroblast donors. Within donor, cross active co-culture vs each monoculture and medium-only control. Keep line identity fixed within experiment.',STIFF),
      ('Producer stiffness','Soft 0.8 kPa and firm 5.0 kPa target Young modulus',
       'Use same gel chemistry, ligand presentation, medium, and geometry. Verify modulus and equilibrated swelling per gel batch. Values are proposed pilot setpoints.',STIFF),
      ('Conditioned medium','24 h collection pilot; receiver medium matched to producer-medium fraction',
       'Run fresh matched-medium, fibroblast-only, epithelial-only and combined medium. Record viable producer counts, medium volume and collection time. Use a fixed matched medium fraction for receiver readouts.',STIFF),
      ('Lymphatic receiver','Primary HDLEC with PROX1 and PDPN identity checks',
       'Use matched receiver conditions across the producer stiffness contrast. In an independent receiver-mechanics arm, benchmark HA gels near 0.032 and 0.890 kPa with the same matrix chemistry.',LEC),
      ('Cord formation','Image baseline and 12 h; primary cord network length per imaging field averaged to culture',
       'Separate 0.5 and 50 ng/mL VEGF-C reference controls. Keep receiver gel stiffness constant for the conditioned-medium comparison. Report branch points, viability, and thickness as secondary readouts.',LEC),
      ('Lymphatic barrier crossing','8 µm insert pilot with HDLEC monolayer and a matched insert without endothelium',
       'Use fluorescence-labeled epithelial cells with manual blinded QC. Count lower-face migrated cells at 24 h. Verify HDLEC confluence, viability, and tracer permeability. The insert measures an in vitro barrier phenotype.',LEC),
      ('Specificity controls','VEGF-C neutralization with matched isotype in pre-specified medium conditions',
       'Match matrix chemistry and density. Assess whether the conditioned-medium response is compatible with the lymphatic marker panel rather than selecting a perturbation by post hoc significance.',LEC),
      ('Experimental unit','Within-donor paired producer comparison, receiver batch recorded',
       'Randomize well positions and balance gel batch, receiver lot, and acquisition time. Aggregate technical wells before inference. Keep independent donor counts separate from image or well counts.',LEC),
    ]
    for label,parameter,note,src in assay:
        rows.append({'row_type':'Future assay pilot proposal','label':label,'parameter':parameter,'notes':note,
                     'status':'UNTESTED_SCENARIO','source':src})
    tsv(RESULTS/'gate5_wetlab_relay_bait.tsv',rows)
    dump(WORK/'gate5_relay_done.json',{'timestamp':utc(),'eligible_lines':len(selected),'design_rows':len(assay),
          'expression_sha256':sha(expression),'models_sha256':sha(model),'register_sha256':sha(register),
          'register_tables_checked':list(book.sheet_names[:2]),'hard_exclusions_verified':len(hard),
          'publisher_MD5_verified':True,'source':RELEASE,'register_source':ICLAC})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('branch',choices=['optical','binomial_design','relay'])
    branch=p.parse_args().branch
    freeze()
    if not (WORK/'gate4_metrics_done.json').exists() or not (RESULTS/'gate4_calculation_and_design_sanity.log').exists():
        raise RuntimeError('Gate 4 metrics and firewall receipt required')
    globals()[branch]()

if __name__=='__main__':
    main()
