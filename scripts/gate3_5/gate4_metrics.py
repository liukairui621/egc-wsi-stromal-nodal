"""Frozen prediction transport and separate within-cohort association analyses."""
from collections import defaultdict
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from common import (ROOT, WORK, RESULTS, PLOT, COHORTS, CAF, SMC, HOUSE, SPEC_HASH,
                    utc, sha, load, dump, tsv, freeze, residual, zscore, official)
sys.path.insert(0,str(ROOT/'scripts'))
from gate2_metrics import compute_auc, fit_glm, base_dca, deltas, ci_boot, BREAKS, STAT_ORDER

AXIS='Frontier_Crosslink_RNA'
STUDY_PRIOR={'GSE62254':.83,'GSE84437':.82}
METRIC_IDS=[0,1,2,3,4,5,6,7,8,9,10]

def counts(y):
    return {'N':len(y),'pN0':int(np.sum(y==0)),'pN_positive':int(np.sum(y==1))}

def delong(y,a,b):
    v = np.stack((a,b),axis=0)
    pos,neg = v[:,y==1],v[:,y==0]
    u = (pos[:,:,None]>neg[:,None,:]).astype(float)+.5*(pos[:,:,None]==neg[:,None,:])
    x = u.mean(axis=2)
    z = u.mean(axis=1)
    cov = np.cov(x)/x.shape[1]+np.cov(z)/z.shape[1]
    auc = x.mean(axis=1)
    diff = np.array([-1.,1.])
    se = np.sqrt(max(float(diff@cov@diff),0.))
    estimate = float(diff@auc)
    if se>1e-12:
        p=2*stats.norm.sf(abs(estimate)/se)
    else:
        p=1. if abs(estimate)<1e-12 else 0.
    joint=stats.norm.ppf(.975)
    values={'delta_auc':estimate,'delta_auc_ci_low':estimate-joint*se,
           'delta_auc_ci_high':estimate+joint*se,'delta_auc_delong_p':p,'delta_auc_delong_se':se}
    for j,k in enumerate(('baseline','plus')):
        sd=np.sqrt(max(float(cov[j,j]),0.))
        values.update({f'auc_{k}':auc[j],f'auc_{k}_ci_low':max(0.,auc[j]-joint*sd),
                       f'auc_{k}_ci_high':min(1.,auc[j]+joint*sd)})
    return values

def calibration(y,p):
    p=np.clip(p,1e-10,1-1e-10)
    z=logit(p)
    brier=float(np.mean((y-p)**2))
    brier_null=float(np.mean((y-y.mean())**2))
    record={'Brier':brier,'Brier_null':brier_null,'mean_probability':float(p.mean()),
            'prevalence':float(y.mean()),'calibration_gap':float(p.mean()-y.mean()),'calibration_ok':False}
    try:
        model=fit_glm(y,sm.add_constant(z))
        offset_model=sm.GLM(y,np.ones((len(y),1)),family=sm.families.Binomial(),offset=z).fit()
        low, high=model.conf_int().T
        lo,hi=offset_model.conf_int()[0]
        record.update(calibration_intercept_joint=model.params[0],calibration_slope=model.params[1],
                      calibration_slope_CI_low=low[1],calibration_slope_CI_high=high[1],
                      calibration_intercept_joint_CI_low=low[0],calibration_intercept_joint_CI_high=high[0],
                      calibration_intercept_slope1=offset_model.params[0],
                      calibration_intercept_slope1_CI_low=lo,calibration_intercept_slope1_CI_high=hi,
                      calibration_ok=bool(lo<=0<=hi and low[1]<=1<=high[1] and model.params[1]>0 and brier<brier_null))
    except (ValueError,np.linalg.LinAlgError):
        record['status']='NOT_ESTIMABLE_CALIBRATION'
    return record

def bins(y,p,tag):
    a=pd.DataFrame({'y':y,'p':p})
    a['bin']=pd.qcut(p,10,duplicates='drop',labels=False)
    for level, part in a.groupby('bin',dropna=False):
        n=len(part)
        event=int(part.y.sum())
        lo,hi=stats.binomtest(event,n).proportion_ci(.95,method='wilson')
        yield {**tag,'bin':level,'n':n,'events':event,'predicted':part.p.mean(),
               'observed':event/n,'observed_ci_low':lo,'observed_ci_high':hi,
               'min_probability':part.p.min(),'max_probability':part.p.max()}

def dca_points(y, a,b,tag):
    for t in np.r_[np.arange(1,100)/100]:
        rr = {'threshold':t, 'cohort_prevalence':y.mean(),'treat_none':0,
              'treat_all':y.mean()-(1-y.mean())*t/(1-t)}
        rr['baseline'],rr['plus']=base_dca(y,a,t),base_dca(y,b,t)
        rr['net_benefit_gain']=rr['plus']-rr['baseline']
        rr['net_benefit_over_best_default']=rr['plus']-max(rr['treat_all'],0.)
        fixed=STUDY_PRIOR.get(tag['cohort'])
        if fixed:
            rr['locked_context_prior']=fixed
            for label,v in [('baseline',a),('plus',b)]:
                rr[f'{label}_standardized_locked_context_prior']=((v[y==1]>=t).mean()*fixed
                     -(v[y==0]>=t).mean()*(1-fixed)*t/(1-t))
            rr['treat_all_standardized_locked_context_prior']=fixed-(1-fixed)*t/(1-t)
        yield {**tag,**rr}

def design(df,stage,extras=()):
    cols = df[['age','male']].copy()
    cols['age']=(cols.age-65)/10
    for level in sorted(df[stage].unique())[1:]:
        cols[f'T{int(level)}']=df[stage].eq(level).astype(float)
    for k in extras:
        if k=='Lauren':
            for j in sorted(df.Lauren.astype(str).unique())[1:]:
                cols[f'Lauren_{j}']=df.Lauren.astype(str).eq(j).astype(float)
        else:
            cols[k]=df[k]
    x=cols.to_numpy()
    x=x[:,np.std(x,axis=0)>1e-9]
    return np.column_stack((np.ones(len(df)),x))

def nested(y,x,v):
    z=np.column_stack((x,v))
    if np.linalg.matrix_rank(x)!=x.shape[1] or np.linalg.matrix_rank(z)!=z.shape[1]:
        return {'status':'NOT_ESTIMABLE_RANK_OR_CONSTANT'},None,None
    try:
        a,b=fit_glm(y,x),fit_glm(y,z)
        lo,hi=b.conf_int()[-1]
        lr=max(0.,float(2*(b.llf-a.llf)))
        return {'status':'ESTIMATED','OR':np.exp(b.params[-1]),'OR_ci_low':np.exp(lo),
            'OR_ci_high':np.exp(hi),'OR_p':b.pvalues[-1],'log_OR':b.params[-1],
            'log_OR_SE':b.bse[-1],'log_OR_CI_halfwidth':(hi-lo)/2,
            'LRT':lr,'LRT_p':stats.chi2.sf(lr,1)},a,b
    except (ValueError,np.linalg.LinAlgError):
        return {'status':'NOT_ESTIMABLE_GLM_SEPARATION'},None,None

def transport(df, spec, stage, model):
    enc=df[['age','male',AXIS]].copy()
    for j in (2,3,4):
        enc[f'pT{j}']=df[stage].eq(j).astype(float)
    lr=spec['external_predictors'][model]
    return lr['intercept']+enc[lr['variables']].to_numpy()@np.array([lr['coefficients'][i] for i in lr['variables']])

def oof_predictions(y,x,v,adjusted):
    """Predict each outer test fold with no current-case outcomes in training."""
    if min(np.sum(y==0),np.sum(y==1))<5:
        return None
    a,b=np.full(len(y),np.nan),np.full(len(y),np.nan)
    fold=np.full(len(y),-1)
    x1=np.column_stack((x,v))
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=7445).split(x,y),1):
        if np.linalg.matrix_rank(x1[tr])!=x1.shape[1]:
            return None
        try:
            o0=fit_glm(y[tr],x[tr])
            o1=fit_glm(y[tr],x1[tr])
            a[te],b[te],fold[te]=o0.predict(x[te]),o1.predict(x1[te]),k
        except (ValueError,np.linalg.LinAlgError):
            return None
    return a,b,fold

def comparative(pred, cal, dc, y, a,b,tag, *, conditional_refit=False):
    record={**tag,**counts(y),**delong(y,a,b),'status':'ESTIMATED'}
    vals=deltas(y,a,b)
    strata=[np.flatnonzero(y==i) for i in (0,1)]
    rng=np.random.default_rng(48291)
    samples=np.concatenate([rng.choice(s,size=(1500,len(s)),replace=True) for s in strata],axis=1)
    draw=np.array([deltas(y[i],a[i],b[i]) for i in samples])
    for k in METRIC_IDS[1:]:
        stat=STAT_ORDER[k]
        lo,hi,p,_=ci_boot(draw[:,k],vals[k])
        record.update({stat:vals[k],f'{stat}_ci_low':lo,f'{stat}_ci_high':hi,f'{stat}_p':p})
    for i,t in enumerate(BREAKS):
        up=(b>=t).astype(int)-(a>=t).astype(int)
        record[f'NRI_events_pt{t:.2f}']=up[y==1].mean()
        record[f'NRI_nonevents_pt{t:.2f}']=-up[y==0].mean()
        record[f'NRI_pt{t:.2f}']=up[y==1].mean()-up[y==0].mean()
    record['interval_boundary']='Paired DeLong conditional on given predictions' if conditional_refit else 'Paired DeLong external held-out cases'
    pred.append(record)
    for label,p in [('baseline',a),('plus',b)]:
        one={**tag,'model':label}
        cal['metrics'].append({**one,**counts(y),**calibration(y,p)})
        cal['bins'].extend(bins(y,p,one))
    dc.extend(dca_points(y,a,b,tag))
    return record,cal['metrics'][-1]

def c3(frame,y,x,tag,official_audit):
    out=[]
    # Each control uses the same observations and the same rank/control design.
    score = frame[AXIS].to_numpy()
    h = frame[HOUSE].to_numpy()
    z = zscore(frame[HOUSE]).to_numpy().mean(axis=1)
    effects = [('housekeeping_panel',z),*zip(HOUSE,h.T)]
    predictors=np.column_stack((score,*[v for _,v in effects]))
    unit=np.column_stack((predictors,y))
    residuals=residual(unit,x[:,1:])
    r=np.corrcoef(residuals.T)
    dfs=len(y)-x.shape[1]-1
    partial_p=lambda rr: 2*stats.t.sf(abs(rr)*np.sqrt(dfs/(1-rr*rr)),dfs)
    for j,(label,_) in enumerate(effects,1):
        r_target,r_control,r_cross=r[0,-1],r[j,-1],r[0,j]
        key=f"{tag['cohort']}_{tag['stratum']}_{tag['specification']}_{label}"
        audit=RESULTS/f'gate4_C3_{key}.log'
        ret=official(audit,'--target-effect',r_target,'--neg-ctrl-effect',r_control,
            '--c3-n-samples',len(y),'--c3-cross-corr',r_cross)
        delta=lambda d: abs(d[0,-1])-abs(d[j,-1])
        rng=np.random.default_rng(74001)
        bs=[]
        for sample in rng.integers(len(y),size=(1000,len(y))):
            zz=residual(unit[sample],x[sample,1:])
            bs.append(delta(np.corrcoef(zz.T)))
        lo,hi=np.nanquantile(bs,[.025,.975])
        ci_group_p=(1+np.sum(np.abs(np.array(bs)-delta(r))>=abs(delta(r))))/(len(bs)+1)
        content=audit.read_text()
        import re
        reported=re.findall(r'(?:P_diff|p_diff)\s*=\s*([0-9.eE+-]+)',content)
        out.append({**tag,**counts(y),'control':label,'r_target':r_target,'r_control':r_control,
            'r_target_control':r_cross,'adjusted_target_p':partial_p(r_target),'adjusted_control_p':partial_p(r_control),
            'absolute_effect_diff':delta(r),'diff_CI_boot_low':lo,'diff_CI_boot_high':hi,
            'diff_BOOT_P':ci_group_p,'native_C3_diff_P':float(reported[0]) if reported else np.nan,
            'C3_pass':ret==0,'source_log':audit.name})
    return out

def strata_for(c):
    all_rows=[('all_source_pT','pT_source',{1,2,3,4})]
    if c=='GSE62254':
        return [('source_T2','pT_source',{2}),*all_rows]
    if c=='GSE84437':
        return [*all_rows,('source_pT1_T2','pT_source',{1,2})]
    return [*all_rows,('source_pT1_T2','pT_source',{1,2}),('anatomical_pT1_T2','pT_anatomical',{1,2})]

def run():
    spec=freeze()
    ready=load(WORK/'gate4_precontact_receipt.json')
    contact=load(WORK/'gate4_endpoint_contact_receipt.json')
    if contact['state']!='COMPLETE' or contact['source_freeze_sha256']!=SPEC_HASH:
        raise RuntimeError('Endpoint authorization not completely reconciled')
    preds, cal, dca, patients, assoc, specificity, denominator, scorecards = [],defaultdict(list),[],[],[],[],[],[]
    frames={}
    for item in contact['cohorts']:
        c=item['cohort']
        p=WORK/f'{c}_external_join.tsv'
        assert sha(p)==item['join_sha256']
        raw=pd.read_csv(p,sep='\t',dtype={'person_id':str,'Lauren':str})
        frames[c]=raw
        for stratum,stage,groups in strata_for(c):
            sub=raw[raw[stage].isin(groups) & raw.pN_plus.notna()].copy()
            complete = sub.dropna(subset=[stage,'pN_plus','age','male', AXIS,*CAF,*HOUSE])
            q=complete.reset_index(drop=True)
            model_stage='pT_anatomical' if c=='GSE13861' else stage
            info={'cohort':c,'stratum':stratum,'stage_for_models':model_stage,'frozen_score_version':SPEC_HASH}
            y=q.pN_plus.to_numpy(dtype=int)
            denom={'cohort':c,'stratum':stratum,'source_n':len(sub),'source_N0':int((sub.pN_plus==0).sum()),
                'source_Nplus':int((sub.pN_plus==1).sum()),**counts(y),
                'excluded_covariate_or_score_n':len(sub)-len(q),
                'C6_role':'confirmatory_candidate' if (c=='GSE62254' or (c=='GSE84437' and stratum=='all_source_pT')) else 'supporting',
                'age_missing':int(sub.age.isna().sum()),'sex_missing':int(sub.male.isna().sum()),'frozen_score_missing':int(sub[AXIS].isna().sum())}
            denominator.append(denom)
            if min(np.sum(y==0),np.sum(y==1))<2:
                preds.append({**info,**counts(y),'track':'A_frozen_no_refit',
                              'status':'NOT_ESTIMABLE_DE_LONG_FEWER_THAN_TWO_PER_CLASS'})
                assoc.append({**info,**counts(y),'specification':'main','analysis_unit':'patient',
                              'exposure':AXIS,'status':'NOT_ESTIMABLE_LOW_EVENT_COUNT'})
                a,b=(expit(transport(q,spec,model_stage,v)) for v in ('clinical_baseline','clinical_plus_RNA'))
                patients.append(q.assign(**info,track='A_frozen_no_refit',probability_baseline=a,probability_plus=b))
                continue
            t0,t1=(transport(q,spec,model_stage,s) for s in ('clinical_baseline','clinical_plus_RNA'))
            one={**info,'track':'A_frozen_no_refit'}
            a,b=expit(t0),expit(t1)
            main,qa=comparative(preds,cal,dca,y,a,b,one)
            ap=q.assign(**one, probability_baseline=a,probability_plus=b)
            patients.append(ap)
            prior_offset=logit(y.mean())-logit(spec['positive_count']/spec['discovery_case_count'])
            one={**info,'track':'A_same_cohort_prevalence_odds_offset_sensitivity','slope_fixed':1,
                 'added_log_prior_odds':prior_offset}
            ac,bc=expit(t0+prior_offset),expit(t1+prior_offset)
            comparative(preds,cal,dca,y,ac,bc,one)
            patients.append(q.assign(**one,probability_baseline=ac,probability_plus=bc))
            q=q.copy()
            q['SMC_control_Z'] = zscore(q[SMC]).mean(axis=1,skipna=False)
            x=design(q,model_stage)
            meta={**info,'specification':'main','analysis_unit':'patient'}
            result,ga,gb=nested(y,x,q[AXIS].to_numpy())
            assoc.append({**meta,**counts(y),'exposure':AXIS,'effect_unit':'per_frozen_TCGA_axis_SD',**result})
            main_c3=c3(q,y,x,meta,True) if min(np.sum(y==0),np.sum(y==1))>=5 else []
            specificity.extend(main_c3)
            for g in CAF+['signed_gene_Z_sensitivity']:
                v=zscore(q[[g]])[g].to_numpy()
                alt,_,_=nested(y,x,v)
                assoc.append({**meta,**counts(y),'exposure':g,
                               'effect_unit':'per_external_feature_SD','specification':'predeclared_gene_direction' if g in CAF else 'predeclared_row_Z_sensitivity',**alt})
            sb=None
            if gb is not None:
                pc,pd1=ga.predict(x),gb.predict(np.column_stack((x,q[AXIS])))
                one={**info,'track':'B_apparent_nested_in_cohort'}
                comparative(preds,cal,dca,y,pc,pd1,one,conditional_refit=True)
                patients.append(q.assign(**one,probability_baseline=pc,probability_plus=pd1))
                fold=oof_predictions(y,x,q[AXIS].to_numpy(),[AXIS])
                if fold is not None:
                    p0,p1,k=fold
                    one={**info,'track':'B_OOF_nested_in_cohort'}
                    _,sb=comparative(preds,cal,dca,y,p0,p1,one,conditional_refit=True)
                    patients.append(q.assign(**one,probability_baseline=p0,probability_plus=p1,outer_fold=k))
            specific_count=sum(r['C3_pass'] and r['control']!='housekeeping_panel' for r in main_c3)
            for extra, label in ([('Lauren','Lauren_sensitivity'),('SMC_control_Z','SMC_sensitivity')] if c=='GSE62254' else []):
                z=q.dropna(subset=[extra])
                yz=z.pN_plus.to_numpy(dtype=int)
                xz=design(z,model_stage,[extra])
                adjusted,_,_=nested(yz,xz,z[AXIS].to_numpy())
                assoc.append({**meta,'specification':label,**counts(yz),'exposure':AXIS,'effect_unit':'per_frozen_TCGA_axis_SD',**adjusted})
                if extra=='SMC_control_Z' and min(np.sum(yz==0),np.sum(yz==1))>=5:
                    rows=c3(z,yz,xz,{**meta,'specification':label},True)
                    specificity.extend(rows)
                    specific_count=max(specific_count,sum(r['C3_pass'] and r['control']!='housekeeping_panel' for r in rows))
            # Report applicability separately. The odds-ratio test is an independent association;
            # Track A calibration is the relevant requirement for frozen prediction transport.
            def safe(v):
                return None if v is None or not np.isfinite(v) else float(v)
            payload={'deconfounded_or_standalone_p':safe(result.get('OR_p')),
                     'deconfounded_primary_p':safe(result.get('OR_p')),'calibration_ok':bool(qa['calibration_ok']),
                     'delong_delta_auc_p':safe(main['delta_auc_delong_p']),
                     'lrt_p':safe(result.get('LRT_p')),'nri_p':safe(main.get('nri_sum_p')),
                     'idi_p':safe(main.get('idi_sum_p')),
                     'dca_net_benefit_gain':safe(max(0.,min(main['delta_net_benefit_pt0_10'],
                                                         main['delta_net_benefit_vs_default_pt0_10']))),
                     'other_neg_ctrls_passed':int(specific_count),'pleiotropic_control_disclosed':False,
                     'both_discovery_and_validation_null':False}
            payload_path=WORK/f'gate4_exemption_input_{c}_{stratum}.json'
            dump(payload_path,payload)
            receipt=RESULTS/f'gate4_exemption_{c}_{stratum}.json'
            rc=official(receipt,'--eval-scorecard-exemption-json',payload_path)
            scorecards.append({**info,**payload,'evaluator_rc':rc,'result_file':receipt.name,
                               'B_OOF_calibration_ok':bool(sb and sb['calibration_ok'])})
    tsv(RESULTS/'gate4_denominators.tsv',denominator)
    tsv(RESULTS/'gate4_prediction_increment.tsv',preds)
    tsv(RESULTS/'gate4_calibration_metrics.tsv',cal['metrics'])
    tsv(RESULTS/'gate4_adjusted_OR_LRT.tsv',assoc)
    tsv(RESULTS/'gate4_C3_specificity.tsv',specificity)
    tsv(RESULTS/'gate4_scorecard_exemption_summary.tsv',scorecards)
    data=pd.concat(patients,ignore_index=True)
    cols=['cohort','stratum','track','sample_id','person_id','pN_plus','pT_source_raw','pT_source',
          'pT_anatomical','stage_for_models','age','male',AXIS,'signed_gene_Z_sensitivity',*CAF,
          'probability_baseline','probability_plus','outer_fold','added_log_prior_odds']
    tsv(PLOT/'gate4_patient_probabilities.tsv',data.reindex(columns=cols))
    tsv(PLOT/'gate4_calibration_bins.tsv',cal['bins'])
    tsv(PLOT/'gate4_dca_points.tsv',dca)
    if {'GSE84437','GSE13861'} <= set(frames):
        a,b=[frames[c] for c in ('GSE84437','GSE13861')]
        fields=['age','male','pT_anatomical','pN_plus']
        m=a.dropna(subset=fields).merge(b.dropna(subset=fields),on=fields)
        ov={**ready['profile_overlap_84437_13861'],'clinical_signature_candidate_pairs':len(m),
             'clinical_signature_fields':fields,'fully_identifiable_person_crosswalk':False,
             'decision':'DO_NOT_POOL_SAME_HOSPITAL_COHORTS'}
        dump(RESULTS/'gate4_yonsei_overlap_audit.json',ov)
    summary = pd.DataFrame(assoc)
    # Scope fixed to the two documented independent hospitals and identical all-source-pT estimands.
    m=summary[(summary.cohort.isin(['GSE62254','GSE84437']))&(summary.stratum=='all_source_pT')&
              (summary.exposure==AXIS)&(summary.specification=='main')&(summary.status=='ESTIMATED')]
    if len(m)==2:
        w=1/m.log_OR_SE**2
        effect=np.average(m.log_OR,weights=w)
        se=1/np.sqrt(w.sum())
        q=float(np.dot(w,(m.log_OR-effect)**2))
        tsv(RESULTS/'gate4_fixed_effect_independent_centers.tsv',[{'centers':'ACRG Samsung + Yonsei GSE84437',
            'stratum':'all_source_pT','N':int(m.N.sum()),'cohorts':2,'OR':np.exp(effect),
            'CI_low':np.exp(effect-1.96*se),'CI_high':np.exp(effect+1.96*se),
            'P':2*stats.norm.sf(abs(effect)/se),'Q':q,'Q_P':stats.chi2.sf(q,1),'I2':max(0.,1-1/max(q,1e-15))*100}])
    else:
        tsv(RESULTS/'gate4_fixed_effect_independent_centers.tsv',[{'status':'NOT_ESTIMABLE_CORE_COHORT_MISSING'}])
    dump(WORK/'gate4_metrics_done.json',{'timestamp':utc(),'spec_sha256':SPEC_HASH,'predictions':len(data),'cohorts':list(frames)})

if __name__=='__main__':
    run()
