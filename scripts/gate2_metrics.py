from __future__ import annotations

import hashlib, json, math, warnings
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from scipy.stats import chi2, norm, rankdata, spearmanr, t as tdist
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from gate2_prepare import ROOT, RT, RES, SMC, NEG, PLEIO, utc, file_sha, save_json

PLOT=ROOT/"plot_data"
MODELS=("clinical","clinical_RNA","clinical_StRoMA","clinical_FRMIL")
BREAKS=(0.05,0.10,0.15)
EPS=1e-8
CASES=("anatomy_pT1_T2","source_pT1_T2","all_pT1_T4")
CONFOUNDER_NAMES=("SMC","ABSOLUTE","RNA_log_depth","UNI2_h_norm")
STAT_ORDER=("delta_auc","delta_log_loss","delta_brier","nri_event","nri_nonevent",
            "nri_sum","idi_event","idi_nonevent","idi_sum",
            "delta_net_benefit_pt0_10","delta_net_benefit_vs_default_pt0_10")

def compute_auc(y,p):
    n1=int(y.sum());n0=len(y)-n1
    if not n1 or not n0: return np.nan
    return float((rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0))

def ll(y,p):
    return -(y*np.log(p)+(1-y)*np.log1p(-p))
def as_k(x):
    return float(x) if np.isfinite(x) else None
def rc(x,y):
    if len(x)<3 or np.ptp(x)<EPS or np.ptp(y)<EPS: return np.nan
    return float(np.corrcoef(x,y)[0,1])
def base_dca(y,p,t):
    at=p>=t
    return float(np.mean(at*y)-np.mean(at*(1-y))*t/(1-t))
def thresh_stats(y,p,t):
    high=p>=t; low=~high
    tp=int((high&(y==1)).sum()); fp=int((high&(y==0)).sum())
    tn=int((low&(y==0)).sum()); fn=int((low&(y==1)).sum())
    def proportion(x,n):
        if not n: return (np.nan,np.nan,np.nan)
        lo,hi=proportion_confint(x,n,alpha=.05,method="wilson")
        return x/n,lo,hi
    s=proportion(tp,tp+fn); p0=proportion(tn,tn+fn); sp=proportion(tn,tn+fp)
    return {"threshold":t,"high_risk_n":int(high.sum()),"low_risk_n":int(low.sum()),"n_TP":tp,"n_FP":fp,"n_TN":tn,"n_FN":fn,
            "sensitivity":s[0],"sensitivity_ci_low":s[1],"sensitivity_ci_high":s[2],
            "NPV":p0[0],"NPV_ci_low":p0[1],"NPV_ci_high":p0[2],
            "specificity":sp[0],"specificity_ci_low":sp[1],"specificity_ci_high":sp[2]}

def deltas(y,a,b,thresholds=BREAKS):
    pos=y==1;neg=~pos
    if min(pos.sum(),neg.sum())==0: return np.full(len(STAT_ORDER),np.nan)
    delta_cat=np.searchsorted(thresholds,b,side="right")-np.searchsorted(thresholds,a,side="right")
    nri1=np.sign(delta_cat[pos]).mean()
    nri0=-np.sign(delta_cat[neg]).mean()
    idi1=(b[pos]-a[pos]).mean()
    idi0=(a[neg]-b[neg]).mean()
    nb_a=base_dca(y,a,.10);nb_b=base_dca(y,b,.10)
    nb_default=max(0.,y.mean()-(1-y.mean())*.10/.90)
    return np.array([compute_auc(y,b)-compute_auc(y,a),float(np.mean(ll(y,a)-ll(y,b))),
                     float(np.mean((y-a)**2-(y-b)**2)),nri1,nri0,nri1+nri0,
                     idi1,idi0,idi1+idi0,nb_b-nb_a,nb_b-nb_default])
def high_boot_groups(sites,rng,n=800):
    ids=[np.flatnonzero(sites==label) for label in sorted(set(sites))]
    if len(ids)<4: return []
    return [np.concatenate([ids[j] for j in rng.integers(len(ids),size=len(ids))]) for _ in range(n)]
def ci_boot(raw,point):
    x=np.asarray(raw)
    if len(x)==0: return (np.nan,np.nan,np.nan,0)
    a=x[np.isfinite(x)]
    if len(a)<100: return (np.nan,np.nan,np.nan,len(a))
    lo,hi=np.quantile(a,[.025,.975])
    centered=a-point
    p=(1+np.count_nonzero(np.abs(centered)>=abs(point)))/(len(centered)+1)
    return float(lo),float(hi),float(p),len(a)

def corrected_cv(y,a,b,folds,parent_fold_sizes):
    values=[]
    ratios=[]
    for site in sorted(set(folds)):
        k=folds==site
        delta=compute_auc(y[k],b[k])-compute_auc(y[k],a[k])
        if np.isfinite(delta):
            n_test,n_train=parent_fold_sizes[site]
            values.append(delta);ratios.append(n_test/n_train)
    n=len(values)
    if n<3: return {"folds":n,"delta_auc_fold_mean":np.nan,"train_overlap_ci_low":np.nan,
                    "train_overlap_ci_high":np.nan,"train_overlap_p":np.nan}
    mu=float(np.mean(values))
    se=float(np.sqrt((1/n+np.mean(ratios))*np.var(values,ddof=1)))
    crit=tdist.ppf(.975,n-1)
    return {"folds":n,"delta_auc_fold_mean":mu,"train_overlap_ci_low":mu-crit*se,
            "train_overlap_ci_high":mu+crit*se,"train_overlap_p":2*tdist.sf(abs(mu)/se,n-1) if se>EPS else np.nan}
def group_mask(p,stratum):
    if stratum==CASES[0]: return p.pT_anatomic.isin([1,2])
    if stratum==CASES[1]: return p.pT_source.isin([1,2])
    return p.pT_source.isin([1,2,3,4])

def fit_glm(y,x,groups=None):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        kw={"cov_type":"cluster","cov_kwds":{"groups":groups}} if groups is not None else {}
        res=sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=120,**kw)
    msg=[str(w.message) for w in captured]
    if not res.converged or not np.isfinite(res.params).all() or np.max(np.abs(res.params))>50 or any("separation" in a.lower() for a in msg):
        raise ValueError("Nonconvergence or separation")
    return res

def calibrate(y,p,groups):
    z=logit(p)
    if np.ptp(z)<EPS: return [np.nan]*6
    try:
        m=fit_glm(y,sm.add_constant(z),groups if len(set(groups))>=8 else None)
        lim=m.conf_int()
        return [float(m.params[0]),float(m.params[1]),float(lim[0,0]),float(lim[0,1]),
                float(lim[1,0]),float(lim[1,1])]
    except (ValueError,np.linalg.LinAlgError): return [np.nan]*6

def in_sample_nested(q,d,y,score_name,baseline,groups):
    sample=d.loc[q["case_id"]]
    cols=["age","male","grade"]
    X0=sample[cols].to_numpy()
    if baseline!="biopsy_proxy":
        levels=q["pT_source"] if baseline=="specimen_source" else q["pT_anatomic"]
        X0=np.column_stack([X0,*[levels.eq(k) for k in (2,3,4)]])
    X0=X0[:,np.std(X0,axis=0)>EPS]
    sd=X0.std(0)
    X0=sm.add_constant((X0-X0.mean(0))/sd)
    z=np.asarray(q[score_name],dtype=float)
    info={"estimand":"Discovery second-stage in-sample GLM on cross-fitted score inputs; conditional on score generation",
          "exposure":score_name,"effect_unit":"per 1 SD of evaluated score","df_change":1}
    if np.ptp(z)<EPS: return {**info,"fit_status":"NOT_ESTIMABLE_ZERO_VARIANCE"}
    z=(z-z.mean())/z.std()
    X1=np.column_stack((X0,z))
    if np.linalg.matrix_rank(X1)!=X1.shape[1]:
        return {**info,"fit_status":"NOT_ESTIMABLE_RANK_DEFICIENT"}
    try:
        a=fit_glm(y,X0)
        b=fit_glm(y,X1,groups if len(set(groups))>=8 else None)
        lrt=max(2*(b.llf-a.llf),0.)
        ci=b.conf_int()[-1,:]
        return {**info,"fit_status":"ESTIMATED","adjusted_OR":float(np.exp(b.params[-1])),"OR_ci_low":float(np.exp(ci[0])),
                "OR_ci_high":float(np.exp(ci[1])),"OR_p":float(b.pvalues[-1]),"nested_LRT":float(lrt),
                "LRT_p":float(chi2.sf(lrt,1)),"covariance":"TSS cluster sandwich" if len(set(groups))>=8 else "model based"}
    except (ValueError,np.linalg.LinAlgError) as e:
        return {**info,"fit_status":"NOT_ESTIMABLE_GLM","failure":str(e)}

def evaluate(p,d):
    scored=[];reclass=[];cal_table=[];dca=[];risks=[];fits=[];long=[];dec=[];translation=[]
    for g in ("patient","TSS"):
        members=p.loc[(p["grouping"]==g)&(p["baseline"]=="biopsy_proxy")]
        fold_sizes={k:(len(x),len(members)-len(x)) for k,x in members.groupby("outer_fold")}
        for base in ("biopsy_proxy","specimen_ajcc8","specimen_source"):
            for st in CASES:
                if st==CASES[0] and base=="specimen_source": continue
                if st==CASES[1] and base=="specimen_ajcc8": continue
                subset=p[(p["baseline"]==base)&(p["grouping"]==g)&group_mask(p,st)].sort_values("case_id").reset_index(drop=True)
                y=subset["pN_plus"].to_numpy(dtype=int)
                pmat=np.clip(subset[list(MODELS)].to_numpy(),EPS,1-EPS)
                groups=subset["TSS"].to_numpy()
                fl=subset["outer_fold"].to_numpy()
                info={"grouping":g,"baseline":base,"stratum":st,"N":len(y),"pN0":int((y==0).sum()),
                      "pN_positive":int(y.sum()),"TSS_n":len(set(groups))}
                boot=high_boot_groups(groups,np.random.default_rng(20261128),800)
                for i,name in enumerate(MODELS):
                    prob=pmat[:,i]
                    m=calibrate(y,prob,groups)
                    values={"AUC":compute_auc(y,prob),"log_loss":ll(y,prob).mean(),
                            "Brier":np.mean((y-prob)**2),"calibration_intercept":m[0],"calibration_slope":m[1],
                            "cal_intercept_ci_low":m[2],"cal_intercept_ci_high":m[3],"cal_slope_ci_low":m[4],"cal_slope_ci_high":m[5]}
                    scored.append({**info,"model":name,**values})
                    for cut in BREAKS:
                        risks.append({**info,"model":name,**thresh_stats(y,prob,cut)})
                    for j in range(10):
                        take=(prob>=j/10)&((prob<(j+1)/10) if j<9 else (prob<=1))
                        n=int(take.sum());ev=int(y[take].sum())
                        ci=proportion_confint(ev,n,method="wilson") if n else (np.nan,np.nan)
                        cal_table.append({**info,"model":name,"bin_low":j/10,"bin_high":(j+1)/10,
                                  "bin_n":n,"bin_events":ev,"avg_predicted":float(prob[take].mean()) if n else np.nan,
                                  "avg_observed":ev/n if n else np.nan,"obs_ci_low":ci[0],"obs_ci_high":ci[1]})
                    for j in range(1,51):
                        t=j/100
                        dca.append({**info,"model":name,"threshold":t,"model_net_benefit":base_dca(y,prob,t),
                                    "treat_all_net_benefit":y.mean()-(1-y.mean())*t/(1-t),"treat_none_net_benefit":0.})
                    every=subset[["case_id","TSS","pN_plus","pT_anatomic","pT_source","outer_fold","mol_score","stroma_score",
                                  "frmil_logit_raw","frmil_temperature","frmil_standalone_probability_calibrated"]].copy()
                    every=every.assign(grouping=g,baseline=base,stratum=st,model=name,pred_probability=prob)
                    long.append(every)
                    if i==0: continue
                    rd=deltas(y,pmat[:,0],prob)
                    vals=[deltas(y[k],pmat[k,0],prob[k]) for k in boot]
                    vboot=np.vstack(vals) if vals else np.empty((0,len(STAT_ORDER)))
                    for j,which in enumerate(STAT_ORDER):
                        lo,hi,pp,nboot=ci_boot(vboot[:,j],rd[j])
                        rec={**info,"model":name,"contrast":name+"-clinical","stat":which,"estimate":rd[j],"cluster_CI_low":lo,
                             "cluster_CI_high":hi,"cluster_p":pp,"bootstrap_n":nboot,
                             "conditional_on_fitted_oof_models":True}
                        if which=="delta_auc": rec.update(corrected_cv(y,pmat[:,0],prob,fl,fold_sizes))
                        dec.append(rec)
                    for cut in BREAKS:
                        single=deltas(y,pmat[:,0],prob,np.asarray([cut]))
                        reclass.append({**info,"model":name,"threshold":cut,"NRI_event":single[3],"NRI_nonevent":single[4],
                                        "NRI_total":single[5],"IDI_event":single[6],"IDI_nonevent":single[7],"IDI_total":single[8]})
                    fits.append({**info,"model":name,**in_sample_nested(subset,d,y,("mol_score","stroma_score","frmil_logit_raw")[i-1],base,groups)})
                if base in ("specimen_ajcc8","specimen_source"):
                    s=subset["stroma_score"].to_numpy();m=subset["mol_score"].to_numpy()
                    t_idx=[z for z in dec if z["grouping"]==g and z["baseline"]==base and z["stratum"]==st and z["stat"]=="delta_auc"]
                    rr={z["model"]:z for z in t_idx}
                    den=rr["clinical_RNA"]["estimate"];num=rr["clinical_StRoMA"]["estimate"]
                    allow_retention=den>0 and rr["clinical_RNA"]["cluster_CI_low"]>0 and rr["clinical_RNA"]["train_overlap_ci_low"]>0
                    observed_rank=float(spearmanr(m,s).statistic)
                    bt_rank=[spearmanr(m[k],s[k]).statistic for k in boot]
                    rrlo,rrhi,rrp,k=ci_boot(bt_rank,observed_rank)
                    retention=[]
                    if allow_retention:
                        for k in boot:
                            z=compute_auc(y[k],pmat[k,1])-compute_auc(y[k],pmat[k,0])
                            if np.isfinite(z) and z>EPS:
                                retention.append((compute_auc(y[k],pmat[k,2])-compute_auc(y[k],pmat[k,0]))/z)
                    retlo,rethi,_,nb=ci_boot(retention,num/den if allow_retention else np.nan)
                    translation.append({**info,"RNA_StRoMA_spearman_rho":observed_rank,"rho_ci_low":rrlo,"rho_ci_high":rrhi,"rho_cluster_p":rrp,
                                        "absolute_error_teacher_Z_scale":float(np.mean(np.abs(m-s))),"RNA_delta_auc":den,
                                        "StRoMA_delta_auc":num,"retention_ratio":num/den if allow_retention else np.nan,
                                        "retention_ci_low":retlo,"retention_ci_high":rethi,
                                        "retention_status":"ESTIMATED" if allow_retention else "NOT_ESTIMABLE_NONPOSITIVE_OR_UNCERTAIN_RNA_INCREMENT"})
    frame=pd.DataFrame(dec)
    primary=frame["grouping"].eq("patient")&frame["baseline"].eq("specimen_ajcc8")&frame["stratum"].eq(CASES[0])&frame["stat"].eq("delta_auc")&frame["model"].isin(MODELS[1:3])
    frame["primary_holm_adjusted_overlap_p"]=np.nan
    pr=frame.loc[primary,"train_overlap_p"]
    if pr.notna().all() and len(pr)==2:
        frame.loc[primary,"primary_holm_adjusted_overlap_p"]=multipletests(pr,method="holm")[1]
    counts={"prediction_rows":int(sum(len(l) for l in long)),"calibration_bin_rows":len(cal_table),"dca_rows":len(dca)}
    for name,items in [
        ("gate2_oof_probabilities.tsv",pd.concat(long,ignore_index=True)),
        ("gate2_calibration_bins.tsv",pd.DataFrame(cal_table)),
        ("gate2_dca_points.tsv",pd.DataFrame(dca)),
        ("gate2_fold_scores.tsv",p[["case_id","TSS","grouping","outer_fold","pN_plus","pT_anatomic","pT_source",
                                   "mol_score","stroma_score","frmil_logit_raw","frmil_temperature"]].drop_duplicates()),
    ]: items.to_csv(PLOT/name,sep="\t",index=False,na_rep="NA")
    for name,tab in [
        ("gate2_single_model_metrics.tsv",pd.DataFrame(scored)),("gate2_paired_metrics.tsv",frame),
        ("gate2_model_based_OR_LRT.tsv",pd.DataFrame(fits)),("gate2_threshold_NPV_sensitivity.tsv",pd.DataFrame(risks)),
        ("gate2_threshold_reclassification.tsv",pd.DataFrame(reclass)),("gate2_optical_fidelity.tsv",pd.DataFrame(translation)),
    ]: tab.to_csv(RES/name,sep="\t",index=False,na_rep="NA")
    return counts

def residual(X,z):
    return z-X@np.linalg.lstsq(X,z,rcond=None)[0]

def c3_diff(x,y,t,c,W):
    # Covariate adjustment is re-fit within each resampled evaluation support.
    k=np.column_stack((y,t,c))
    r=residual(W,k)
    rr=rc(r[:,0],r[:,1]);rn=rc(r[:,0],r[:,2])
    return [rr,rn,abs(rr)-abs(rn),rc(r[:,1],r[:,2])]

def conf_vector(d):
    xx=d[SMC].to_numpy()
    smc=((xx-xx.mean(0))/xx.std(0)).mean(1)
    return np.column_stack([smc,d.purity.to_numpy(),np.log1p(d.RNA_library_depth.to_numpy()),
                            d.UNI2h_feature_norm_mean.to_numpy()])

def c3_and_proxy(p,d):
    results=[];proxy=[]
    for grouping in ("patient","TSS"):
        for st in CASES:
            common=p.loc[(p["grouping"]==grouping)&(p["baseline"]=="biopsy_proxy")&group_mask(p,st)].sort_values("case_id")
            dsub=d.loc[common.case_id]
            y=dsub["pN_plus"].to_numpy(dtype=int)
            groups=common["TSS"].to_numpy()
            x=conf_vector(dsub)
            ptcol=common["pT_source"].to_numpy() if st==CASES[1] else common["pT_anatomic"].to_numpy()
            T=np.column_stack((np.ones(len(y)),*[ptcol==k for k in (2,3,4)]))
            A=np.column_stack((T,dsub["age"].to_numpy(),dsub["male"].to_numpy(),x))
            C=np.column_stack((T,x[:,:2]))
            boot=high_boot_groups(groups,np.random.default_rng(6612),800)
            genes=np.column_stack([dsub[g].to_numpy() for g in (*NEG,*PLEIO)])
            z=(genes-genes.mean(0))/genes.std(0)
            controls={g:z[:,i] for i,g in enumerate((*NEG,*PLEIO))}
            controls["housekeeping_panel"]=z[:,:3].mean(1)
            tag={"grouping":grouping,"stratum":st,"N":len(y),"pN0":int((y==0).sum()),"pN_positive":int(y.sum())}
            for m in ("mol_score","stroma_score","frmil_logit_raw"):
                t=common[m].to_numpy()
                for i,conf in enumerate(CONFOUNDER_NAMES):
                    Z=np.column_stack((T,dsub["age"].to_numpy(),dsub["male"].to_numpy(),np.delete(x,i,axis=1)))
                    rr=rc(residual(Z,t),residual(Z,x[:,i]))
                    rb=[]
                    for j in boot:
                        rb.append(rc(residual(Z[j],t[j]),residual(Z[j],x[j,i])))
                    lo,hi,pp,nboot=ci_boot(rb,rr)
                    proxy.append({**tag,"predictor":m,"control":conf,"partial_r":rr,"ci_low":lo,"ci_high":hi,
                                  "cluster_p":pp,"bootstrap_n":nboot,"technical_proxy_not_pixel_OD":conf=="UNI2_h_norm"})
                for c,v in controls.items():
                    est=c3_diff(x,y,t,v,C)
                    boots=np.array([c3_diff(x[j],y[j],t[j],v[j],C[j]) for j in boot]) if boot else np.empty((0,4))
                    lo,hi,pdiff,nboot=ci_boot(boots[:,2],est[2])
                    _,_,tp,_=ci_boot(boots[:,0],est[0])
                    results.append({**tag,"predictor":m,"negative_control":c,
                                    "control_kind":"pleiotropic_proliferation" if c in PLEIO else "locked_housekeeping",
                                    "adjustment":"pT fixed effects, SMC gene mean z, ABSOLUTE purity",
                                    "design_rank":int(np.linalg.matrix_rank(C)),
                                    "target_partial_r":est[0],"target_cluster_p":tp,"control_partial_r":est[1],
                                    "delta_absolute_r":est[2],"delta_ci_low":lo,"delta_ci_high":hi,"p_diff_cluster":pdiff,
                                    "target_control_partial_r":est[3],"bootstrap_n":nboot,
                                    "passes_prespecified_delta_and_pdiff":bool(est[2]>=0.05 and pdiff<0.05 and lo>0)})
    pd.DataFrame(results).to_csv(RES/"gate2_C3_specificity.tsv",sep="\t",index=False,na_rep="NA")
    pd.DataFrame(proxy).to_csv(RES/"gate2_technical_proxy_partial.tsv",sep="\t",index=False,na_rep="NA")
    return results

def main():
    assert (RT/"model_done.json").is_file(),"Model run has no success receipt"
    p=pd.read_csv(RES/"gate2_oof_wide.tsv",sep="\t")
    d=pd.read_csv(RT/"analysis_frame.tsv",sep="\t",index_col="case_id")
    d=d.join(pd.read_csv(RT/"tile_technical.tsv",sep="\t",index_col="case_id"))
    assert set(p.case_id)==set(d.index) and len(p)==len(d)*6
    counts=evaluate(p,d)
    print("OOF_HARD_ACCOUNTS_DONE",counts,flush=True)
    c3=c3_and_proxy(p,d)
    save_json(RT/"metrics_done.json",{"status":"COMPLETED","utc":utc(),"plot_data_counts":counts,
             "C3_comparisons":len(c3),"OOF_source_sha256":file_sha(RES/"gate2_oof_wide.tsv")})
    print("METRICS_COMPLETE",utc(),flush=True)
if __name__=="__main__":
    main()
