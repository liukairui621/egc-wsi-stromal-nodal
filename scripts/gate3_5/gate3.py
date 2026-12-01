"""Donor-level tissue localization and patient-level CPTAC protein boundaries."""
import argparse
import importlib.util
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import io, spatial, stats
from statsmodels.stats.multitest import multipletests

from common import (ROOT, SHARED, WORK, INPUTS, RESULTS, PLOT, SCOUT, SPEC_HASH,
                    CAF, SMC, utc, sha, freeze, load, dump, tsv, external_score,
                    weighted_axis, zscore, official, t_stage, n_stage, residual, contrasts_summary)

sys.path.insert(0, str(ROOT/'scripts'))
from gate2_metrics import fit_glm

BASE = ROOT.parent
EXISTING = BASE/'GC_PureDry_P1_2026'
S_PATIENT = ['Sample','Case','Pathologic T Stage','Pathologic N Stage']
EPITHELIAL = ['EPCAM','KRT8','KRT18','KRT19']
LYMPH = ['LYVE1','PROX1','VEGFC','FLT4']

def done(branch, values):
    dump(WORK/f'gate3_{branch}_done.json', {'timestamp':utc(), 'frozen_score_sha256':SPEC_HASH, **values})

def adjust_bh(table, by, value, out):
    for _, group in table.groupby(by, dropna=False):
        ok = group[value].dropna()
        if len(ok):
            table.loc[ok.index, out] = multipletests(ok,method='holm')[1]
    return table

def single_cell(spec):
    keys = ['source','donor_id','compartment']
    cap = pd.read_csv(WORK/'scrna_capture_pseudobulks.tsv', sep='\t')
    n = cap.drop_duplicates(keys+['capture']).groupby(keys)[['cells','corrected_library']].sum()
    gene = cap.groupby(keys+['gene']).corrected_count.agg(lambda s: s.sum(min_count=len(s)))
    gene_wide = gene.unstack('gene').join(n).reset_index()
    gene_names = cap.gene.unique().tolist()
    raw = gene_wide[gene_names].copy()
    gene_wide[gene_names] = np.log1p(raw.div(gene_wide.corrected_library, axis=0)*1e6)
    gene_wide['Frontier_Crosslink_RNA'], _ = external_score(gene_wide, spec)
    gene_wide['SMC_mean_log1pCPM'] = gene_wide[SMC].mean(axis=1,skipna=False)
    gene_wide['CAF_expression_control'] = gene_wide[['DCN','LUM']].mean(axis=1,skipna=False)
    ep = [x for x in EPITHELIAL if x in gene_wide]
    gene_wide['epithelial_expression_control'] = gene_wide[ep].mean(axis=1,skipna=False)
    tsv(PLOT/'gate3_scrna_donor_compartments.tsv',gene_wide)
    comparisons = CAF+SMC+['Frontier_Crosslink_RNA','SMC_mean_log1pCPM','CAF_expression_control','epithelial_expression_control']
    out, counts, c1 = [], [], {}
    for cohort, g in gene_wide.groupby('source'):
        smc = 'SMC_marker_proxy' if cohort=='GSE183904' else 'SMC'
        flags = pd.read_csv(WORK/'scrna_capture_keys.tsv',sep='\t').query('source==@cohort')
        full_primary = flags.patient.nunique()
        positive = [*spec['frozen_scoring']['required_candidate_rank_anchor'],*SMC]
        matrix = WORK/f'{cohort}_scrna_donor_compartment_C1.tsv'
        q = g.reset_index(drop=True)
        values = q[positive].T
        values.columns = q.donor_id+'::'+q.compartment
        values.insert(0,'gene',values.index)
        tsv(matrix,values)
        rc = official(RESULTS/f'gate3_{cohort}_scrna_C1.log','--matrix',matrix,'--panel-genes',','.join(positive))
        c1[cohort] = {'native_panel_rc':rc,
            'C1_missing_or_constant':[v for v in positive if pd.isna(q[v].std()) or q[v].std()<1e-6]}
        for level in (1,10):
            eligible = g[g.cells.ge(level)]
            ca = {label:set(eligible.loc[eligible.compartment.eq(label),'donor_id'])
                  for label in ('CAF',smc,'Malignant_epithelium','Tumor_source_epithelium')}
            confirmed_ep = ca['Malignant_epithelium']
            epi = ca['Tumor_source_epithelium'] | confirmed_ep
            strict = ca['CAF'] & ca[smc] & confirmed_ep
            proxy = ca['CAF'] & ca[smc] & epi
            counts.append({'source':cohort,'minimum_cells_per_donor_compartment':level,
                   'primary_donors_in_ledger':full_primary,'primary_donors_available':int(flags[flags.status.eq('KEYED_MATCH')].patient.nunique()),
                   'CAF_donors':len(ca['CAF']),'SMC_or_proxy_donors':len(ca[smc]),
                   'malignancy_label_verified_donors':len(confirmed_ep),
                   'malignant_triad_observed':len(strict),'source_epithelial_triad':len(proxy),
                   'malignant_triad_status':'ESTIMABLE' if len(strict)>=3 else 'NOT_ESTIMABLE_MALIGNANCY_LABEL_NOT_VERIFIED',
                   'smc_label':smc, 'tumor_source_epithelial_donors':len(epi)})
            if level != 10:
                continue
            eligible = eligible.copy()
            eligible['compartment'] = eligible.compartment.replace({'Malignant_epithelium':'Tumor_source_epithelium'})
            # Cohort strata are never pooled. Same-donor pairs may qualify when a triad does not.
            for subset, ids in [('all_available_pairwise',set(eligible.donor_id)),('matched_source_epithelial_triad',proxy)]:
                for a,b in combinations(['CAF',smc,'Tumor_source_epithelium'],2):
                    left = eligible.loc[eligible.compartment.eq(a)&eligible.donor_id.isin(ids)].set_index('donor_id')
                    right = eligible.loc[eligible.compartment.eq(b)&eligible.donor_id.isin(ids)].set_index('donor_id')
                    i = left.index.intersection(right.index)
                    for target in comparisons:
                        effect = left.loc[i,target]-right.loc[i,target]
                        out.append({'source':cohort,'comparison_set':subset,'contrast':f'{a}_minus_{b}',
                                 'estimand':target,'analysis_unit':'donor','minimum_cells':level,
                                 **contrasts_summary(effect,target)})
    frame = adjust_bh(pd.DataFrame(out),['source','comparison_set'],'p_value','p_holm')
    tsv(RESULTS/'gate3_scrna_paired_contrasts.tsv',frame)
    tsv(RESULTS/'gate3_scrna_donor_denominators.tsv',counts)
    tsv(RESULTS/'gate3_scrna_capture_alignment.tsv',pd.read_csv(WORK/'scrna_capture_keys.tsv',sep='\t'))
    done('scrna',{'rows':len(gene_wide),'denominators':counts,'c1_audit':c1,
                 'limitation':'Tumor-source epithelial proxies receive no unverified malignancy label. GSE183904 atlas mural annotation requires an independent smooth muscle marker enrichment filter.'})

def get_stiffcalc():
    path = SHARED/'breakthrough_runners/44_run_StiffCalc_MatrixStiffness.py'
    s = importlib.util.spec_from_file_location('stiffcalc',path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return path,m

def spatial_block_p(x,y,block,seed):
    # Cluster wild randomization of centered rank association contributions.
    x,y = np.asarray(x),np.asarray(y)
    if len(x)<30 or min(np.std(x),np.std(y)) < 1e-10:
        return np.nan,np.nan,0
    x = x - x.mean()
    y = y - y.mean()
    score = x*y/np.sqrt(np.sum(x*x)*np.sum(y*y))
    groups = pd.Series(score).groupby(block,sort=True).sum().to_numpy()
    if len(groups)<8:
        return float(score.sum()),np.nan,len(groups)
    observed = abs(groups.sum())
    draw = np.random.default_rng(seed).choice([-1,1],size=(1999,len(groups)))
    p=(1+np.count_nonzero(np.abs(draw @ groups)>=observed-1e-14))/(len(draw)+1)
    return float(score.sum()),float(p),len(groups)

def visium(spec):
    source = load(SCOUT)['layer_C']['GSE251950']
    cache = Path(source['cache'])
    roi_file = EXISTING/'plot_data/Fig1_Visium_spot_domains_locked6_CD8.tsv'
    roi = pd.read_csv(roi_file,sep='\t',usecols=['sample_id','donor','barcode','array_r','array_c','px_x','px_y','band','epithelial_rank_mean'])
    runner,stiffcalc = get_stiffcalc()
    edge_genes = spec['frozen_scoring']['required_candidate_rank_anchor']
    gene_list = sorted(set(edge_genes+SMC+LYMPH+['DCN','LUM','EPCAM','KRT19']+stiffcalc.STIFFCALC_GENES))
    spot_tables, donor_rows, c1_rows = [], [], []
    for number,(gsm,section) in enumerate(sorted(source['sections'].items())):
        folder = cache/gsm
        feature = pd.read_csv(folder/'features.tsv.gz',sep='\t',header=None,names=['id','gene','tag'])
        barcode = pd.read_csv(folder/'barcodes.tsv.gz',header=None)[0]
        counts = io.mmread(folder/'matrix.mtx.gz').tocsr()
        assert tuple(counts.shape)==(len(feature),len(barcode)) and barcode.is_unique
        pos = pd.read_csv(folder/'tissue_positions_list.csv',header=None,
            names=['barcode','tissue','array_r','array_c','px_y','px_x']).query('tissue==1').set_index('barcode')
        assert pos.index.is_unique and barcode.isin(pos.index).all()
        coord = pos.loc[barcode].reset_index()
        donor = section['sample_title'].replace('-PM','')
        site = 'primary' if section['tissue']=='Gastric Cancer' else 'peritoneal_paired_description'
        saved = roi[roi.sample_id.eq(gsm)]
        if saved.empty:
            # Apply the cached ROI's fixed epithelial/top-quartile hex-grid rule to the paired metastasis.
            neighbors = {}
            full = coord[['array_r','array_c']].to_numpy()
            points = {tuple(p):i for i,p in enumerate(full)}
            for i,(r,c) in enumerate(full):
                neighbors[i] = [points[(r+dy,c+dx)] for dy,dx in ((0,-2),(0,2),(-1,-1),(-1,1),(1,-1),(1,1)) if (r+dy,c+dx) in points]
        else:
            joined = coord.merge(saved.drop(columns=['donor','sample_id']),on=['barcode','array_r','array_c','px_x','px_y'],how='left',validate='1:1')
            assert joined.band.notna().all() and len(joined)==len(coord)
            coord = joined
        umi = np.asarray(counts.sum(axis=0)).ravel()
        nonzero = umi>0
        assert nonzero.all()
        expr = pd.DataFrame({g:np.asarray(counts[feature.index[feature.gene.eq(g)],:].sum(axis=0)).ravel()
                                if (feature.gene==g).any() else np.nan for g in gene_list})
        cpm = expr.div(umi,axis=0)*1e6
        if saved.empty:
            ep = cpm[['EPCAM','KRT19']].rank(pct=True).mean(axis=1).to_numpy()
            sort = np.lexsort((full[:,1],full[:,0],-ep))
            starts = set(sort[:int(np.ceil(len(ep)*.25))])
            frontier = starts
            seen = starts.copy()
            bands = np.full(len(ep),'Distal_Stroma',dtype='U20')
            bands[list(starts)] = 'Tumor_Core'
            for _ in range(2):
                frontier = {j for i in frontier for j in neighbors[i]}-seen
                bands[list(frontier)] = 'Peritumoral_Cuff'
                seen |= frontier
            while frontier:
                frontier = {j for i in frontier for j in neighbors[i]}-seen
                seen |= frontier
            bands[list(set(range(len(ep)))-seen)] = 'Disconnected'
            coord['band'],coord['epithelial_rank_mean'] = bands, ep
        score,_ = external_score(cpm,spec)
        try:
            st,proof = stiffcalc.compute_stiffcalc(cpm.T, norm_mode='zscore_only', min_genes=6)
            stiff = st.stiff_logit.to_numpy()
            active = proof['active_genes']
        except RuntimeError:
            stiff,active=np.full(len(cpm),np.nan),[]
        loc = np.column_stack((coord.array_c*50,coord.array_r*(50*np.sqrt(3))))
        core = coord.band.eq('Tumor_Core')
        interface = coord.band.eq('Peritumoral_Cuff')
        distance = spatial.cKDTree(loc[core]).query(loc)[0]
        lymph = cpm[LYMPH].rank(pct=True).mean(axis=1,skipna=False)
        fibro = cpm[['DCN','LUM']].rank(pct=True)
        muscle = cpm[SMC].rank(pct=True)
        comp = pd.concat([fibro,muscle,coord[['epithelial_rank_mean']]],axis=1)
        comp['log_umi'] = np.log1p(umi)
        ranked = cpm[CAF+LYMPH].rank(pct=True)
        ranked['Frontier_Crosslink_RNA'] = score.rank(pct=True)
        ranked['StiffCalc'] = pd.Series(stiff).rank(pct=True)
        ranked['lymphatic_4_marker'] = lymph.rank(pct=True)
        cov = comp.to_numpy()
        adj = pd.DataFrame(residual(ranked.to_numpy(),cov),columns=ranked.columns)
        chunk = coord[['barcode','array_r','array_c','px_x','px_y','band','epithelial_rank_mean']].copy()
        chunk.insert(0,'donor_id',donor)
        chunk.insert(1,'sample_id',gsm)
        chunk.insert(2,'lesion',site)
        chunk['distance_to_epithelial_core_grid_um'] = distance
        chunk['interface_spot'] = interface
        chunk['UMI'] = umi
        chunk['Frontier_Crosslink_RNA'] = score
        chunk['StiffCalc_mixed_spot_logit'] = stiff
        chunk['lymphatic_4_marker_rank_mean'] = lymph
        chunk = pd.concat([chunk,np.log1p(cpm).add_prefix('log1p_CPM_'),adj.add_prefix('adjusted_rank_')],axis=1)
        spot_tables.append(chunk)
        block_xy = np.floor((loc - loc.min(axis=0))/400).astype(int)
        block_name = np.array([f'{x}_{y}' for x,y in block_xy])
        contrasts = [
          ('axis_vs_StiffCalc','Frontier_Crosslink_RNA','StiffCalc'),
          ('axis_vs_lymphatic4','Frontier_Crosslink_RNA','lymphatic_4_marker'),
          *[(f'{g}_vs_COL11A1',g,'COL11A1') for g in ['FAP','PDPN','LOXL2']],
          *[(f'axis_vs_{g}','Frontier_Crosslink_RNA',g) for g in LYMPH],
        ]
        for j,(name,a,b) in enumerate(contrasts):
            good = interface & adj[a].notna() & adj[b].notna()
            effect,p,nblock = spatial_block_p(adj.loc[good,a],adj.loc[good,b],block_name[good],40104+number*100+j)
            donor_rows.append({'donor_id':donor,'sample_id':gsm,'lesion':site,'contrast':name,
                   'effect':effect,'effect_unit':'interface_spot_partial_rank_r','n_grid_spots':int(good.sum()),
                   'n_spatial_blocks':nblock,'P_within_section_block_wild':p,'analysis_unit':'donor',
                   'cuff_mean':adj.loc[interface,a].mean(),'distal_mean':adj.loc[coord.band.eq('Distal_Stroma'),a].mean()})
        for g in CAF:
            delta=adj[g]-adj['COL11A1'] if g!='COL11A1' else adj[g]
            cuff,distal=delta[interface].mean(),delta[coord.band.eq('Distal_Stroma')].mean()
            donor_rows.append({'donor_id':donor,'sample_id':gsm,'lesion':site,
              'contrast':f'{g}_relative_spatial_distribution' if g!='COL11A1' else 'COL11A1_spatial_distribution',
              'effect':cuff-distal,'effect_unit':'cuff_minus_distal_adjusted_rank','n_grid_spots':int(interface.sum()),
              'analysis_unit':'donor','cuff_mean':cuff,'distal_mean':distal})
        c1_rows.append({'sample_id':gsm,'donor_id':donor,'lesion':site,'n_tissue_spots':len(cpm),
              'n_interface':int(interface.sum()),'active_frozen_rank_genes':int(cpm[edge_genes].std().gt(0).sum()),
              'active_StiffCalc_n':len(active),'StiffCalc_genes':','.join(active),
              'active_adjustment_and_lymph_genes':int(cpm[SMC+LYMPH+['DCN','LUM']].std().gt(0).sum()),
              'epithelial_positive_KRT19_cuff_minus_distal':float(np.log1p(cpm.KRT19[interface]).mean()-
                                                               np.log1p(cpm.KRT19[coord.band.eq('Distal_Stroma')]).mean()),
              'input_feature_sha256':sha(folder/'features.tsv.gz'),'input_counts_sha256':sha(folder/'matrix.mtx.gz'),
              'input_coordinate_sha256':sha(folder/'tissue_positions_list.csv')})
    long = pd.concat(spot_tables,ignore_index=True)
    tsv(PLOT/'gate3_visium_interface_spots.tsv',long,float_format='%.8g')
    donor_data = pd.DataFrame(donor_rows)
    assert donor_data.query('lesion=="primary"').donor_id.nunique()==9
    tsv(PLOT/'gate3_visium_donor_summary.tsv',donor_data)
    tsv(RESULTS/'gate3_visium_section_C1.tsv',c1_rows)
    combined = pd.DataFrame([{'contrast':name,'analysis_unit':'donor','effect_unit':kind,
                  **contrasts_summary(g.effect,'all_prespecified_spatial_contrasts')}
              for (name,kind),g in donor_data.query('lesion=="primary"').groupby(['contrast','effect_unit'])])
    tsv(RESULTS/'gate3_visium_donor_tests.tsv',adjust_bh(combined,['family'],'p_value','p_holm'))
    done('visium',{'sections':c1_rows,'rows':len(long),'ROI_sha256':sha(roi_file),
                   'StiffCalc_runner_sha256':sha(runner),'primary_donors':9,
                   'methods':'Pre-existing epithelial hex-grid cuff, two neighboring rings. Block sign randomization 400 µm within slides; signed-rank donor inference. StiffCalc is a mixed-spot RNA projection.'})

def cptac(spec):
    src = load(SCOUT)['layer_A']['CPTAC_GC']
    protein_path = Path(src['proteome_source'])
    cl_path = INPUTS/'GC_Jan2025_clinical_data.tsi'
    if sha(cl_path) != src['clinical_source_sha256']:
        raise ValueError('CPTAC clinical checksum mismatch')
    cl = pd.read_csv(cl_path,sep='\t',skiprows=[1],usecols=S_PATIENT,dtype=str)
    cl = cl[cl.Sample.str.endswith('.T',na=False)].copy()
    vals = pd.read_csv(protein_path,sep='\t',index_col=0)
    if not vals.index.is_unique:
        raise ValueError('CPTAC protein identifiers are not unique')
    vals = vals.loc[CAF+SMC].T
    q = cl.merge(vals,left_on='Sample',right_index=True,how='inner',validate='1:1')
    assert q.Case.is_unique
    q['pT'] = t_stage(q['Pathologic T Stage'])
    q['pN_plus'] = n_stage(q['Pathologic N Stage'])
    c1_path = WORK/'cptac_C1_protein.tsv'
    matrix = q.set_index('Sample')[CAF+SMC].T
    matrix.insert(0,'gene',matrix.index)
    tsv(c1_path,matrix)
    rc = official(RESULTS/'gate3_cptac_C1.log','--matrix',c1_path,'--panel-genes',','.join(CAF+SMC))
    if rc:
        done('cptac',{'status':'NOT_ESTIMABLE_C1','C1_rc':rc,'linked_tumors':len(q)})
        return
    valid = q[['pT','pN_plus',*CAF]].notna().all(axis=1)
    cc = q.loc[valid].copy()
    z = zscore(cc[CAF+SMC])
    cc['protein_signed_weighted_Z'] = z[CAF] @ pd.Series(spec['signed_weights'])
    cc['protein_SMC_mean_Z'] = z[SMC].mean(axis=1,skipna=False)
    candidates = CAF+['protein_signed_weighted_Z']
    q = q.join(cc[['protein_signed_weighted_Z','protein_SMC_mean_Z']])
    q['primary_model_complete_case'] = valid
    q['SMC_adjustment_complete_case'] = valid & q[SMC].notna().all(axis=1)
    tsv(PLOT/'gate3_cptac_protein_patients.tsv',q)
    cc = cc.reset_index(drop=True)
    clinical_n = int(q[['pT','pN_plus']].notna().all(axis=1).sum())
    info = {'staged_tumors':clinical_n,'profile_n':len(q),'common_cases':len(cc),
          'n_pN0':int((cc.pN_plus==0).sum()),'n_pN_positive':int((cc.pN_plus==1).sum())}
    outcomes, smc_links = [], []
    y = cc.pN_plus.to_numpy()
    a = pd.get_dummies(cc.pT,drop_first=True,dtype=float).to_numpy()
    for g in candidates+['protein_SMC_mean_Z']:
        model_specs = ['pT', 'pT_plus_SMC'] if g in candidates else ['pT']
        for name in model_specs:
            fields = [g] if name=='pT' else [g,'protein_SMC_mean_Z']
            model_cc = cc[fields].notna().all(axis=1)
            exposure = cc.loc[model_cc,g].to_numpy()
            exposure = (exposure-exposure.mean())/exposure.std(ddof=1)
            controls = a[model_cc]
            if name=='pT_plus_SMC':
                controls = np.column_stack((controls,cc.loc[model_cc,'protein_SMC_mean_Z']))
            yy = y[model_cc]
            design = np.column_stack((np.ones(len(yy)),controls,exposure))
            try:
                m = fit_glm(yy,design)
                lo,hi=m.conf_int()[-1]
                rec={'status':'ESTIMATED','OR_per_protein_SD':np.exp(m.params[-1]),'ci_low':np.exp(lo),
                     'ci_high':np.exp(hi),'p_value':m.pvalues[-1]}
            except (ValueError,np.linalg.LinAlgError):
                rec={'status':'NOT_ESTIMABLE_GLM'}
            outcomes.append({'stratum':'all_definite_pT','model':name,'exposure':g,'analysis_unit':'patient',
                **info,'common_cases':len(yy),'n_pN0':int((yy==0).sum()),'n_pN_positive':int((yy==1).sum()),**rec})
        if g not in candidates:
            continue
        for marker in SMC+['protein_SMC_mean_Z']:
            link_cc = cc[[g,marker]].notna().all(axis=1)
            markers = cc.loc[link_cc,[g,marker]].to_numpy()
            controls = a[link_cc]
            ranks = stats.rankdata(markers,axis=0)
            r = np.corrcoef(residual(ranks,controls).T)[0,1]
            rng = np.random.default_rng(3405)
            rb = []
            for draw in rng.integers(0,len(markers),size=(1500,len(markers))):
                rr = residual(stats.rankdata(markers[draw],axis=0),controls[draw])
                rb.append(np.corrcoef(rr.T)[0,1])
            lo,hi=np.nanquantile(rb,[.025,.975])
            smc_links.append({'exposure':g,'comparator':marker,'analysis_unit':'patient','n':len(markers),
                              'partial_spearman_pT':r,'ci_low':lo,'ci_high':hi})
    small = cc[cc.pT.isin([1,2])]
    for g in candidates:
        neg,pos=(small.loc[small.pN_plus.eq(v),g].to_numpy() for v in (0,1))
        rng=np.random.default_rng(751)
        row={'stratum':'pT1_T2_description','analysis_unit':'patient','exposure':g,'N':len(small),
             'n_pN0':len(neg),'n_pN_positive':len(pos),'status':'DESCRIPTIVE'}
        if min(len(neg),len(pos))>=2:
            delta = np.median(rng.choice(pos,size=(4000,len(pos)),replace=True),axis=1)-np.median(rng.choice(neg,size=(4000,len(neg)),replace=True),axis=1)
            row.update(median_delta=np.median(pos)-np.median(neg),ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975))
        outcomes.append(row)
    tsv(RESULTS/'gate3_cptac_protein_pN.tsv',outcomes)
    tsv(RESULTS/'gate3_cptac_protein_smc_correlations.tsv',smc_links)
    done('cptac',{**info,'pT1_T2_clinical_n':int(q.pT.isin([1,2]).mul(q.pN_plus.notna()).sum()),
                   'pT1_T2_complete_n':len(small),'C1_rc':rc,'protein_sha256':sha(protein_path),
                   'clinical_sha256':sha(cl_path),'protein_score_unit':'TMT marker Z scores with frozen signs and weights'})

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('branch',choices=['scrna','visium','cptac'])
    name=p.parse_args().branch
    globals()[{'scrna':'single_cell'}.get(name,name)](freeze())
