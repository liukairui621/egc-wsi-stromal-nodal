"""External source ingestion, outcome-free C1 checks, and the recorded pN release."""
import argparse
import csv
import gzip
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (ROOT, WORK, INPUTS, RESULTS, SCOUT, SPEC, SPEC_HASH, COHORTS, CAF, SMC, HOUSE,
                    utc, sha, load, dump, tsv, freeze, external_score, official,
                    t_stage, n_stage, male, zscore)

BASE = ROOT.parent
PERI = BASE/'GC_P1_PeritonealMet_CAF_Lipid_Spatial'
RAW_META = PERI/'metadata/gate1_brief'
ACRG_CSV = RAW_META/'ACRG_clinical_FINAL_raw.csv'
ACRG_FIELDS = ['Tumor ID','sex','age','T','N','LAUREN 1=intestinal, 2=diffuse, 3=mixed']
SOURCES = {c: INPUTS/f'{c}_series_matrix.txt.gz' for c in COHORTS}
SOURCES['GSE62254'] = PERI/'data/gate2/GSE62254_series_matrix.txt.gz'
MS = ['RPS4Y1','KDM5D','DDX3Y']
BIO = ['XIST',*MS,'MLH1','IFNG','CD8A','GZMB','CD274']
LOCK_TUPLES = {'GSE62254':(298,38,260),'GSE84437':(433,80,353),'GSE13861':(60,17,43)}

def safe_characteristics(path, names, *, outcomes=False):
    kept = {}
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f:
        for i,line in enumerate(f):
            if line.startswith('!series_matrix_table_begin'):
                h = next(csv.reader([next(f)],delimiter='\t'))
                assert h[0]=='ID_REF' and h[1:]==kept['sample_id']
                return pd.DataFrame(kept).set_index('sample_id'),i+1
            if line.startswith(('!Sample_geo_accession\t','!Sample_title\t','!Sample_platform_id\t')):
                k,v=line.rstrip('\r\n').split('\t',1)
                kept[{'!Sample_geo_accession':'sample_id','!Sample_title':'short_title','!Sample_platform_id':'platform'}[k]] = next(csv.reader([v],delimiter='\t'))
            elif line.startswith('!Sample_characteristics_ch1\t'):
                prefix = line.split('\t',2)[1].lstrip('"').split(':',1)[0].strip().lower()
                if prefix in names:
                    if prefix in {'ptstage','pnstage'} and not outcomes:
                        raise RuntimeError('pT/pN extraction not enabled')
                    # Unknown and blank values remain missing.
                    row = next(csv.reader([line.rstrip('\r\n')],delimiter='\t'))[1:]
                    assert prefix not in kept
                    kept[prefix] = [a.partition(':')[2].strip() or None for a in row]
    raise ValueError(f'No complete series matrix table header in {path}')

def member_sets(path):
    current, groups = None, {}
    with path.open() as f:
        for line in f:
            if line.startswith('^SAMPLE = '):
                current = line.split(' = ',1)[1].strip()
                if current in groups:
                    raise RuntimeError('Duplicate GEO sample identity in SOFT')
                groups[current] = set()
            if line.startswith('!Sample_series_id = '):
                groups[current].add(line.split(' = ',1)[1].strip())
    return groups

def yg_ids(title):
    return title.astype(str).str.extract(r'(?:^|[_ \-])YG0*(\d+)T(?=$|[-_ \tV])',flags=re.I)[0].map(
        lambda v: f'YG{int(v)}T' if pd.notna(v) else np.nan)

def supplementary13861(allow_outcome=False):
    wb = Path(load(SCOUT)['layer_B']['cohorts']['GSE13861']['clinical_workbook'])
    # Skip pT/pN cells at C1 so an outcome array is never materialized in that process.
    if allow_outcome:
        columns = 'c("text","text","text","text","text",rep("skip",5))'
    else:
        columns = 'c(rep("text",3),rep("skip",7))'
    r = (f'suppressPackageStartupMessages(library(readxl)); '
         f'z<-read_excel(commandArgs(TRUE)[1],sheet=2,col_types={columns}); '
         'write.table(z,sep="\t",row.names=FALSE,quote=TRUE,na="NA")')
    text = subprocess.check_output(['Rscript','-e',r,str(wb)],text=True)
    from io import StringIO
    out = pd.read_csv(StringIO(text),sep='\t',dtype=str)
    out['person_id'] = yg_ids(out['Array ID'])
    out = out[out.person_id.notna()].set_index('person_id',verify_integrity=True)
    out['age'] = pd.to_numeric(out.Age.str.extract(r'^(\d+(?:\.\d+)?)$')[0],errors='coerce')
    out['male'] = male(out.Gender)
    return out[['age','male',*(['T','N'] if allow_outcome else [])]]

def identity(cohort, sc, *, outcomes=False):
    field = {'GSE62254':{'patient'}, 'GSE84437':{'sex','age'}, 'GSE13861':set()}[cohort].copy()
    if outcomes and cohort=='GSE84437':
        field.update(['ptstage','pnstage'])
    header, start = safe_characteristics(SOURCES[cohort],field,outcomes=outcomes)
    assert header.index.is_unique and set(header.platform)=={COHORTS[cohort]}
    if cohort=='GSE62254':
        metadata = pd.read_csv(ACRG_CSV,usecols=ACRG_FIELDS if outcomes else ACRG_FIELDS[:3],dtype=str)
        metadata = metadata.rename(columns={'Tumor ID':'person_id'})
        metadata.person_id = metadata.person_id.str.strip()
        metadata['male'] = male(metadata.sex)
        sex_info = metadata.sex.str.upper().str.strip().value_counts().to_dict()
        if metadata.male.isna().all() and set(sex_info)=={'1','2'}:
            raise RuntimeError('ACRG numeric sex coding needs documented source mapping')
        metadata['age'] = pd.to_numeric(metadata.age,errors='coerce')
        header['person_id'] = header.patient.str.strip()
        fields = ['age','male',*ACRG_FIELDS[3:]] if outcomes else ['age','male']
        header = header.join(metadata.set_index('person_id',verify_integrity=True)[fields],on='person_id',validate='1:1')
        assert header.age.notna().sum()>=295
    if cohort=='GSE84437':
        membership = member_sets(RAW_META/'GSE84437_samples.soft.txt')
        assert set(header.index)==set(membership)
        header['original_subseries'] = ['GSE84426' if 'GSE84426' in membership[g]
            else 'GSE84433' if 'GSE84433' in membership[g] else 'GSE147163' for g in header.index]
        assert header.original_subseries.value_counts().to_dict()=={'GSE84433':357,'GSE84426':76,'GSE147163':50}
        header['person_id'] = header.short_title
        header['male'] = male(header.sex)
        header['age'] = pd.to_numeric(header.age,errors='coerce')
        header=header[header.original_subseries.ne('GSE147163')]
        if outcomes:
            header=header.rename(columns={'ptstage':'T','pnstage':'N'})
    if cohort=='GSE13861':
        header['person_id']=yg_ids(header.short_title)
        header=header[header.person_id.notna() & ~header.short_title.str.startswith('GIST_')].join(supplementary13861(outcomes),on='person_id',validate='1:1')
        assert len(header)==65 and header.age.notna().sum()>=60
    assert header.person_id.notna().all() and header.person_id.is_unique
    return header,start

def annotation_map(platform, sc):
    src = sc['layer_B']['exact_platform_probe_maps'][platform]
    path = Path(src['source']) if platform!='GPL6884' else INPUTS/'GPL6884.annot.gz'
    # GPL6884's source in the scout was a GEO full tab-delimited platform export.
    mapping = {k:tuple(v) for k,v in src['exact_single_symbol_probes'].items() if v}
    bio = {g:[] for g in BIO}
    found_header=False
    with gzip.open(path,'rt',encoding='utf-8',errors='replace') as f:
        for line in f:
            if not found_header:
                if line.startswith('ID\t'):
                    names=line.rstrip('\r\n').split('\t')
                    idx=names.index('Gene symbol')
                    found_header=True
                continue
            row=line.rstrip('\r\n').split('\t')
            if len(row)>idx and row[idx].strip() in bio:
                bio[row[idx].strip()].append(row[0])
    if not found_header:
        raise ValueError(f'GPL annotation header missing {platform}')
    mapping.update({k:tuple(v) for k,v in bio.items() if v})
    return mapping,path

def complete_matrix(path,start):
    expr = pd.read_csv(path,sep='\t',skiprows=start,index_col=0,
                       comment='!',compression='gzip',low_memory=False)
    assert expr.index.is_unique and expr.columns.is_unique
    return expr

def overlap_expression(matrix):
    a,b = (matrix[c] for c in ('GSE84437','GSE13861'))
    probes = a.index.intersection(b.index)
    aa=a.loc[probes].to_numpy()
    bb=b.loc[probes].to_numpy()
    keep=np.isfinite(aa).all(axis=1)&np.isfinite(bb).all(axis=1)
    av,bv=aa[keep],bb[keep]
    ranks = []
    for x in (av,bv):
        rr=stats.rankdata(x,axis=0).astype('float32')
        rr-=rr.mean(0)
        rr/=np.linalg.norm(rr,axis=0)
        ranks.append(rr)
    sim=ranks[0].T@ranks[1]
    i,j=np.unravel_index(np.argmax(sim),sim.shape)
    eq=[]
    for k,t in np.argwhere(sim>.99):
        if np.array_equal(av[:,k],bv[:,t]):
            eq.append([str(a.columns[k]),str(b.columns[t])])
    return {'n_shared_finite_probes':int(keep.sum()),'all_pair_comparisons':int(sim.size),
        'highest_rank_rho':float(sim[i,j]),'top_pair':[str(a.columns[i]),str(b.columns[j])],
        'pairs_above_0_99':int((sim>.99).sum()),'exact_expression_duplicates':eq,
        'person_crosswalk':'UNAVAILABLE_DO_NOT_POOL_YONSEI_COHORTS'}

def preflight():
    spec=freeze()
    sc=load(SCOUT)
    if not all((WORK/f'gate3_{x}_done.json').exists() for x in ('scrna','visium','cptac')):
        raise RuntimeError('Gate 3 branch receipts missing')
    if not (RESULTS/'gate3_calculation_and_design_sanity.log').exists():
        raise RuntimeError('Gate 3 firewall receipt missing')
    rows,full,coverage,probes_rows=[],{},[],[]
    for cohort,platform in COHORTS.items():
        src=SOURCES[cohort]
        header,start=identity(cohort,sc)
        matrix=complete_matrix(src,start)
        assert set(header.index).issubset(matrix.columns)
        assay = matrix.loc[:,header.index]
        full[cohort]=assay
        ann,ann_file=annotation_map(platform,sc)
        frozen=spec['exact_single_symbol_probes'][platform]
        genes={}
        for gene in dict.fromkeys([*frozen,*SMC,*HOUSE,*BIO]):
            probes=list(frozen[gene]) if gene in frozen else list(ann.get(gene,[]))
            measured=[p for p in probes if p in assay.index]
            for p in probes or ['']:
                probes_rows.append({'cohort':cohort,'platform':platform,'gene':gene,'probe':p or None,
                   'found_in_matrix':p in assay.index,'role':'frozen_rank_anchor' if gene in frozen else 'control'})
            if measured and (gene not in frozen or len(measured)==len(probes)):
                genes[gene]=np.median(assay.loc[measured].to_numpy(dtype=float),axis=0)
        frame=pd.DataFrame(genes,index=assay.columns).reindex(columns=list(dict.fromkeys([*frozen,*SMC,*HOUSE,*BIO])))
        frame.index.name='sample_id'
        mandatory=[*frozen,*SMC,*HOUSE]
        matrix_g=frame[mandatory].T
        matrix_g.insert(0,'gene',matrix_g.index)
        matrix_path=WORK/f'{cohort}_C1_matrix.tsv'
        tsv(matrix_path,matrix_g)
        cli=official(RESULTS/f'gate4_{cohort}_C1.log','--matrix',matrix_path,'--panel-genes',','.join(mandatory))
        finite=np.isfinite(frame[mandatory]).any(axis=0)
        for gene in frame:
            v=frame[gene]
            coverage.append({'cohort':cohort,'gene':gene,'finite_n':int(v.notna().sum()),'SD':v.std(),
                'mandatory':gene in mandatory})
        # X/Y controls keyed by recorded sex only. No pN or patient survival values are decoded here.
        sex = header.male.reindex(frame.index)
        bio_res = {}
        for g in ['XIST',*MS]:
            good = frame[g].notna()&sex.notna()
            pos=frame.loc[good & sex.eq(g!='XIST'),g]
            neg=frame.loc[good & sex.eq(g=='XIST'),g]
            if min(len(pos),len(neg))>=3 and frame[g].std()>1e-6:
                auc=stats.mannwhitneyu(pos,neg,alternative='greater').statistic/(len(pos)*len(neg))
                bio_res[g]={'expected_high_n':len(pos),'comparison_n':len(neg),'direction_AUC':float(auc)}
        inverted=[g for g,v in bio_res.items() if v['direction_AUC']<.40]
        c1_scales=frame[list(frozen)].std()
        sufficient=((c1_scales>1e-6).all() and finite.all() and bool(bio_res)
                    and any(k in bio_res and bio_res[k]['direction_AUC']>=.65 for k in MS)
                    and ('XIST' not in bio_res or bio_res['XIST']['direction_AUC']>=.60) and not inverted)
        value,ranks=external_score(frame,spec)
        frame['Frontier_Crosslink_RNA'] = value
        frame['signed_gene_Z_sensitivity'] = zscore(frame[CAF]) @ pd.Series(spec['signed_weights'])
        for g in ranks:
            frame[f'tie_rank_{g}']=ranks[g]
        frame=frame.join(header[['person_id','age','male']])
        score_path=WORK/f'{cohort}_precontact_scores.tsv'
        tsv(score_path,frame.reset_index())
        row={'cohort':cohort,'platform':platform,'assay_profiles':matrix.shape[1],'target_original_tumors':len(frame),
             'probes':len(matrix),'positive_controls':bio_res,'C1_pass':bool(cli==0 and sufficient),
             'C1_native_exit':cli,'C1_missing_constant':[g for g in mandatory if not frame[g].std()>1e-6],
             'core_score_n':int(value.notna().sum()),'frozen_score_sd':float(value.std()) if value.notna().any() else None,
             'frozen_score_unique':int(value.nunique()),'matrix_sha256':sha(src),'annotation_sha256':sha(ann_file),
             'scores_sha256':sha(score_path),'outcome_values_decoded':0}
        rows.append(row)
        print(cohort,row,flush=True)
    tsv(RESULTS/'gate4_C1_feature_coverage.tsv',coverage)
    tsv(RESULTS/'gate4_exact_probe_mapping.tsv',probes_rows)
    overlap=overlap_expression(full)
    dump(WORK/'gate4_precontact_receipt.json',{'timestamp':utc(),'score_spec_sha256':sha(SPEC),
          'cohorts':rows,'outcomes_decoded':0,'profile_overlap_84437_13861':overlap,
          'R_same_site_independent_pooling':False})

def release():
    spec=freeze()
    receipt = load(WORK/'gate4_precontact_receipt.json')
    if receipt['score_spec_sha256'] != SPEC_HASH or receipt['outcomes_decoded']!=0:
        raise RuntimeError('Precontact audit does not authorize outcome release')
    contact_path=WORK/'gate4_endpoint_contact_receipt.json'
    if contact_path.exists():
        contacts=load(contact_path)
        if contacts.get('state')=='COMPLETE':
            for saved in contacts['cohorts']:
                if sha(WORK/f"{saved['cohort']}_external_join.tsv")!=saved['join_sha256']:
                    raise RuntimeError('Existing endpoint join digest mismatch')
            print('Reused recorded complete outcome join',flush=True)
            return
        raise RuntimeError('Existing incomplete outcome contact receipt requires explicit checkpoint recovery')
    sc=load(SCOUT)
    admission=[r for r in receipt['cohorts'] if r['C1_pass']]
    for row in admission:
        cohort=row['cohort']
        p=WORK/f'{cohort}_precontact_scores.tsv'
        if sha(p)!=row['scores_sha256'] or sha(SOURCES[cohort])!=row['matrix_sha256']:
            raise RuntimeError('Precontact input changed before outcome release')
    details=[]
    dump(contact_path,{'state':'STARTED','release_utc':utc(),'source_freeze_sha256':SPEC_HASH,
                      'precontact_sha256':sha(WORK/'gate4_precontact_receipt.json'),
                      'admitted':[r['cohort'] for r in admission],'cohorts':[]})
    for row in admission:
        cohort=row['cohort']
        start=utc()
        journal=load(contact_path)
        journal['current_endpoint_source_opened_utc']=start
        journal['current_cohort']=cohort
        dump(contact_path,journal)
        header,_=identity(cohort,sc,outcomes=True)
        p=WORK/f'{cohort}_precontact_scores.tsv'
        scored=pd.read_csv(p,sep='\t',dtype={'person_id':str,'sample_id':str}).set_index('sample_id',verify_integrity=True)
        if list(scored.index)!=list(header.index):
            raise RuntimeError('Outcome header and scored sample set do not align exactly')
        if not (scored.person_id==header.person_id).all():
            raise RuntimeError('Clinical person crosswalk changed')
        scored['pT_source_raw']=header['T']
        scored['pN_source_raw']=header['N']
        scored['pT_source']=t_stage(header['T'])
        scored['pT_anatomical']=scored.pT_source.mask(header['T'].str.strip().str.upper().isin(['T2B','PT2B']),3)
        scored['pN_plus']=n_stage(header['N'])
        if cohort=='GSE62254':
            scored['Lauren']=header[ACRG_FIELDS[-1]].str.extract(r'^([123])(?:\.0)?$')[0]
        if cohort=='GSE84437':
            scored['original_subseries']=header.original_subseries
        pairs=scored.dropna(subset=['pT_source','pN_plus'])
        d=(len(pairs),int(pairs.pN_plus.eq(0).sum()),int(pairs.pN_plus.eq(1).sum()))
        if d!=LOCK_TUPLES[cohort]:
            print(f'{cohort} stage counts',scored.pT_source_raw.value_counts(dropna=False).to_dict(),
                  scored.pN_source_raw.value_counts(dropna=False).to_dict(),flush=True)
            raise RuntimeError(f'{cohort} source stage denominator {d} does not reproduce {LOCK_TUPLES[cohort]}')
        out=WORK/f'{cohort}_external_join.tsv'
        tsv(out,scored.reset_index())
        details.append({'cohort':cohort,'endpoint_extracted_utc':start,
             'n_decoded_pN_values':int(scored.pN_plus.notna().sum()),'n_joint_staged':len(pairs),
             'n_pN0':d[1],'n_pN_positive':d[2],'join_sha256':sha(out)})
        journal=load(contact_path)
        journal['cohorts']=details
        dump(contact_path,journal)
        print(cohort,d,flush=True)
    contacts=load(contact_path)
    contacts.update(state='COMPLETE',cohorts=details)
    dump(contact_path,contacts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['preflight','release'])
    globals()[p.parse_args().phase]()
