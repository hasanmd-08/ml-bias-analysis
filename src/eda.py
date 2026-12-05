"""S04.4.5: descriptive EDA of the approved frozen V2.1 training CSV only.

CLI: python -m src.eda analyze | verify
No model fitting, raw-data loading, split generation, or held-out CSV access.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .data_loader import (METADATA_COLUMNS, load_config, model_predictor_columns,
                          profile_keys, resolve_root, validate_record_identifiers,
                          validate_schema, validate_numerical_fields,
                          validate_sensitive_attributes, validate_categorical_domains)

TRAIN = 'data/processed/train.csv'
SUMMARY = 'outputs/metrics/split_summary.json'
CONFIG = 'configs/config.json'
REPORT = 'outputs/metrics/eda_summary.json'
APPROVED_SUMMARY_SHA256 = 'dd4bb7480d74c170f9a4e2f30146488490eef9665bd3efc761bd351d45527164'
APPROVED_ASSIGNMENT_SHA256 = 'cfc6c9123969129697759538a5e7e236df545d729b2caf6fe66d4f7c3a81b94d'
EXPECTED_ROWS = 31259
EXPECTED_PROFILES = 25093
ATTRIBUTES = ('sex', 'race')
COMPARISONS = {'sex': ('Male', 'Female'), 'race': ('White', 'Black')}
BANDS = ('1', '2', '3-5', '6-10', '11+')
MISSING = '<Missing>'  # Display/contingency label only; not an imputation.
FIGURES = tuple('outputs/figures/eda_' + name + '.png' for name in (
    'missing_values', 'target_distribution', 'sensitive_distribution',
    'group_positive_rates', 'numerical_distributions', 'categorical_distributions',
    'numerical_target_relationships', 'categorical_target_associations',
    'proxy_associations', 'profile_repetition'))
OUTPUTS = (*FIGURES, REPORT)
FROZEN_INPUTS = (CONFIG, 'outputs/metrics/data_manifest.json', 'src/data_loader.py',
                 'src/splitter.py', 'src/split_persistence.py',
                 'src/splitter_v21.py', 'src/split_persistence_v21.py')
METHODOLOGY = {
    'sample': 'Frozen training observations only; unweighted observed sample.',
    'target': 'income=1 is the observed label >50K; not a predicted outcome.',
    'percentages': '0-100; rates and associations use 0-1 except signed correlations.',
    'numerical_target': 'Point-biserial correlation (Pearson correlation with binary label).',
    'categorical_association': 'Bias-corrected Cramer V; uncorrected Pearson chi-square statistic.',
    'numerical_sensitive': 'Correlation ratio eta (between-group sum of squares / total, square root).',
    'missingness': 'Explicit category for categorical association; pairwise complete numerical values.',
    'outliers': 'Strictly outside Q1-1.5*IQR or Q3+1.5*IQR; descriptive only.',
    'support': {'minimum_total': 30, 'minimum_positive': 10, 'minimum_negative': 10},
    'plot_top_categories': 10, 'dpi': 150,
    'interpretation': 'Descriptive associations and observed label disparities, not causal effects or model fairness.',
}


def fingerprint_bytes(data):
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def fingerprint(path):
    return fingerprint_bytes(Path(path).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_training(root=None):
    """Return (frame, config, fingerprints); no reads of raw or held-out datasets."""
    root = resolve_root(root)
    summary_data = (root / SUMMARY).read_bytes()
    summary_fp = fingerprint_bytes(summary_data)
    require(summary_fp['sha256'] == APPROVED_SUMMARY_SHA256, 'Frozen summary fingerprint mismatch.')
    summary = json.loads(summary_data)
    require(summary.get('algorithm_version') == '2.1' and summary.get('status') == 'frozen'
            and summary.get('assignment_sha256') == APPROVED_ASSIGNMENT_SHA256,
            'Unexpected frozen version or assignment fingerprint.')
    require(summary.get('balance', {}).get('passed') is True and summary.get('integrity') == {
        'record_coverage': True, 'profile_isolation': True, 'csv_roundtrip': True,
        'repeatability_after_shuffle': True}, 'Frozen split acceptance metadata invalid.')
    # Fixed allowlist: never read data paths supplied by metadata other than TRAIN.
    inputs = {rel: fingerprint(root / rel) for rel in FROZEN_INPUTS}
    require(inputs == summary.get('inputs'), 'Frozen input fingerprint mismatch.')
    config = load_config(root)
    require(config['target']['column'] == 'income', 'Unexpected target.')
    train_data = (root / TRAIN).read_bytes()
    train_fp = fingerprint_bytes(train_data)
    require(train_fp == summary['artefacts'][TRAIN], 'Training CSV fingerprint mismatch.')
    # Same missing-value convention and integer/string semantics as frozen persistence.
    numeric = config['schema']['numerical_columns']
    dtypes = {k: 'string' for k in config['schema']['columns'] if k not in numeric}
    dtypes.update({k: 'int64' for k in [*numeric, 'income', 'source_row_number']})
    dtypes.update({'record_id': 'object', 'source_file': 'object'})
    frame = pd.read_csv(io.BytesIO(train_data), dtype=dtypes, keep_default_na=False,
                        na_values=[''], encoding='utf-8')
    require(len(frame) == EXPECTED_ROWS == summary['target_sizes']['train'], 'Training record count mismatch.')
    require(list(frame.columns) == [*METADATA_COLUMNS, *config['schema']['columns']], 'Training schema mismatch.')
    require(frame['income'].isin([0, 1]).all(), 'Invalid binary target.')
    frame['income'] = frame['income'].astype('int8')
    validate_schema(frame, config)
    validate_numerical_fields(frame, config)
    validate_sensitive_attributes(frame, config)
    validate_categorical_domains(frame, config)
    validate_record_identifiers(frame, allowed_sources=('adult.data', 'adult.test'))
    require(summary['balance']['partitions']['train']['distinct_profiles'] == EXPECTED_PROFILES,
            'Frozen training profile metadata mismatch.')
    inputs.update({TRAIN: train_fp, SUMMARY: summary_fp, 'src/eda.py': fingerprint(root / 'src/eda.py')})
    return frame, config, inputs


def pct(n, d):
    return float(100 * n / d) if d else None


def finite(value):
    return float(value) if np.isfinite(value) else None


def categories(series):
    return series.astype('string').fillna(MISSING)


def label_stats(y):
    n = len(y)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    require(pos + neg == n, 'Binary target required.')
    return {'records': n, 'negative': neg, 'positive': pos,
            'positive_rate': pos / n if n else None,
            'low_support': n < 30 or pos < 10 or neg < 10}


def group_stats(frame, column):
    return {str(name): {**label_stats(g['income']), 'representation_pct': pct(len(g), len(frame))}
            for name, g in frame.groupby(categories(frame[column]), sort=True)}


def missing_report(frame):
    counts = {c: int(frame[c].isna().sum()) for c in frame}
    mask = frame.isna()
    patterns = mask.apply(lambda row: '|'.join(row.index[row]) or '<Complete>', axis=1).value_counts()
    group_missing = {}
    for c, count in counts.items():
        if count:
            group_missing[c] = {a: {str(k): {'records': len(g), 'missing': int(g[c].isna().sum()),
                                           'missing_pct': pct(int(g[c].isna().sum()), len(g))}
                                    for k, g in frame.groupby(a, sort=True)} for a in ATTRIBUTES}
    return {'columns': {c: {'count': n, 'pct': pct(n, len(frame))} for c, n in counts.items()},
            'records_with_missing': int(mask.any(axis=1).sum()),
            'records_with_missing_pct': pct(int(mask.any(axis=1).sum()), len(frame)),
            'patterns': {str(k): int(v) for k,v in sorted(patterns.items())}, 'by_sensitive_group': group_missing}


def observed_disparities(groups):
    output = {}
    for attr, (ref, comp) in COMPARISONS.items():
        r, c = groups[attr].get(ref), groups[attr].get(comp)
        rr, cr = (r or {}).get('positive_rate'), (c or {}).get('positive_rate')
        defined = rr is not None and cr is not None
        output[attr] = {'reference': ref, 'comparison': comp, 'reference_rate': rr, 'comparison_rate': cr,
                        'signed_difference': cr - rr if defined else None,
                        'ratio': cr / rr if defined and rr != 0 else None,
                        'ratio_status': 'defined' if defined and rr != 0 else ('zero_reference_rate' if defined else 'absent_group'),
                        'low_support': not defined or r['low_support'] or c['low_support']}
    return output


def numerical_stats(series):
    x = series.dropna().astype(float)
    n = len(x)
    zero = int((x == 0).sum())
    out = {'records': len(series), 'valid': n, 'missing': len(series)-n,
           'zero_count': zero, 'zero_pct': pct(zero, n)}
    names = ('mean', 'median', 'std', 'min', 'max', 'p01', 'q1', 'q3', 'p99', 'iqr', 'skewness', 'lower_fence', 'upper_fence')
    if not n:
        return {**out, **dict.fromkeys(names), 'outlier_count': None, 'outlier_pct': None, 'iqr_status': 'no_values'}
    q01,q1,q3,q99 = map(float, x.quantile([.01,.25,.75,.99]))
    iqr = q3-q1
    lower,upper = q1-1.5*iqr,q3+1.5*iqr
    flags = int(((x < lower)|(x > upper)).sum())
    return {**out, 'mean': float(x.mean()), 'median': float(x.median()), 'std': finite(x.std(ddof=1)),
            'min': float(x.min()), 'max': float(x.max()), 'p01': q01, 'q1': q1, 'q3': q3, 'p99': q99,
            'iqr': iqr, 'skewness': finite(x.skew()) if n >= 3 and x.nunique() > 1 else None,
            'lower_fence': lower, 'upper_fence': upper, 'outlier_count': flags, 'outlier_pct': pct(flags,n),
            'iqr_status': 'degenerate_zero_iqr' if iqr == 0 else 'defined'}


def association(method, n, value=None, status='defined', **extra):
    return {'method': method, 'effective_n': int(n), 'value': value, 'status': status, **extra}


def point_biserial(x, y):
    mask = x.notna() & y.notna()
    a,b = x[mask].astype(float), y[mask].astype(float)
    method = 'point_biserial'
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return association(method, len(a), status='insufficient_variation')
    require(b.isin([0,1]).all(), 'Point-biserial target must be binary.')
    return association(method,len(a), float(np.clip(np.corrcoef(a,b)[0,1],-1,1)))


def cramers_v(x, y):
    table = pd.crosstab(categories(x), categories(y))
    n = int(table.to_numpy().sum()); r,k = table.shape
    method = 'bias_corrected_cramers_v'
    if n <= 1 or min(r,k) < 2:
        return association(method,n,status='insufficient_variation',table_shape=[r,k])
    chi,_,_,expected = chi2_contingency(table, correction=False)
    phi = max(0., chi/n - (k-1)*(r-1)/(n-1))
    denom = min(r-1-(r-1)**2/(n-1), k-1-(k-1)**2/(n-1))
    extra = {'table_shape':[r,k], 'expected_below_5':int((expected<5).sum()), 'cells':int(r*k)}
    if denom <= 0:
        return association(method,n,status='degenerate_corrected_dimension',**extra)
    return association(method,n,float(np.clip(np.sqrt(phi/denom),0,1)),**extra)


def correlation_ratio(x, groups):
    mask = x.notna() & groups.notna()
    a,b = x[mask].astype(float), groups[mask]
    method = 'correlation_ratio_eta'
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return association(method,len(a),status='insufficient_variation')
    mean = a.mean(); total = ((a-mean)**2).sum()
    stats = a.groupby(b,sort=True).agg(['size','mean'])
    between = (stats['size']*(stats['mean']-mean)**2).sum()
    return association(method,len(a),float(np.sqrt(np.clip(between/total,0,1))))


def profile_report(frame, predictors):
    keys = profile_keys(frame,predictors)
    sizes = keys.value_counts()
    n = len(frame); distinct = len(sizes)
    labels = frame['income'].groupby(keys,sort=False).nunique()
    conflict = labels[labels > 1].index
    values = sizes.to_numpy()
    masks = (values==1,values==2,(values>=3)&(values<=5),(values>=6)&(values<=10),values>=11)
    bands = {b: {'groups':int(m.sum()), 'records':int(values[m].sum()),
                 'group_pct':pct(int(m.sum()),distinct),'record_pct':pct(int(values[m].sum()),n)}
             for b,m in zip(BANDS,masks)}
    return {'records':n,'distinct_profiles':distinct,'singleton_profiles':int((sizes==1).sum()),
            'repeated_profiles':int((sizes>1).sum()),'excess_repetitions':n-distinct,
            'records_in_repeated_profiles':int(sizes[sizes>1].sum()),'profile_diversity_pct':pct(distinct,n),
            'max_group_size':int(sizes.max()) if distinct else 0,'bands':bands,
            'conflicting_label_groups':len(conflict),'records_in_conflicting_groups':int(keys.isin(conflict).sum())}


def analyze_frame(frame, config):
    """Pure descriptive calculations; input is not mutated. Synthetic frames supported."""
    require(len(frame)>0, 'Empty analysis frame.')
    predictors = model_predictor_columns(config)
    numeric = [c for c in predictors if c in config['schema']['numerical_columns']]
    categorical = [c for c in predictors if c not in numeric]
    target = label_stats(frame['income'])
    target.update({'negative_pct':pct(target['negative'],len(frame)), 'positive_pct':pct(target['positive'],len(frame)),
                   'imbalance_ratio': max(target['positive'],target['negative']) / min(target['positive'],target['negative']) if min(target['positive'],target['negative']) else None})
    groups = {a:group_stats(frame,a) for a in ATTRIBUTES}
    nums = {c:numerical_stats(frame[c]) for c in numeric}
    for c in numeric:
        if c in ('capital-gain','capital-loss'):
            nums[c]['nonzero_summary'] = numerical_stats(frame[c][frame[c].notna() & frame[c].ne(0)])
    cats = {c:{'observed_nonmissing_cardinality':int(frame[c].nunique()),'categories':group_stats(frame,c),
               'missing_count':int(frame[c].isna().sum())} for c in categorical}
    target_assoc = {c:{**point_biserial(frame[c],frame['income']),
                       'class_conditional':{str(y):numerical_stats(frame.loc[frame['income']==y,c]) for y in (0,1)}} for c in numeric}
    target_assoc.update({c:cramers_v(frame[c],frame['income']) for c in categorical})
    proxy = {c:{a:(correlation_ratio if c in numeric else cramers_v)(frame[c],frame[a]) for a in ATTRIBUTES} for c in predictors}
    repetition = profile_report(frame,predictors)
    missing = missing_report(frame)
    warnings = [{'type':'low_support','attribute':a,'group':k} for a,gs in groups.items() for k,v in gs.items() if v['low_support']]
    warnings += [{'type':'low_category_support','feature':c,'category':k} for c,v in cats.items() for k,g in v['categories'].items() if g['low_support']]
    warnings += [{'type':'degenerate_iqr','feature':c} for c,v in nums.items() if v['iqr_status']=='degenerate_zero_iqr']
    for c,v in target_assoc.items():
        if v['status']!='defined' or v.get('expected_below_5',0):
            warnings.append({'type':'association_caution','feature':c,'with':'income','status':v['status'],'expected_below_5':v.get('expected_below_5',0)})
    for c,vs in proxy.items():
        for a,v in vs.items():
            if v['status']!='defined' or v.get('expected_below_5',0):
                warnings.append({'type':'association_caution','feature':c,'with':a,'status':v['status'],'expected_below_5':v.get('expected_below_5',0)})
    roles = {c:('numerical_predictor' if c in numeric else 'categorical_predictor' if c in categorical else
                'sensitive_attribute' if c in ATTRIBUTES else 'target' if c=='income' else
                'provenance' if c in METADATA_COLUMNS else 'excluded_predictor') for c in frame}
    result = {'dataset_structure':{'records':len(frame),'columns':len(frame.columns),'fields':{
                  c:{'dtype':str(frame[c].dtype),'role':roles[c]} for c in frame},'unique_record_ids':int(frame['record_id'].nunique()),
                  'model_predictors':predictors},
              'missing_values':missing,'target_distribution':target,'sensitive_distributions':groups,
              'observed_label_disparities':observed_disparities(groups),'numerical_distributions':nums,
              'categorical_distributions':cats,'feature_target_associations':target_assoc,'proxy_associations':proxy,
              'profile_repetition':repetition,'warnings':warnings}
    validate_report_counts(result)
    return result


def validate_report_counts(r):
    n = r['dataset_structure']['records']; t = r['target_distribution']; p = r['profile_repetition']; m = r['missing_values']
    require(t['negative']+t['positive']==n,'Target counts do not reconcile.')
    require(sum(m['patterns'].values())==n,'Missing pattern counts do not reconcile.')
    require(p['distinct_profiles']+p['excess_repetitions']==n and p['singleton_profiles']+p['repeated_profiles']==p['distinct_profiles'], 'Profile counts do not reconcile.')
    require(sum(v['groups'] for v in p['bands'].values())==p['distinct_profiles'] and sum(v['records'] for v in p['bands'].values())==n,'Profile bands do not reconcile.')
    groups = list(r['sensitive_distributions'].values()) + [v['categories'] for v in r['categorical_distributions'].values()]
    for g in groups:
        require(sum(v['records'] for v in g.values())==n and sum(v['positive'] for v in g.values())==t['positive'] and sum(v['negative'] for v in g.values())==t['negative'],'Category counts do not reconcile.')
    # Reject nonstandard JSON values, including nonfinite statistics.
    json.dumps(r,allow_nan=False)


# Plot routines consume only training data and its aggregate report.
COLOR = '#176b87'
ACCENT = '#d97706'


def _bars(ax, labels, values, xlabel, color=COLOR):
    labels = list(labels); values = list(values)
    positions = np.arange(len(labels))
    ax.barh(positions,[0 if v is None else v for v in values],color=color)
    ax.set_yticks(positions,labels=labels); ax.invert_yaxis(); ax.set_xlabel(xlabel)
    for i,v in enumerate(values):
        if v is None:
            ax.text(0,i,'Undefined',va='center',fontsize=8)
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)


def generate_figures(frame, report, storage):
    """Write ten PNGs to a caller-owned staging directory; always close figures."""
    storage = Path(storage)
    nums = report['numerical_distributions']; cats = report['categorical_distributions']
    groups = report['sensitive_distributions']; target = report['target_distribution']
    assoc = report['feature_target_associations']; profiles = report['profile_repetition']
    def save(fig, i, title):
        try:
            fig.suptitle(title+' | Training only',fontsize=13,fontweight='bold')
            fig.tight_layout(rect=(0,0,1,.95))
            path=storage/FIGURES[i]; path.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(path,dpi=150,facecolor='white')
        finally:
            plt.close(fig)
    # Close only figures created by this function, even when a plotting call fails.
    before=set(plt.get_fignums())
    try:
        fig,ax=plt.subplots(figsize=(9,5)); missing=report['missing_values']['columns']
        _bars(ax,missing,[v['pct'] for v in missing.values()],'Missing observations (%)'); save(fig,0,'Missing values by field')
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(['<=50K','>50K'],[target['negative'],target['positive']],color=[COLOR,ACCENT]); ax.set_ylabel('Observations'); save(fig,1,'Observed income labels')
        for idx,field,title,unit in [(2,'representation_pct','Demographic representation','Observations (%)'),(3,'positive_rate','Observed positive-label rates','Positive-label rate (%)')]:
            fig,axes=plt.subplots(1,2,figsize=(12,5))
            for ax,(a,gs) in zip(axes,groups.items()):
                labels=[f"{k} (n={v['records']})"+(' *' if v['low_support'] else '') for k,v in gs.items()]
                vals=[v[field]*(100 if field=='positive_rate' else 1) for v in gs.values()]
                _bars(ax,labels,vals,unit); ax.set_title(a); ax.set_xlim(0,100)
            fig.text(.01,.01,'* Low-support heuristic; descriptive only.',fontsize=8); save(fig,idx,title)
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for ax,c in zip(axes.flat,nums):
            x=frame[c].dropna(); ax.hist(x,bins=30,color=COLOR); ax.set_title(c); ax.set_xlabel(c); ax.set_ylabel('Observations')
            if len(x): ax.axvline(x.median(),color=ACCENT,linestyle='--',label='Median'); ax.legend(fontsize=8)
        save(fig,4,'Numerical predictor distributions')
        fig,axes=plt.subplots(3,2,figsize=(13,12))
        for ax,(c,v) in zip(axes.flat,cats.items()):
            top=sorted(v['categories'].items(),key=lambda item:(-item[1]['records'],item[0]))[:10]
            _bars(ax,[k for k,_ in top],[g['representation_pct'] for _,g in top],'Observations (%)'); ax.set_title(c+' (up to 10 categories)')
        save(fig,5,'Categorical predictor distributions')
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for ax,c in zip(axes.flat,nums):
            xs=[frame.loc[frame['income']==y,c].dropna().to_numpy() for y in (0,1)]
            if all(len(x) for x in xs): ax.boxplot(xs,showfliers=False)
            else: ax.text(.5,.5,'Class unavailable',ha='center',transform=ax.transAxes)
            ax.set_xticks([1,2],labels=['<=50K','>50K']); ax.set_ylabel(c); ax.set_title(c+' (fliers hidden in plot)')
        save(fig,6,'Numerical predictors by observed label')
        fig,ax=plt.subplots(figsize=(8,5)); _bars(ax,cats,[assoc[c]['value'] for c in cats],"Bias-corrected Cramer's V"); ax.set_xlim(0,1); save(fig,7,'Categorical predictor–label association')
        fig,ax=plt.subplots(figsize=(7,7)); names=list(report['proxy_associations']); values=np.array([[report['proxy_associations'][c][a]['value'] if report['proxy_associations'][c][a]['value'] is not None else np.nan for a in ATTRIBUTES] for c in names]); im=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=1,cmap='Blues',aspect='auto'); ax.set_xticks([0,1],labels=ATTRIBUTES); ax.set_yticks(range(len(names)),labels=names)
        for i,c in enumerate(names):
            for j,a in enumerate(ATTRIBUTES):
                v=values[i,j]; ax.text(j,i,'N/A' if np.isnan(v) else f'{v:.3f}',ha='center',va='center',color='white' if v>.55 else 'black',fontsize=9)
        ax.set_xlabel('Sensitive attribute (eta for numerical; V for categorical)'); fig.colorbar(im,ax=ax,label='Descriptive association'); save(fig,8,'Potential proxy association diagnostics')
        fig,ax=plt.subplots(figsize=(8,5)); x=np.arange(len(BANDS)); ax.bar(x-.18,[profiles['bands'][b]['group_pct'] for b in BANDS],width=.36,label='Group share',color=COLOR); ax.bar(x+.18,[profiles['bands'][b]['record_pct'] for b in BANDS],width=.36,label='Record share',color=ACCENT); ax.set_xticks(x,labels=BANDS); ax.set_xlabel('Predictor-profile group size'); ax.set_ylabel('Share (%)'); ax.legend(); save(fig,9,'Predictor-profile repetition')
    finally:
        for number in set(plt.get_fignums())-before: plt.close(number)


def build_report(frame, config, inputs):
    stats = analyze_frame(frame, config)
    require(stats['profile_repetition']['distinct_profiles']==EXPECTED_PROFILES and
            stats['profile_repetition']['excess_repetitions']==EXPECTED_ROWS-EXPECTED_PROFILES,
            'Frozen training profile totals mismatch.')
    return {'metadata':{'stage':'S04.4.5','task':'MIN-TASK-004','partition':'train','algorithm_version':'2.1','report_version':1},
            'input_fingerprints':inputs, 'methodology':METHODOLOGY, **stats,
            'validation':{'training_fingerprints_verified':True,'count_reconciliation':True,'profile_totals_verified':True}}


def write_report(path, report):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def verify_outputs(root=None, storage=None):
    """Recompute statistics from verified training input; check saved PNG bytes."""
    root=resolve_root(root); storage=Path(storage) if storage is not None else root
    frame,config,inputs=load_training(root)
    expected=build_report(frame,config,inputs)
    actual=json.loads((storage/REPORT).read_text(encoding='utf-8'))
    manifest=actual.pop('figure_manifest',None)
    require(actual==expected,'EDA report statistics or metadata mismatch.')
    require(manifest=={rel:fingerprint(storage/rel) for rel in FIGURES},'EDA figure fingerprint mismatch.')
    for rel in FIGURES:
        with (storage/rel).open('rb') as f:
            require(f.read(8)==b'\x89PNG\r\n\x1a\n','Invalid PNG header: '+rel)
    return {**actual,'figure_manifest':manifest}


def run_analysis(root=None):
    """Stage and verify outputs before exclusive publication; never overwrite."""
    root=resolve_root(root)
    if any((root/rel).exists() for rel in OUTPUTS):
        raise FileExistsError('EDA output already exists; refusing overwrite. Use verify.')
    frame,config,inputs=load_training(root)
    report=build_report(frame,config,inputs)
    created=[]
    with tempfile.TemporaryDirectory(prefix='eda_stage_',dir=root) as temp:
        stage=Path(temp)
        generate_figures(frame,report,stage)
        report['figure_manifest']={rel:fingerprint(stage/rel) for rel in FIGURES}
        write_report(stage/REPORT,report)
        # Release the original frame before independent statistical recomputation.
        del frame
        verify_outputs(root,stage)
        try:
            for rel in OUTPUTS:
                dest=root/rel; dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as out:
                    created.append(dest)
                    with (stage/rel).open('rb') as src: shutil.copyfileobj(src,out)
            verify_outputs(root)
        except BaseException:
            for path in created: path.unlink(missing_ok=True)
            raise
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['analyze','verify'])
    args=parser.parse_args(); root=resolve_root()
    result=(run_analysis if args.command=='analyze' else verify_outputs)(root)
    print('Training-only EDA verification: PASSED')
    print('Records:',result['dataset_structure']['records'])
    print('Columns:',result['dataset_structure']['columns'])
    print('Distinct profiles:',result['profile_repetition']['distinct_profiles'])
    print('Excess repetitions:',result['profile_repetition']['excess_repetitions'])
    print('Figures:',len(result['figure_manifest']))
    print('Report SHA256:',fingerprint(root/REPORT)['sha256'])
    print('Report:',root/REPORT)


if __name__=='__main__':
    main()
