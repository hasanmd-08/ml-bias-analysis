"""Persist and verify the approved group-aware split. No training or EDA."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .data_loader import load_config, prepare_dataset, profile_keys, model_predictor_columns, sha256_of_file, resolve_root
from .splitter import PARTITIONS, OBJECTIVE_WEIGHTS, target_sizes, split_dataset, validate_partition_integrity, _group_digest

CSV_PATHS = {'train': 'data/processed/train.csv', 'validation': 'data/processed/validation.csv', 'protected_test': 'data/processed/test.csv'}
INDICES = 'artifacts/splits/split_indices.json'
SUMMARY = 'outputs/metrics/split_summary.json'
TOLERANCES = {'size': .5, 'target': 1., 'sex': 1., 'race': 1., 'sex_target': 2., 'race_target': 3.}
# Previously discussed low-support heuristic, not a statistical guarantee.
MIN_CLASS_SUPPORT = 10


def balance_report(frame, splits, config):
    """Report only aggregate split integrity statistics, not exploratory analysis."""
    validate_partition_integrity(frame, splits, config)
    target = config['target']['column']
    def stats(data):
        result = {'records': len(data), 'target': {str(k): int(v) for k,v in data[target].value_counts().items()}}
        for attr in ('sex', 'race'):
            result[attr] = {str(k): int(v) for k,v in data[attr].value_counts().items()}
            table = pd.crosstab(data[attr], data[target]).reindex(columns=[0,1], fill_value=0)
            result[attr+'_target'] = {str(k): {'0': int(v[0]), '1': int(v[1])} for k,v in table.iterrows()}
        return result
    overall = stats(frame)
    per = {}
    flags = []
    failures = []
    for name in PARTITIONS:
        part = stats(splits[name]); n = part['records']; total = len(frame)
        deviations = {'size': abs(100*n/total - 100*config['split']['proportions'][name])}
        for family in ('target','sex','race'):
            deviations[family] = max(abs(100*part[family].get(k,0)/n - 100*v/total) for k,v in overall[family].items())
        for attr in ('sex','race'):
            family = attr+'_target'; errors = []; supported_errors = []
            for group, base in overall[family].items():
                cell = part[family].get(group, {'0':0,'1':0})
                count = sum(cell.values())
                if min(cell.values()) < MIN_CLASS_SUPPORT:
                    flags.append({'partition':name,'attribute':attr,'group':group,'counts':cell})
                if min(cell.values()) == 0:
                    failures.append(f'{name}: {attr}/{group} lacks one target class')
                if count:
                    error = abs(100*cell['1']/count - 100*base['1']/sum(base.values()))
                    errors.append(error)
                    if attr == 'sex' or min(cell.values()) >= MIN_CLASS_SUPPORT:
                        supported_errors.append(error)
            deviations[family] = max(errors, default=0.)
            part[family+'_supported_max_deviation_pp'] = max(supported_errors, default=None)
        part['deviations_pp'] = deviations
        for family, error in deviations.items():
            checked = part['race_target_supported_max_deviation_pp'] if family == 'race_target' else error
            if checked is not None and checked > TOLERANCES[family] + 1e-10:
                failures.append(f'{name}: {family} deviation {checked:.6f} pp')
        per[name] = part
    return {'overall':overall,'partitions':per,'tolerances_pp':TOLERANCES,'minimum_class_support_heuristic':MIN_CLASS_SUPPORT,'low_support_flags':flags,'failures':failures,'passed':not failures}


def assignments(splits, config):
    predictors = model_predictor_columns(config)
    return {name: {'record_ids': sorted(splits[name]['record_id'].tolist()),
                   'profile_sha256': sorted({_group_digest(key, config['random_seed']) for key in profile_keys(splits[name], predictors)})}
            for name in PARTITIONS}


def read_partition(path, original):
    # Explicit dtypes; only blank fields denote missing values in these CSVs.
    return pd.read_csv(path, dtype=original.dtypes.to_dict(), keep_default_na=False, na_values=[''], encoding='utf-8')


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def fingerprint(path):
    return {'sha256':sha256_of_file(path),'bytes':path.stat().st_size}


def input_fingerprints(root, config):
    paths = [config['paths']['config'], config['paths']['data_manifest'], 'src/data_loader.py', 'src/splitter.py', 'src/split_persistence.py']
    return {p:fingerprint(root/p) for p in paths}


def persist(root, frame, config):
    paths = [*CSV_PATHS.values(), INDICES, SUMMARY]
    if any((root/p).exists() for p in paths):
        raise FileExistsError('Split artefact already exists. Use verify; never overwrite a frozen split.')
    inputs = input_fingerprints(root, config)
    splits = split_dataset(frame, config)
    indices = assignments(splits, config)
    repeated = split_dataset(frame.sample(frac=1, random_state=42), config)
    if indices != assignments(repeated, config):
        raise RuntimeError('Full-dataset assignment reproducibility failed.')
    del repeated
    balance = balance_report(frame, splits, config)
    if not balance['passed']:
        raise ValueError('Balance acceptance failed: '+str(balance['failures']))
    created = []
    with tempfile.TemporaryDirectory(prefix='split_staging_', dir=root) as temp:
        stage = Path(temp)
        for name, rel in CSV_PATHS.items():
            path = stage/rel; path.parent.mkdir(parents=True, exist_ok=True)
            splits[name].sort_values('record_id').to_csv(path,index=False,encoding='utf-8',lineterminator='\n',na_rep='')
        restored = {name:read_partition(stage/rel,frame) for name,rel in CSV_PATHS.items()}
        validate_partition_integrity(frame, restored, config)
        if assignments(restored,config) != indices:
            raise RuntimeError('CSV assignment mismatch.')
        dump(stage/INDICES, {'seed':config['random_seed'],'partitions':indices})
        summary = {'version':1,'status':'frozen','seed':config['random_seed'],'proportions':config['split']['proportions'],'objective_weights':OBJECTIVE_WEIGHTS,'target_sizes':dict(zip(PARTITIONS,map(int,target_sizes(len(frame))))),'inputs':inputs,'artefacts':{p:fingerprint(stage/p) for p in paths if p != SUMMARY},'balance':balance,'integrity':{'record_coverage':True,'profile_isolation':True,'csv_roundtrip':True,'repeatability_after_shuffle':True},'protected_test_policy':'Aggregate integrity and balance only until final evaluation.'}
        dump(stage/SUMMARY,summary)
        if input_fingerprints(root,config) != inputs:
            raise RuntimeError('Inputs changed during persistence.')
        try:
            for rel in paths:
                dest=root/rel; dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as out:
                    created.append(dest)
                    with (stage/rel).open('rb') as src:
                        shutil.copyfileobj(src,out)
            verify(root,frame,config)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return summary


def verify(root, frame, config):
    summary=json.loads((root/SUMMARY).read_text(encoding='utf-8'))
    if summary['status'] != 'frozen' or summary['inputs'] != input_fingerprints(root,config):
        raise ValueError('Frozen split inputs changed.')
    paths=[*CSV_PATHS.values(),INDICES]
    if summary['artefacts'] != {p:fingerprint(root/p) for p in paths}:
        raise ValueError('Frozen split artefact fingerprint mismatch.')
    restored={name:read_partition(root/rel,frame) for name,rel in CSV_PATHS.items()}
    validate_partition_integrity(frame,restored,config)
    indices=json.loads((root/INDICES).read_text(encoding='utf-8'))
    if indices != {'seed':config['random_seed'],'partitions':assignments(restored,config)}:
        raise ValueError('Frozen assignment mismatch.')
    balance=balance_report(frame,restored,config)
    if not balance['passed'] or balance != summary['balance']:
        raise ValueError('Frozen balance mismatch.')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['persist','verify'])
    args=parser.parse_args()
    root=resolve_root(); config=load_config(root); frame,_=prepare_dataset(config,root)
    result=(persist if args.command=='persist' else verify)(root,frame,config)
    print('Frozen split verification: PASSED')
    for name,part in result['balance']['partitions'].items():
        print(name,part['records'],'records; deviations (pp):', {k:round(v,6) for k,v in part['deviations_pp'].items()})
    print('Low-support flags:',result['balance']['low_support_flags'])
    print('Summary SHA256:',sha256_of_file(root/SUMMARY))
    print('Summary:',root/SUMMARY)


if __name__=='__main__':
    main()
