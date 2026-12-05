"""V2.1 candidate persistence. Never replaces the active frozen V1 files."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .data_loader import (load_config, prepare_dataset, profile_keys,
                          model_predictor_columns, resolve_root, sha256_of_file)
from . import split_persistence as base
from .splitter_v21 import (PARTITIONS, OBJECTIVE_WEIGHTS, BAND_NAMES,
                           group_size_bands, target_sizes, split_dataset,
                           validate_partition_integrity)

CSV_PATHS = base.CSV_PATHS
INDICES = base.INDICES
SUMMARY = base.SUMMARY
PATHS = (*CSV_PATHS.values(), INDICES)
TOLERANCES = {**base.TOLERANCES, 'profile_diversity': 2., 'group_size_band': 2.}


def balance_report(frame, splits, config):
    report = base.balance_report(frame, splits, config)
    predictors = model_predictor_columns(config)
    def stats(data):
        sizes = profile_keys(data, predictors).value_counts().to_numpy()
        counts = np.bincount(group_size_bands(sizes), minlength=len(BAND_NAMES))
        rows = np.bincount(group_size_bands(sizes), weights=sizes, minlength=len(BAND_NAMES))
        return {'distinct_profiles': len(sizes), 'excess_repetitions': len(data)-len(sizes),
                'profile_diversity_pct': 100*len(sizes)/len(data),
                'band_group_counts': dict(zip(BAND_NAMES, map(int, counts))),
                'band_group_pct': dict(zip(BAND_NAMES, map(float, 100*counts/len(sizes)))),
                'band_record_counts': dict(zip(BAND_NAMES, map(int, rows))),
                'band_record_pct': dict(zip(BAND_NAMES, map(float, 100*rows/len(data))))}
    overall = stats(frame)
    report['overall'].update(overall)
    for name in PARTITIONS:
        part = report['partitions'][name]
        part.update(stats(splits[name]))
        deviations = part['deviations_pp']
        deviations['profile_diversity'] = abs(part['profile_diversity_pct']-overall['profile_diversity_pct'])
        deviations['group_size_band'] = max(abs(part['band_group_pct'][b]-overall['band_group_pct'][b]) for b in BAND_NAMES)
        for family in ('profile_diversity', 'group_size_band'):
            if deviations[family] > TOLERANCES[family] + 1e-10:
                report['failures'].append(f'{name}: {family} deviation {deviations[family]:.6f} pp')
    if sum(p['distinct_profiles'] for p in report['partitions'].values()) != overall['distinct_profiles']:
        report['failures'].append('Distinct profile coverage mismatch')
    report['tolerances_pp'] = dict(TOLERANCES)
    report['passed'] = not report['failures']
    return report


def input_fingerprints(root, config):
    return {p: base.fingerprint(root/p) for p in (
        config['paths']['config'], config['paths']['data_manifest'],
        'src/data_loader.py', 'src/splitter.py', 'src/split_persistence.py',
        'src/splitter_v21.py', 'src/split_persistence_v21.py')}


def assignment_payload(splits, config):
    return {'algorithm_version': '2.1', 'seed': config['random_seed'],
            'partitions': base.assignments(splits, config)}


def assignment_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def metadata(frame, config):
    return {'version': 2, 'algorithm_version': '2.1', 'status': 'frozen',
            'seed': config['random_seed'], 'proportions': config['split']['proportions'],
            'objective_weights': OBJECTIVE_WEIGHTS,
            'target_sizes': dict(zip(PARTITIONS, map(int, target_sizes(len(frame))))),
            'group_size_bands': list(BAND_NAMES),
            'allocation_strategy': 'exact-size quotas with singleton reconciliation and running proportional targets',
            'protected_test_policy': 'Aggregate integrity and balance only until final evaluation.'}


def verify(root, storage, frame, config):
    summary = json.loads((storage/SUMMARY).read_text(encoding='utf-8'))
    if any(summary.get(k) != v for k,v in metadata(frame, config).items()):
        raise ValueError('Frozen split metadata mismatch.')
    if summary['inputs'] != input_fingerprints(root, config):
        raise ValueError('Frozen split inputs changed.')
    if summary['artefacts'] != {p:base.fingerprint(storage/p) for p in PATHS}:
        raise ValueError('Frozen split artefact fingerprint mismatch.')
    restored = {name:base.read_partition(storage/rel, frame) for name,rel in CSV_PATHS.items()}
    validate_partition_integrity(frame, restored, config)
    indices = json.loads((storage/INDICES).read_text(encoding='utf-8'))
    if indices != assignment_payload(restored, config) or summary['assignment_sha256'] != assignment_hash(indices):
        raise ValueError('Frozen assignment mismatch.')
    balance = balance_report(frame, restored, config)
    if not balance['passed'] or balance != summary['balance']:
        raise ValueError('Frozen balance mismatch.')
    if summary['integrity'] != {'record_coverage':True,'profile_isolation':True,'csv_roundtrip':True,'repeatability_after_shuffle':True}:
        raise ValueError('Frozen integrity metadata mismatch.')
    return summary


def persist(root, storage, frame, config):
    if storage.exists():
        raise FileExistsError('Candidate already exists; refusing overwrite.')
    inputs = input_fingerprints(root, config)
    splits = split_dataset(frame, config)
    indices = assignment_payload(splits, config)
    repeated = split_dataset(frame.sample(frac=1, random_state=42), config)
    if indices != assignment_payload(repeated, config):
        raise RuntimeError('Full-dataset assignment reproducibility failed.')
    del repeated
    balance = balance_report(frame, splits, config)
    if not balance['passed']:
        raise ValueError('Balance acceptance failed: '+str(balance['failures']))
    storage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='v21_staging_', dir=storage.parent) as temp:
        stage = Path(temp)/'candidate'
        for name,rel in CSV_PATHS.items():
            path = stage/rel
            path.parent.mkdir(parents=True, exist_ok=True)
            splits[name].sort_values('record_id').to_csv(path,index=False,encoding='utf-8',lineterminator='\n',na_rep='')
        base.dump(stage/INDICES, indices)
        summary = {**metadata(frame, config), 'inputs':inputs,
                   'artefacts':{p:base.fingerprint(stage/p) for p in PATHS},
                   'assignment_sha256':assignment_hash(indices), 'balance':balance,
                   'integrity':{'record_coverage':True,'profile_isolation':True,'csv_roundtrip':True,'repeatability_after_shuffle':True}}
        base.dump(stage/SUMMARY, summary)
        verify(root, stage, frame, config)
        if storage.exists():
            raise FileExistsError('Candidate appeared during staging; refusing overwrite.')
        stage.rename(storage)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['persist','verify'])
    args = parser.parse_args()
    root = resolve_root()
    storage = root.parent/'backups'/'ml-bias-analysis-split-v21-candidate'
    config = load_config(root)
    frame,_ = prepare_dataset(config, root)
    result = (persist if args.command == 'persist' else verify)(root, storage, frame, config)
    print('V2.1 candidate verification: PASSED')
    for name,part in result['balance']['partitions'].items():
        print(name,part['records'],'records;',part['distinct_profiles'],'profiles; deviations (pp):', {k:round(v,6) for k,v in part['deviations_pp'].items()})
    print('Low-support flags:',result['balance']['low_support_flags'])
    print('Assignment SHA256:',result['assignment_sha256'])
    print('Summary SHA256:',sha256_of_file(storage/SUMMARY))
    print('Candidate directory:',storage)


if __name__ == '__main__':
    main()
