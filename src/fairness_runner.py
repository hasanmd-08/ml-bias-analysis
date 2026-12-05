"""Authenticate validation-only baseline inference and publish aggregate fairness evidence."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import baseline_model as model, baseline_runner as baseline, eda, fairness
from . import preprocessing as pp, preprocessing_runner as prep
from .data_loader import (
    METADATA_COLUMNS, load_config, model_predictor_columns, profile_keys, resolve_root,
    validate_categorical_domains, validate_numerical_fields, validate_record_identifiers,
    validate_schema, validate_sensitive_attributes,
)

CHECKPOINT = 'd6e9da3dd65c17495c5451e9ceb4b21f589ce055'
SUMMARY_ID = {'bytes': 12348, 'sha256': prep.SUMMARY_SHA256}
VALIDATION_ID = baseline.VALIDATION_ID.copy()
BASELINE_IDS = {
    baseline.ARTEFACT: {'bytes': 1647, 'sha256': '7eae8ef96620b88f90a9d0bd8ec8ee90bf4cff36555f42ed6fe88f2526f44dbd'},
    baseline.REPORT: {'bytes': 27953, 'sha256': '3bac6c725dce45bbd25d32b0a2931d8ed94b9b0d9c60de17ee8b9cd0a9dcb3e0'},
    prep.ARTEFACT: baseline.PREPROCESSOR_ID.copy(),
    prep.REPORT: baseline.PREPROCESSING_REPORT_ID.copy(),
}
PRODUCTION_COUNTS = {'0': 5943, '1': 1872}
PRODUCTION_METRICS = {
    'accuracy': 0.8464491362763915, 'balanced_accuracy': 0.7552332090759653, 'precision': 0.724,
    'recall': 0.5801282051282052, 'specificity': 0.9303382130237254, 'f1': 0.6441281138790036,
    'roc_auc': 0.9016359205184294, 'average_precision': 0.759260580198894,
    'log_loss': 0.3249495099591848, 'majority_class_accuracy': 0.7604606525911708,
}
REPORT = 'outputs/metrics/baseline_fairness_summary.json'
FIGURES = tuple(f'outputs/figures/baseline_fairness_{name}.png'
                for name in ('sex_outcomes', 'race_outcomes', 'group_errors', 'intersectional'))
PLOT_SEMANTICS = (
    'Actual positive and predicted positive rates by sex, with group support.',
    'Actual positive and predicted positive rates by race, with group support.',
    'TPR and FPR by sex and race with actual-class denominators and undefined markers.',
    'Sex by race selection rates, with unobserved cells distinguished from zero.',
)
OUTPUTS = (*FIGURES, REPORT)
SUPPORT_POLICY = {
    'thresholds': fairness.SUPPORT,
    'undefined': 'Null with a mathematical or group-coverage reason.',
    'low_support': 'Defined low-support groups remain in aggregates and are flagged.',
    'directional': 'Comparison minus reference; directional ratio is comparison divided by reference.',
    'multigroup': 'Full-scope between-group extrema; equalized odds uses worst case.',
    'interpretation': 'Descriptive evaluation on the development validation partition.',
}


def _strict_json(data):
    def reject(text):
        raise ValueError(f'Invalid JSON constant: {text}.')

    def unique(pairs):
        result = dict(pairs)
        eda.require(len(result) == len(pairs), 'Duplicate JSON key.')
        return result

    def finite_float(text):
        value = float(text)
        return value if math.isfinite(value) else reject(text)

    return json.loads(data.decode('utf-8'), object_pairs_hook=unique, parse_constant=reject, parse_float=finite_float)


def _checked_bytes(root, path, expected):
    data = (root / path).read_bytes()
    eda.require(eda.fingerprint_bytes(data) == expected, f'Fingerprint mismatch: {path}.')
    return data


def _checkout():
    head = prep._git_identity()['source_checkout_head']
    return {'accepted_checkpoint': CHECKPOINT, 'source_checkout_head': head, 'head_verified': head == CHECKPOINT}


def _authenticate(root, synthetic):
    split = _strict_json(_checked_bytes(root, eda.SUMMARY, SUMMARY_ID))
    br = _strict_json(_checked_bytes(root, baseline.REPORT, BASELINE_IDS[baseline.REPORT]))
    pr = _strict_json(_checked_bytes(root, prep.REPORT, BASELINE_IDS[prep.REPORT]))
    path = baseline.VALIDATION
    eda.require((split['algorithm_version'], split['status'], split['assignment_sha256']) ==
                ('2.1', 'frozen', prep.ASSIGNMENT_SHA256)
                and split['artefacts'][path] == VALIDATION_ID == br['input_fingerprints']['files'][path]
                == br['input_fingerprints']['declared_references']['validation']
                and br['input_fingerprints']['declared_references']['split_summary_sha256'] == SUMMARY_ID['sha256']
                and br['input_fingerprints']['assignment_sha256'] == prep.ASSIGNMENT_SHA256
                and br['input_fingerprints']['assignment_file_rehashed'] is False
                and pr['metadata']['assignment_sha256'] == prep.ASSIGNMENT_SHA256
                and pr['input_fingerprints'] == {k: v for k, v in br['input_fingerprints']['files'].items() if k != path}
                and pr['input_fingerprints'][eda.SUMMARY] == SUMMARY_ID
                and pr['input_fingerprints'][eda.TRAIN] == split['artefacts'][eda.TRAIN],
                'Frozen validation declaration or report provenance mismatch.')
    eda.require(br['metadata']['execution_mode'] == pr['metadata']['execution_mode'] ==
                ('synthetic' if synthetic else 'production') and br['metadata']['phase'] == ('B01' if synthetic else 'B02')
                and pr['metadata']['partition'] == 'train', 'Invalid upstream execution identity.')
    eda.require(br['validation']['reference'] == baseline._validation_reference()
                and split['target_sizes']['validation'] == baseline.VALIDATION_ROWS
                and split['balance']['partitions']['validation']['distinct_profiles'] == baseline.VALIDATION_PROFILES
                and split['inputs'][eda.CONFIG] == pr['input_fingerprints'][eda.CONFIG],
                'Invalid validation population declaration.')
    overlap = {k: br['validation']['observed'][k] for k in ('record_id_overlap', 'profile_overlap')}
    eda.require(overlap == {'record_id_overlap': 0, 'profile_overlap': 0}
                and br['verification']['partition_disjoint'] is True, 'Missing accepted disjointness evidence.')
    expected = br['evaluation']['validation']
    if not synthetic:
        eda.require(expected['observations'] == 7815 and expected['actual_counts'] == PRODUCTION_COUNTS
                    and expected['predicted_counts'] == {'0': 6315, '1': 1500}
                    and expected['label_order'] == [0, 1] and expected['confusion_matrix'] == [[5529, 414], [786, 1086]]
                    and expected['metrics'] == {k: fairness.metric(v) for k, v in PRODUCTION_METRICS.items()},
                    'Accepted production predictive reference mismatch.')
    config_identity = split['inputs'][eda.CONFIG]
    _checked_bytes(root, eda.CONFIG, config_identity)
    return br, pr, load_config(root), config_identity, overlap


def load_validation(root, *, synthetic=False):
    """Authenticate the upstream reports and parse only the verified validation byte buffer."""
    root = resolve_root(root)
    eda.require(not synthetic or root.resolve() != resolve_root().resolve(), 'Synthetic fairness requires a separate root.')
    br, pr, config, config_identity, overlap = _authenticate(root, synthetic)
    path = baseline.VALIDATION
    data = _checked_bytes(root, path, VALIDATION_ID)
    numeric = config['schema']['numerical_columns']
    dtypes = {k: 'string' for k in config['schema']['columns'] if k not in numeric}
    dtypes.update(dict.fromkeys([*numeric, 'income', 'source_row_number'], 'int64'))
    dtypes.update({'record_id': 'object', 'source_file': 'object'})
    frame = pd.read_csv(io.BytesIO(data), dtype=dtypes, keep_default_na=False, na_values=[''], encoding='utf-8')
    eda.require(list(frame) == [*METADATA_COLUMNS, *config['schema']['columns']], 'Validation schema mismatch.')
    eda.require(frame['income'].isin([0, 1]).all(), 'Validation binary target mismatch.')
    frame['income'] = frame['income'].astype('int8')
    validate_schema(frame, config)
    validate_numerical_fields(frame, config)
    validate_categorical_domains(frame, config)
    validate_sensitive_attributes(frame, config)
    validate_record_identifiers(frame, allowed_sources=('adult.data', 'adult.test'))
    eda.require(synthetic or set(frame['sex']) == set(fairness.DOMAINS['sex']),
                'Production sex group coverage mismatch.')
    eda.require(set(model_predictor_columns(config)) == set(prep.PREDICTORS), 'Validation predictor contract mismatch.')
    observed = {'rows': len(frame), 'fields': len(frame.columns), 'predictors': len(prep.PREDICTORS),
                'unique_record_ids': int(frame['record_id'].nunique()),
                'distinct_profiles': int(profile_keys(frame, prep.PREDICTORS).nunique()),
                'actual_counts': {str(y): int(frame['income'].eq(y).sum()) for y in (0, 1)}}
    expected = {k: v for k, v in br['validation']['observed'].items() if k not in overlap}
    eda.require(observed == expected | {'fields': 18, 'predictors': 10}
                and observed['actual_counts'] == br['evaluation']['validation']['actual_counts']
                and (observed['rows'], observed['unique_record_ids'], observed['distinct_profiles']) ==
                (baseline.VALIDATION_ROWS, baseline.VALIDATION_ROWS, baseline.VALIDATION_PROFILES),
                'Validation record or profile reconciliation failed.')
    return frame, br, pr, overlap, observed, {
        'files': {eda.SUMMARY: SUMMARY_ID.copy(), eda.CONFIG: config_identity, **BASELINE_IDS,
                  path: eda.fingerprint_bytes(data)},
        'validation_declaration': VALIDATION_ID.copy(), 'assignment_declaration': prep.ASSIGNMENT_SHA256,
        'assignment_file_rehashed': False, 'record_access_scope': [path],
    }


def _classifier_state(fitted, names):
    model.validate_model(fitted, len(names))
    return ({'coefficients': dict(zip(names, fitted.coef_[0].tolist())),
             'intercept': fitted.intercept_.tolist(), 'classes': fitted.classes_.tolist(),
             'feature_count': int(fitted.n_features_in_)}, fitted.get_params(), fitted.n_iter_.tolist())


def _load_estimators(root, br, pr, synthetic):
    for path, report in ((prep.ARTEFACT, pr), (baseline.ARTEFACT, br)):
        entry = report['artefact']
        identity = BASELINE_IDS[path]
        eda.require(entry['path'] == path and {k: entry[k] for k in identity} == identity,
                    f'Untrusted upstream artefact declaration: {path}.')
        _checked_bytes(root, path, identity)
    eda.require(br['preprocessing']['artefacts'] == {p: BASELINE_IDS[p] for p in (prep.ARTEFACT, prep.REPORT)},
                'Accepted preprocessor identity mismatch.')
    processor = pp.load_trusted_preprocessor(root / prep.ARTEFACT)
    names, learned = pp.feature_names(processor), prep._fitted_parameters(processor)
    eda.require(list(names) == pr['features']['ordered_names'] == br['preprocessing']['ordered_features']
                and learned == pr['learned'] == br['preprocessing']['learned']
                and pr['features']['observed_widths'] == br['preprocessing']['feature_widths'] == prep.EXPECTED_WIDTHS
                and (synthetic or len(names) == 99), 'Preprocessor feature or learned-state mismatch.')
    fitted = model.load_trusted_model(root / baseline.ARTEFACT, len(names))
    state = _classifier_state(fitted, names)
    eda.require(state == (br['learned_parameters'], br['model_contract']['parameters'], br['training']['iterations'])
                and (synthetic or state[2] == [64]), 'Classifier learned-state mismatch.')
    return processor, fitted, names, learned, state


def _reconciliation(reference, observed, overlap, counts):
    fields = ('observations', 'label_order', 'confusion_matrix', 'actual_counts', 'predicted_counts')
    checks = {key: reference[key] == observed[key] for key in fields}
    eda.require(all(checks.values()) and reference['metrics'].keys() == observed['metrics'].keys(),
                'Predictive baseline reproduction failed for counts or metrics.')
    comparisons = {}
    for name, accepted in reference['metrics'].items():
        actual = observed['metrics'][name]
        first, second = accepted['value'], actual['value']
        discrepancy = None if first is None or second is None else abs(first - second)
        eda.require(accepted['status'] == actual['status'] and (
            first is second is None or discrepancy is not None and discrepancy <= fairness.ATOL
        ), f'Predictive baseline reproduction failed for {name}.')
        comparisons[name] = {'status': 'matched', 'absolute_discrepancy': discrepancy}
    eda.require(counts['actual_counts'] == observed['actual_counts'] and counts['rows'] == observed['observations'],
                'Validation population failed predictive reconciliation.')
    return {'reference': reference, 'observed': observed, 'exact_checks': checks, 'metrics': comparisons,
            'absolute_tolerance': fairness.ATOL, 'status': 'matched', 'validation_population': counts,
            'inherited_disjointness': overlap | {'source': baseline.REPORT, 'newly_measured': False},
            'overall_selection_rate': observed['predicted_counts']['1'] / observed['observations'],
            'overall_actual_positive_rate': observed['actual_counts']['1'] / observed['observations']}


def _figure_identity(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        eda.require(image.format == 'PNG' and min(image.size) > 0, 'Invalid fairness PNG.')
        image.load()
    return eda.fingerprint_bytes(data)


def _plots(stage, schemes):
    result = {}

    def save(path, semantics, draw, size):
        fig, ax = plt.subplots(figsize=size)
        try:
            draw(fig, ax)
            fig.tight_layout()
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=130)
            result[path] = _figure_identity(target) | {'semantics': semantics, 'format': 'PNG', 'verified': True}
        finally:
            plt.close(fig)

    def labels(group):
        return '* ' if group['support']['low_support'] else ''

    def outcomes(ax, name):
        groups = schemes[name]['groups']
        y = np.arange(len(groups))
        for offset, rate, title in ((-0.18, 'actual_positive_rate', 'Actual positive income'),
                                    (0.18, 'selection_rate', 'Predicted positive income')):
            ax.barh(y + offset, [100 * g['rates'][rate]['value'] for g in groups], height=0.34, label=title)
        ax.set_yticks(y, [f'{labels(g)}{g["group"][name]} (n={g["counts"]["total"]})' for g in groups])
        ax.set(xlim=(0, 100), xlabel='Rate (%) · * low support', title=f'Validation outcomes by {name}')
        ax.legend()

    for i, name in enumerate(('sex', 'race')):
        save(FIGURES[i], PLOT_SEMANTICS[i], lambda fig, ax: outcomes(ax, name), (9, 4))

    def errors(fig, ax):
        grouped = [(name, g) for name in ('sex', 'race') for g in schemes[name]['groups']]
        y = np.arange(len(grouped))
        for offset, rate, title in ((-0.18, 'tpr', 'True positive / actual positive'),
                                    (0.18, 'fpr', 'False positive / actual negative')):
            values = [g['rates'][rate]['value'] for _, g in grouped]
            defined = [i for i, value in enumerate(values) if value is not None]
            ax.barh(y[defined] + offset, [100 * values[i] for i in defined], height=.34, label=title)
            for i, value in enumerate(values):
                if value is None:
                    ax.text(1, y[i] + offset, 'Undefined', va='center', fontsize=8)
        ax.set_yticks(y, [
            f'{labels(g)}{name}: {g["group"][name]} (n={g["counts"]["total"]}, +{g["counts"]["actual_positive"]}, '
            f'−{g["counts"]["actual_negative"]})' for name, g in grouped
        ])
        ax.set(xlim=(0, 100), xlabel='Rate (%) · * low support', title='Validation true and false positive rates')
        ax.legend()

    save(FIGURES[2], PLOT_SEMANTICS[2], errors, (11, 5))

    def intersections(fig, ax):
        sexes, races = (fairness.DOMAINS[name] for name in ('sex', 'race'))
        observed = {(g['group']['sex'], g['group']['race']): g for g in schemes['intersection']['groups']}
        values = np.full((len(sexes), len(races)), np.nan)
        for i, sex in enumerate(sexes):
            for j, race in enumerate(races):
                group = observed.get((sex, race))
                if group is None:
                    text = 'Not observed'
                else:
                    values[i, j] = 100 * group['rates']['selection_rate']['value']
                    text = f'{values[i, j]:.1f}%\n{labels(group)}n={group["counts"]["total"]}'
                ax.text(j, i, text, ha='center', va='center',
                        color='white' if values[i, j] > 50 else 'black', fontsize=9)
        ax.set_facecolor('#dddddd')
        image = ax.imshow(values, vmin=0, vmax=100, cmap='Blues')
        ax.set_xticks(range(len(races)), races, rotation=15)
        ax.set_yticks(range(len(sexes)), sexes)
        ax.set_title('Validation selection rate · * low support')
        fig.colorbar(image, ax=ax, label='Predicted positive (%)')

    save(FIGURES[3], PLOT_SEMANTICS[3], intersections, (10, 4))
    return result


def _comparison_matches(evidence, manual):
    return evidence == fairness.compare(manual, evidence['fairlearn'])


def _validate_report(root, report, *, input_root=None):
    eda.require(set(report) == {
        'metadata', 'provenance', 'environment', 'input_fingerprints', 'baseline_reconciliation',
        'prediction_contract', 'support_policy', 'group_metrics', 'pairwise_fairness', 'multigroup_fairness',
        'cross_verification', 'figures', 'verification', 'limitations',
    }, 'Incomplete fairness report.')
    m, p = report['metadata'], report['provenance']
    synthetic = m['execution_mode'] == 'synthetic'
    eda.require((m['schema_version'], m['task'], m['stage']) == (1, 'MIN-TASK-007', 'S07')
                and (m['execution_mode'], m['execution_phase']) in {('synthetic', 'F01'), ('production', 'F02')}
                and datetime.fromisoformat(m['execution_started_utc']).utcoffset() == timezone.utc.utcoffset(None)
                and p['accepted_checkpoint'] == CHECKPOINT and p['head_verified'] is (p['source_checkout_head'] == CHECKPOINT)
                and (synthetic or p['head_verified']), 'Fairness metadata or checkpoint mismatch.')
    eda.require(p['source_fingerprints'] == _source_fingerprints()
                and report['environment']['fairlearn'] == '0.12.0'
                and report['environment']['dependency_lock']['sha256'] == baseline.LOCK_SHA256
                and report['environment']['dependency_lock']['packages_checked'] == 22, 'Fairness source or environment mismatch.')
    inputs = report['input_fingerprints']
    identities = inputs['files']
    inputs_root = root if input_root is None else input_root
    accepted = _strict_json(_checked_bytes(inputs_root, baseline.REPORT, BASELINE_IDS[baseline.REPORT]))
    config_fingerprint = accepted['input_fingerprints']['files'][eda.CONFIG]
    eda.require(set(identities) == {eda.SUMMARY, eda.CONFIG, baseline.VALIDATION, *BASELINE_IDS}
                and identities[eda.SUMMARY] == SUMMARY_ID
                and identities[eda.CONFIG] == config_fingerprint
                and identities[baseline.VALIDATION] == inputs['validation_declaration'] == VALIDATION_ID
                and all(identities[path] == identity for path, identity in BASELINE_IDS.items())
                and all(baseline._identity(identity) for identity in identities.values())
                and inputs['assignment_declaration'] == prep.ASSIGNMENT_SHA256
                and inputs['assignment_file_rehashed'] is False
                and inputs['record_access_scope'] == [baseline.VALIDATION], 'Fairness input identity mismatch.')
    b = report['baseline_reconciliation']
    observed_population = {k: v for k, v in accepted['validation']['observed'].items()
                           if k not in ('record_id_overlap', 'profile_overlap')}
    observed_population |= {'fields': 18, 'predictors': 10}
    eda.require(b['reference'] == accepted['evaluation']['validation']
                and b['validation_population'] == observed_population
                and b == _reconciliation(b['reference'], b['observed'],
                                         {'record_id_overlap': 0, 'profile_overlap': 0}, observed_population)
                and report['prediction_contract'] == _prediction_contract(sum(prep.EXPECTED_WIDTHS.values()))
                and report['support_policy'] == SUPPORT_POLICY, 'Fairness baseline or prediction contract mismatch.')
    schemes = report['group_metrics']
    eda.require(set(schemes) == set(report['multigroup_fairness']) == set(report['cross_verification'])
                == set(fairness.SCHEMES), 'Fairness schemes mismatch.')
    overall = fairness._group({}, sum(b['observed']['confusion_matrix'], []), b['observed']['observations'])
    for name, columns in fairness.SCHEMES.items():
        section = schemes[name]
        groups = section['groups']
        keys = []
        for group in groups:
            key = group['group']
            eda.require(set(key) == set(columns) and all(key[col] in fairness.DOMAINS[col] for col in columns),
                        'Invalid fairness group key.')
            keys.append(tuple(key[col] for col in columns))
            counts = sum(group['confusion_matrix'], [])
            eda.require(len(counts) == 4 and all(type(n) is int and n >= 0 for n in counts)
                        and sum(counts) > 0 and group == fairness._group(key, counts, overall['counts']['total']),
                        'Invalid group support, arithmetic or undefined semantics.')
        eda.require(keys == sorted(set(keys)) and section['reconciliation'] == fairness.reconcile(groups, overall),
                    'Invalid or unreconciled fairness group inventory.')
        aggregate = fairness.multigroup(groups)
        eda.require(report['multigroup_fairness'][name] == aggregate, 'Invalid multigroup fairness arithmetic.')
        cross = report['cross_verification'][name]
        eda.require(cross['status'] == 'all_defined_comparisons_matched' and cross['absolute_tolerance'] == fairness.ATOL
                    and len(cross['groups']) == len(groups) and set(cross['between_groups']) == set(aggregate['metrics']),
                    'Incomplete Fairlearn verification.')
        for group, evidence in zip(groups, cross['groups']):
            manual = group['rates'] | {'support': fairness.metric(group['counts']['total'])}
            expected_metrics = {'support', 'selection_rate', 'tpr', 'fpr', 'accuracy', 'precision',
                                'f1', 'tnr', 'balanced_accuracy'}
            eda.require(group['group'] == evidence['group'] and set(evidence['metrics']) == expected_metrics
                        and all(_comparison_matches(value, manual[k]) for k, value in evidence['metrics'].items()),
                        'Invalid group Fairlearn verification evidence.')
        eda.require(all(_comparison_matches(value, aggregate['metrics'][k])
                        for k, value in cross['between_groups'].items()), 'Invalid aggregate Fairlearn evidence.')
    for name in ('sex', 'race'):
        for group in schemes[name]['groups']:
            cells = [g for g in schemes['intersection']['groups'] if g['group'][name] == group['group'][name]]
            eda.require(all(sum(cell['confusion_matrix'][i][j] for cell in cells) == group['confusion_matrix'][i][j]
                            for i in range(2) for j in range(2)), 'Intersection counts disagree with marginal groups.')
    eda.require(report['pairwise_fairness'] == fairness.pairwise_metrics(schemes), 'Invalid directional fairness arithmetic.')
    checks = report['verification']
    eda.require(set(checks) == set(VERIFICATION_FLAGS) | {'runtime_warnings', 'warning_scope'}
                and all(checks[k] is True for k in VERIFICATION_FLAGS), 'Fairness verification flag failed.')
    eda.require(set(report['figures']) == set(FIGURES), 'Incorrect fairness figure paths.')
    for path, semantics in zip(FIGURES, PLOT_SEMANTICS):
        identity = _figure_identity(root / path)
        eda.require(report['figures'][path] == identity | {'semantics': semantics, 'format': 'PNG', 'verified': True},
                    f'Fairness figure fingerprint mismatch: {path}.')


VERIFICATION_FLAGS = (
    'input_integrity', 'predictive_baseline_reproduction', 'feature_ordering', 'matrix_validity',
    'input_frame_preserved', 'record_and_audit_alignment', 'preprocessor_state_preserved',
    'classifier_state_preserved', 'no_refit', 'group_reconciliation', 'fairlearn_verification', 'aggregate_only',
)


def _source_fingerprints():
    return {f'src/{Path(path).name}': eda.fingerprint(path) for path in
            (__file__, fairness.__file__, baseline.__file__, model.__file__, Path(__file__).with_name('data_loader.py'),
             pp.__file__, prep.__file__, eda.__file__)}


def _prediction_contract(width):
    return {'positive_class': 1, 'negative_class': 0, 'threshold': model.THRESHOLD, 'tie_class': 1,
            'probability_sum_atol': model.PROBABILITY_SUM_ATOL, 'feature_count': width,
            'matrix': 'CSR float64', 'prediction_only': True, 'unweighted': True}


def _write_report(stage, report, input_root):
    _validate_report(stage, report, input_root=input_root)
    data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    with (stage / REPORT).open('xb') as stream:
        stream.write(data)
    staged = (stage / REPORT).read_bytes()
    eda.require(staged == data and _strict_json(staged) == report, 'Staged fairness JSON mismatch.')
    return eda.fingerprint_bytes(staged)


def _publish(root, stage, identities):
    created = []
    try:
        for path in OUTPUTS:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as output:
                created.append(target)
                with (stage / path).open('rb') as source:
                    shutil.copyfileobj(source, output)
        for path in OUTPUTS:
            eda.require(eda.fingerprint(root / path) == identities[path], f'Published fairness fingerprint mismatch: {path}.')
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def run_fairness(root=None, *, synthetic=False):
    """Evaluate verified validation only and publish four PNGs and one aggregate report."""
    root = resolve_root(root)
    started = datetime.now(timezone.utc).isoformat()
    eda.require(not synthetic or root.resolve() != resolve_root().resolve(), 'Synthetic fairness requires a separate root.')
    for path in OUTPUTS:
        if os.path.lexists(root / path):
            raise FileExistsError(f'Fairness output already exists: {path}.')
    checkout = _checkout()
    eda.require(synthetic or checkout['head_verified'], 'Fairness execution checkout mismatch.')
    environment = prep._verified_environment(root) | {'fairlearn': version('fairlearn')}
    eda.require(environment['dependency_lock']['sha256'] == baseline.LOCK_SHA256, 'Fairness dependency-lock mismatch.')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        frame, br, pr, overlap, counts, fingerprints = load_validation(root, synthetic=synthetic)
        processor, fitted, names, learned, state = _load_estimators(root, br, pr, synthetic)
        before = frame.copy(deep=True)
        matrix, _, alignment = baseline._transform(processor, frame, names, learned, training=False)
        eda.require(all(alignment.values()) and matrix.shape == (len(frame), len(names)), 'Fairness row alignment failed.')
        probabilities, predicted = model.predict(fitted, matrix)
        observed = model.evaluate(frame['income'], probabilities, predicted)
        joined = _reconciliation(br['evaluation']['validation'], observed, overlap, counts)
        pd.testing.assert_frame_equal(frame, before, check_exact=True)
        eda.require(pp.feature_names(processor) == names and prep._fitted_parameters(processor) == learned
                    and _classifier_state(fitted, names) == state, 'Fitted state changed during fairness inference.')
        assessed = fairness.assess(frame['income'], predicted, frame[['sex', 'race']])
        with TemporaryDirectory(prefix='fairness_stage_', dir=root) as directory:
            stage = Path(directory)
            figures = _plots(stage, assessed['group_metrics'])
            report = {
                'metadata': {'schema_version': 1, 'task': 'MIN-TASK-007', 'stage': 'S07',
                             'execution_phase': 'F01' if synthetic else 'F02',
                             'execution_mode': 'synthetic' if synthetic else 'production', 'execution_started_utc': started},
                'provenance': checkout | {'source_fingerprints': _source_fingerprints(),
                                          'reference_semantics': 'Authenticated upstream declarations; only validation observations recomputed.'},
                'environment': environment, 'input_fingerprints': fingerprints, 'baseline_reconciliation': joined,
                'prediction_contract': _prediction_contract(len(names)), 'support_policy': SUPPORT_POLICY,
                **{k: value for k, value in assessed.items() if k != 'overall'}, 'figures': figures,
                'verification': dict.fromkeys(VERIFICATION_FLAGS, True) | {
                    'runtime_warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured],
                    'warning_scope': 'Validation load through figure generation; import warnings are separate.',
                },
                'limitations': [
                    'Historical income labels may encode bias. Observed disparities do not identify causes.',
                    'Excluding sensitive attributes does not guarantee fairness.',
                    'Small groups may yield unstable estimates. Support thresholds are descriptive heuristics.',
                    'No statistical inference or legal compliance determination.',
                    'Validation is a development partition. The protected final test remains reserved.',
                    'Trusted local Joblib artefacts and compatible dependencies are required.',
                    'Publication assumes stable filesystem paths and is not crash-atomic.',
                ],
            }
            (stage / REPORT).parent.mkdir(parents=True)
            identities = {path: {k: figures[path][k] for k in ('bytes', 'sha256')} for path in FIGURES}
            identities[REPORT] = _write_report(stage, report, root)
            _publish(root, stage, identities)
    return {'report': report, 'published': identities}


def main():
    """Expose the repository-root command for separately authorized production execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    print(json.dumps(run_fairness()['published'], sort_keys=True))


if __name__ == '__main__':
    main()
