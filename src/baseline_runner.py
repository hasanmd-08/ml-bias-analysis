"""Restricted training and validation orchestration for the unweighted baseline."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import baseline_model as model, eda, preprocessing as pp, preprocessing_runner as prep
from .data_loader import (
    METADATA_COLUMNS, profile_keys, resolve_root, validate_categorical_domains,
    validate_numerical_fields, validate_record_identifiers, validate_schema, validate_sensitive_attributes,
)

CHECKPOINT = '016d6aeee27b81e9aca75bb952a80fb17cba965c'
VALIDATION = 'data/processed/validation.csv'
VALIDATION_ROWS = 7815
VALIDATION_PROFILES = 6345
VALIDATION_ID = {'bytes': 1084725, 'sha256': 'dd114a24e7472549d794612997946a9661a92b6eb7589b7e5f94d9d96b1609a3'}
PREPROCESSOR_ID = {'bytes': 6957, 'sha256': '51dcc89163eb503527f5c1aa4ef813b2ade9eedf0033598a1ed4ad74da623692'}
PREPROCESSING_REPORT_ID = {'bytes': 16388, 'sha256': 'ffbc3a76550f01bee5c67a4164e5d3c7a72a2213283ac9d930771d54fc3a0bb7'}
LOCK_SHA256 = '4ea257cd8da035dd1d605dbf69eb99e9194a238ac475b7ee529759e34507e3e7'
ARTEFACT = 'artifacts/models/baseline_logistic_regression.joblib'
REPORT = 'outputs/metrics/baseline_summary.json'
OUTPUTS = (ARTEFACT, REPORT)
REPORT_METRIC_ATOL = 1e-12


def _reject_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}.')


def _json(data: bytes) -> dict:
    value = json.loads(data.decode('utf-8'), parse_constant=_reject_constant)
    eda.require(isinstance(value, dict), 'Expected a JSON object.')
    return value


def _stage_git_identity() -> dict:
    head = prep._git_identity()['source_checkout_head']
    return {'accepted_checkpoint': CHECKPOINT, 'source_checkout_head': head,
            'head_verified': head == CHECKPOINT}


def _validation_reference() -> dict:
    return {'rows': VALIDATION_ROWS, 'distinct_profiles': VALIDATION_PROFILES,
            'unique_record_ids': VALIDATION_ROWS, 'record_id_overlap': 0, 'profile_overlap': 0}


def _validation_observed(training: pd.DataFrame, validation: pd.DataFrame) -> dict:
    keys = profile_keys(validation, prep.PREDICTORS)
    ids = validation['record_id']
    return {
        'rows': len(validation), 'distinct_profiles': int(keys.nunique()), 'unique_record_ids': int(ids.nunique()),
        'actual_counts': {str(label): int(validation['income'].eq(label).sum()) for label in (0, 1)},
        'record_id_overlap': len(set(ids) & set(training['record_id'])),
        'profile_overlap': len(set(keys) & set(profile_keys(training, prep.PREDICTORS))),
    }


def _validation_contract(root: Path, fingerprints: dict) -> dict:
    raw = (root / eda.SUMMARY).read_bytes()
    identity = eda.fingerprint_bytes(raw)
    eda.require(identity['sha256'] == prep.SUMMARY_SHA256 and identity == fingerprints[eda.SUMMARY],
                'Validation split summary fingerprint mismatch.')
    summary = _json(raw)
    declared = summary['artefacts'][VALIDATION]
    digest = declared.get('sha256')
    size = declared.get('bytes')
    eda.require(summary['algorithm_version'] == '2.1' and summary['status'] == 'frozen'
                and summary['assignment_sha256'] == prep.ASSIGNMENT_SHA256
                and summary['artefacts'][eda.TRAIN] == fingerprints[eda.TRAIN]
                and all(fingerprints[p] == summary['inputs'][p] for p in eda.FROZEN_INPUTS)
                and summary['target_sizes']['validation'] == VALIDATION_ROWS
                and summary['balance']['partitions']['validation']['distinct_profiles'] == VALIDATION_PROFILES
                and isinstance(digest, str) and len(digest) == 64
                and all(c in '0123456789abcdef' for c in digest) and type(size) is int and size > 0,
                'Invalid declared validation identity or frozen metadata.')
    return declared


def load_validation(root: Path, training: pd.DataFrame, config: dict, fingerprints: dict) -> tuple[pd.DataFrame, dict]:
    """Read only the pinned validation path after authenticating its declaration.

    Requires the verified training frame, configuration and fingerprints from the
    accepted training loader. Validate the same bytes that are passed to pandas.
    """
    declared = _validation_contract(root, fingerprints)
    raw = (root / VALIDATION).read_bytes()
    identity = eda.fingerprint_bytes(raw)
    eda.require(identity == declared, 'Validation CSV fingerprint mismatch.')
    # Parse the target wide enough to reject out-of-range labels before narrowing.
    dtypes = training.dtypes.to_dict() | {'income': 'int64'}
    frame = pd.read_csv(io.BytesIO(raw), dtype=dtypes, keep_default_na=False, na_values=[''], encoding='utf-8')
    eda.require(list(frame.columns) == [*METADATA_COLUMNS, *config['schema']['columns']],
                'Validation schema mismatch.')
    eda.require(len(frame) == VALIDATION_ROWS and frame['income'].isin([0, 1]).all(),
                'Validation row count or binary target mismatch.')
    frame['income'] = frame['income'].astype('int8')
    eda.require(frame.dtypes.equals(training.dtypes), 'Validation field types mismatch.')
    validate_schema(frame, config)
    validate_numerical_fields(frame, config)
    validate_sensitive_attributes(frame, config)
    validate_categorical_domains(frame, config)
    validate_record_identifiers(frame, allowed_sources=('adult.data', 'adult.test'))
    eda.require(not frame['record_id'].isin(training['record_id']).any(), 'Training/validation record-ID overlap.')
    keys = profile_keys(frame, prep.PREDICTORS)
    eda.require(keys.nunique() == VALIDATION_PROFILES, 'Validation predictor profile count mismatch.')
    eda.require(not keys.isin(profile_keys(training, prep.PREDICTORS)).any(), 'Training/validation predictor-profile overlap.')
    return frame, identity


def _load_preprocessor(root, training_fingerprints, training_observed, *, synthetic):
    raw = (root / prep.REPORT).read_bytes()
    report_identity = eda.fingerprint_bytes(raw)
    eda.require(report_identity == PREPROCESSING_REPORT_ID, 'Preprocessing report fingerprint mismatch.')
    report = _json(raw)
    metadata = report['metadata']
    expected_run = ('synthetic', 'P02.3-R01') if synthetic else ('production', 'P02.4')
    eda.require((metadata['execution_mode'], metadata['phase']) == expected_run
                and (metadata['partition'], metadata['algorithm_version'], metadata['fit_count']) == ('train', '2.1', 1)
                and metadata['assignment_sha256'] == prep.ASSIGNMENT_SHA256
                and report['input_fingerprints'] == training_fingerprints
                and report['input']['observed'] == report['input']['reference'] == training_observed,
                'Preprocessing training provenance mismatch.')
    artefact = report['artefact']
    path = root / prep.ARTEFACT
    identity = eda.fingerprint(path)
    eda.require(identity == PREPROCESSOR_ID and artefact['path'] == prep.ARTEFACT
                and {key: artefact[key] for key in identity} == identity, 'Preprocessor artefact fingerprint mismatch.')
    fitted = pp.load_trusted_preprocessor(path)
    names, learned = pp.feature_names(fitted), prep._fitted_parameters(fitted)
    eda.require(list(names) == report['features']['ordered_names'] and learned == report['learned']
                and report['features']['observed_widths'] == prep.EXPECTED_WIDTHS
                and len(names) == sum(prep.EXPECTED_WIDTHS.values()),
                'Preprocessor ordered features or learned parameters mismatch.')
    return fitted, names, learned, {prep.ARTEFACT: identity, prep.REPORT: report_identity}


def _transform(fitted, frame, names, learned, *, training):
    before = frame.copy(deep=True)
    matrix = pp.transform_preprocessor(fitted, frame)
    model.validate_matrix(matrix, len(names))
    if training:
        prep._validate_matrix(before, matrix, names, learned)
        unknown = dict.fromkeys(pp.CATEGORICAL_PREDICTORS, 0)
    else:
        numerical = learned['numerical']
        for i, name in enumerate(pp.NUMERICAL_PREDICTORS):
            values = before[name].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
            values[np.isnan(values)] = numerical['medians'][i]
            expected = (values - numerical['means'][i]) / numerical['scales'][i]
            eda.require(np.array_equal(matrix[:, i].toarray().ravel(), expected),
                        f'Validation numerical row alignment mismatch: {name}.')
        unknown = {}
        offset = len(pp.NUMERICAL_PREDICTORS)
        for name, levels in learned['categorical']['vocabularies'].items():
            values = before[name].astype(object).where(before[name].notna(), 'Missing')
            codes = pd.Categorical(values, categories=levels).codes
            known = codes >= 0
            block = matrix[:, offset:offset + len(levels)]
            eda.require(np.array_equal(np.diff(block.indptr), known.astype(int))
                        and np.all(block.data == 1) and np.array_equal(block.indices, codes[known]),
                        f'Validation categorical row alignment mismatch: {name}.')
            unknown[name] = int(np.count_nonzero(~known))
            offset += len(levels)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    eda.require(pp.feature_names(fitted) == names and prep._fitted_parameters(fitted) == learned,
                'Preprocessor changed during transform.')
    return matrix, unknown, dict.fromkeys(('observations_preserved', 'record_order_verified', 'target_aligned',
                                          'sensitive_aligned', 'provenance_aligned', 'frame_unchanged'), True)


def _matrix_summary(matrix) -> dict:
    nonzero = int(np.count_nonzero(matrix.data))
    storage = {name: int(getattr(matrix, name).nbytes) for name in ('data', 'indices', 'indptr')}
    cells = matrix.shape[0] * matrix.shape[1]
    return {
        'shape': list(matrix.shape), 'format': matrix.format, 'dtype': str(matrix.dtype), 'finite': True,
        'stored_entries': int(matrix.nnz), 'actual_nonzero': nonzero, 'density': nonzero / cells,
        'density_definition': 'actual_nonzero / (rows * columns)', 'indices_dtype': str(matrix.indices.dtype),
        'indptr_dtype': str(matrix.indptr.dtype), 'array_bytes': storage, 'total_array_bytes': sum(storage.values()),
        'equivalent_dense_float64_bytes': 8 * cells,
    }


def _verify_reload(fitted, path, matrices, predictions, count):
    model.save_model(fitted, path, count)
    restored = model.load_trusted_model(path, count)
    eda.require(restored.get_params() == fitted.get_params() and restored.n_features_in_ == fitted.n_features_in_
                and all(np.array_equal(getattr(restored, k), getattr(fitted, k))
                        for k in ('classes_', 'coef_', 'intercept_', 'n_iter_')), 'Reloaded fitted model differs.')
    for partition, matrix in matrices.items():
        eda.require(all(np.array_equal(a, b) for a, b in zip(model.predict(restored, matrix), predictions[partition])),
                    f'Reloaded baseline predictions differ: {partition}.')
    return {'fitted_state_exact': True, 'training_predictions_exact': True, 'validation_predictions_exact': True}


_REQUIRED = {
    'metadata': 'schema_version task stage phase execution_mode execution_started_utc',
    'provenance': 'accepted_checkpoint source_checkout_head head_verified source_fingerprints reference_semantics',
    'environment': 'python numpy pandas scipy scikit-learn joblib dependency_lock',
    'input_fingerprints': 'files declared_references assignment_sha256 assignment_file_rehashed record_scope',
    'preprocessing': 'artefacts ordered_features learned feature_widths transform_only fitted_state_unchanged validation_unknown_counts',
    'model_contract': 'parameters sample_weight convergence_warning_blocks_publication',
    'training': 'observed reference fit_count fit_seconds iterations convergence warnings',
    'validation': 'observed reference',
    'validation.observed': 'rows distinct_profiles unique_record_ids actual_counts record_id_overlap profile_overlap',
    'learned_parameters': 'coefficients intercept classes feature_count',
    'matrices': 'train validation',
    'prediction_contract': 'positive_class threshold tie_class probability_sum_atol',
    'evaluation': 'train validation interpretation',
    'alignment': 'train validation',
    'artefact': 'path bytes sha256 reload',
    'artefact.reload': 'fitted_state_exact training_predictions_exact validation_predictions_exact',
    'verification': 'input_integrity preprocessing_reused fitted_contract partition_disjoint runtime_warnings warning_scope',
}


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _identity(value) -> bool:
    return (isinstance(value, dict) and set(value) == {'bytes', 'sha256'}
            and type(value['bytes']) is int and value['bytes'] > 0 and _sha256(value['sha256']))


def _validate_metric_report(metrics: dict, tn: int, fp: int, fn: int, tp: int, partition: str) -> None:
    negative, positive = tn + fp, fn + tp
    rows = negative + positive
    both = negative > 0 and positive > 0
    f1_denominator = 2 * tp + fp + fn
    expected = {
        'accuracy': ((tn + tp) / rows, 'defined'),
        'balanced_accuracy': ((tp / positive + tn / negative) / 2, 'defined') if both else
        (None, 'requires_both_classes'),
        'precision': (tp / (tp + fp), 'defined') if tp + fp else (None, 'no_predicted_positives'),
        'recall': (tp / positive, 'defined') if positive else (None, 'no_actual_positives'),
        'specificity': (tn / negative, 'defined') if negative else (None, 'no_actual_negatives'),
        'f1': (2 * tp / f1_denominator, 'defined') if f1_denominator else
        (None, 'no_actual_or_predicted_positives'),
        'majority_class_accuracy': (max(negative, positive) / rows, 'defined'),
    }
    statuses = {'roc_auc': 'defined' if both else 'requires_both_classes',
                'average_precision': 'defined' if positive else 'no_actual_positives', 'log_loss': 'defined'}
    eda.require(set(metrics) == expected.keys() | statuses.keys(), f'Incomplete baseline metric report: {partition}.')
    # Compare count-derived metrics to absolute tolerance; probability metrics
    # can only be checked for support, status and range without the probabilities.
    for name, metric in metrics.items():
        eda.require(isinstance(metric, dict) and set(metric) == {'value', 'status'},
                    f'Invalid baseline metric report: {partition}.{name}.')
        value = metric['value']
        target, status = expected[name] if name in expected else (None, statuses[name])
        if status != 'defined':
            valid = value is None
        else:
            valid = (_number(value) and value >= 0 and (name == 'log_loss' or value <= 1)
                     and (name not in expected or math.isclose(value, target, rel_tol=0, abs_tol=REPORT_METRIC_ATOL)))
        eda.require(metric['status'] == status and valid, f'Invalid baseline metric report: {partition}.{name}.')


def _validate_report(report):
    eda.require(set(report) == {name for name in _REQUIRED if '.' not in name} | {'limitations'},
                'Invalid baseline report sections.')
    for section, required in _REQUIRED.items():
        node = report
        for key in section.split('.'):
            node = node.get(key) if isinstance(node, dict) else None
        eda.require(isinstance(node, dict) and set(required.split()) <= node.keys(),
                    f'Incomplete baseline report section: {section}.')
    metadata = report['metadata']
    provenance = report['provenance']
    mode = metadata['execution_mode']
    try:
        timestamp = datetime.fromisoformat(metadata['execution_started_utc'])
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid baseline execution timestamp.') from error
    eda.require(type(metadata['schema_version']) is int and metadata['schema_version'] == 1
                and (metadata['task'], metadata['stage']) == ('MIN-TASK-006', 'S06')
                and (mode, metadata['phase']) in {('synthetic', 'B01'), ('production', 'B02')}
                and timestamp.utcoffset() == timezone.utc.utcoffset(timestamp), 'Invalid baseline report metadata.')
    head = provenance['source_checkout_head']
    eda.require(provenance['accepted_checkpoint'] == CHECKPOINT
                and (head is None or isinstance(head, str) and len(head) == 40
                     and all(c in '0123456789abcdef' for c in head))
                and provenance['head_verified'] is (head == CHECKPOINT)
                and (mode != 'production' or provenance['head_verified'] is True),
                'Inconsistent Stage 06 report checkout verification.')
    preprocessing = report['preprocessing']
    names = preprocessing['ordered_features']
    vocabularies = preprocessing['learned']['categorical']['vocabularies']
    eda.require(set(vocabularies) == set(pp.CATEGORICAL_PREDICTORS)
                and all(isinstance(levels, list) and levels and all(isinstance(level, str) for level in levels)
                        and levels == sorted(set(levels)) for levels in vocabularies.values()),
                'Invalid baseline report categorical vocabularies.')
    widths = dict.fromkeys(pp.NUMERICAL_PREDICTORS, 1) | {
        name: len(vocabularies[name]) for name in pp.CATEGORICAL_PREDICTORS
    }
    expected_names = [f'numerical__{name}' for name in pp.NUMERICAL_PREDICTORS] + [
        f'categorical__{name}_{level}' for name in pp.CATEGORICAL_PREDICTORS for level in vocabularies[name]
    ]
    eda.require(names == expected_names and len(names) == len(set(names))
                and preprocessing['feature_widths'] == widths == prep.EXPECTED_WIDTHS
                and (mode != 'production' or len(names) == 99)
                and preprocessing['transform_only'] is True and preprocessing['fitted_state_unchanged'] is True
                and preprocessing['artefacts'] == {prep.ARTEFACT: PREPROCESSOR_ID, prep.REPORT: PREPROCESSING_REPORT_ID},
                'Inconsistent baseline report preprocessing contract.')
    learned = report['learned_parameters']
    contract = report['model_contract']
    training = report['training']
    parameters = model.build_model().get_params()
    iterations = training['iterations']
    eda.require(names == list(learned['coefficients']) and len(names) == learned['feature_count']
                and all(_number(value) for value in learned['coefficients'].values())
                and isinstance(learned['intercept'], list) and len(learned['intercept']) == 1
                and _number(learned['intercept'][0]) and learned['classes'] == [0, 1]
                and contract['parameters'] == parameters and contract['sample_weight'] is None
                and contract['convergence_warning_blocks_publication'] is True
                and type(training['fit_count']) is int and training['fit_count'] == 1
                and training['observed'] == training['reference'] == prep.EXPECTED_INPUT
                and _number(training['fit_seconds']) and training['fit_seconds'] >= 0
                and isinstance(iterations, list) and len(iterations) == 1 and type(iterations[0]) is int
                and 0 <= iterations[0] <= parameters['max_iter']
                and training['convergence'] == 'no_convergence_warning'
                and all(w['category'] != 'ConvergenceWarning' for w in training['warnings'])
                and report['prediction_contract'] == {'positive_class': 1, 'threshold': model.THRESHOLD,
                                                      'tie_class': 1, 'probability_sum_atol': model.PROBABILITY_SUM_ATOL},
                'Inconsistent baseline report feature or model contract.')
    validation = report['validation']
    reference = _validation_reference()
    eda.require(validation['reference'] == reference
                and all(type(validation['observed'].get(key)) is int and validation['observed'][key] == expected
                        for key, expected in reference.items()), 'Inconsistent baseline validation observed/reference counts.')
    artefact = report['artefact']
    verification = report['verification']
    eda.require(artefact['path'] == ARTEFACT and _identity({key: artefact[key] for key in ('bytes', 'sha256')})
                and all(artefact['reload'][key] is True for key in _REQUIRED['artefact.reload'].split())
                and all(verification[key] is True for key in ('input_integrity', 'preprocessing_reused',
                                                              'fitted_contract', 'partition_disjoint')),
                'Invalid baseline artefact or verification evidence.')
    inputs = report['input_fingerprints']
    files = inputs['files']
    declared = inputs['declared_references']
    eda.require(set(files) == {*eda.FROZEN_INPUTS, eda.TRAIN, eda.SUMMARY, 'src/eda.py', VALIDATION}
                and all(_identity(value) for value in files.values())
                and declared == {'split_summary_sha256': prep.SUMMARY_SHA256, 'training_sha256': prep.TRAIN_SHA256,
                                 'validation': files[VALIDATION]}
                and files[eda.SUMMARY]['sha256'] == prep.SUMMARY_SHA256
                and files[eda.TRAIN]['sha256'] == prep.TRAIN_SHA256
                and (mode != 'production' or files[VALIDATION] == VALIDATION_ID)
                and inputs['assignment_sha256'] == prep.ASSIGNMENT_SHA256 and inputs['assignment_file_rehashed'] is False
                and inputs['record_scope'] == (['synthetic training', 'synthetic validation'] if mode == 'synthetic'
                                                else [eda.TRAIN, VALIDATION]),
                'Invalid baseline declared or recomputed input identities.')
    for partition in ('train', 'validation'):
        evaluation, matrix, alignment = (report[s][partition] for s in ('evaluation', 'matrices', 'alignment'))
        eda.require({'observations', 'metrics', 'confusion_matrix', 'actual_counts', 'predicted_counts',
                     'label_order'} <= evaluation.keys()
                    and {'shape', 'format', 'dtype', 'finite', 'stored_entries', 'actual_nonzero', 'density',
                         'density_definition', 'indices_dtype', 'indptr_dtype', 'array_bytes', 'total_array_bytes',
                         'equivalent_dense_float64_bytes'} <= matrix.keys()
                    and set(alignment) == {'observations_preserved', 'record_order_verified', 'target_aligned',
                                           'sensitive_aligned', 'provenance_aligned', 'frame_unchanged'},
                    f'Incomplete baseline partition report: {partition}.')
        rows = evaluation['observations']
        (tn, fp), (fn, tp) = evaluation['confusion_matrix']
        cells = rows * len(names)
        counts = evaluation['actual_counts']
        observed = training['observed'] if partition == 'train' else validation['observed']
        storage = matrix['array_bytes']
        itemsize = {'int32': 4, 'int64': 8}
        index_width = itemsize.get(matrix['indices_dtype'])
        pointer_width = itemsize.get(matrix['indptr_dtype'])
        eda.require(matrix['shape'] == [rows, len(names)] and matrix['format'] == 'csr' and matrix['dtype'] == 'float64'
                    and matrix['finite'] is True and type(rows) is int and rows == observed['rows'] and rows > 0
                    and all(type(n) is int and n >= 0 for n in (tn, fp, fn, tp))
                    and tn + fp + fn + tp == rows and evaluation['label_order'] == [0, 1]
                    and counts == {'0': tn + fp, '1': fn + tp}
                    and evaluation['predicted_counts'] == {'0': tn + fn, '1': fp + tp}
                    and counts == observed['targets' if partition == 'train' else 'actual_counts']
                    and all(type(matrix[key]) is int for key in ('actual_nonzero', 'stored_entries'))
                    and 0 <= matrix['actual_nonzero'] <= matrix['stored_entries'] <= cells
                    and matrix['density_definition'] == 'actual_nonzero / (rows * columns)'
                    and matrix['density'] == matrix['actual_nonzero'] / cells
                    and matrix['equivalent_dense_float64_bytes'] == 8 * cells
                    and index_width is not None and pointer_width is not None
                    and storage == {'data': 8 * matrix['stored_entries'],
                                    'indices': index_width * matrix['stored_entries'], 'indptr': pointer_width * (rows + 1)}
                    and matrix['total_array_bytes'] == sum(storage.values())
                    and all(value is True for value in alignment.values()),
                    f'Inconsistent baseline partition report: {partition}.')
        _validate_metric_report(evaluation['metrics'], tn, fp, fn, tp, partition)


def _write_report(path, report):
    _validate_report(report)
    encoded = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
    with path.open('xb') as stream:
        stream.write(encoded)
    stored = path.read_bytes()
    eda.require(stored == encoded and _json(stored) == report, 'Staged baseline JSON differs.')
    return eda.fingerprint_bytes(stored)


def _publish(root, staging, identities):
    created = []
    try:
        for relative in OUTPUTS:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as output:
                created.append(path)
                with (staging / relative).open('rb') as source:
                    shutil.copyfileobj(source, output)
        for relative in OUTPUTS:
            eda.require(eda.fingerprint(root / relative) == identities[relative],
                        f'Published baseline fingerprint mismatch: {relative}.')
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def run_baseline(root: str | Path | None = None, *, synthetic: bool = False) -> dict:
    """Fit on verified training, then load validation, evaluate and publish.

    Caller authorization must cover the selected partitions and output root.
    Synthetic runs require a separate fixture root and fixture identities.
    """
    started = datetime.now(timezone.utc).isoformat()
    root = resolve_root(root)
    eda.require(not synthetic or root.resolve() != resolve_root().resolve(),
                'Synthetic baseline requires a separate fixture root.')
    for relative in OUTPUTS:
        if os.path.lexists(root / relative):
            raise FileExistsError(f'Baseline output already exists: {relative}.')
    environment = prep._verified_environment(root)
    eda.require(environment['dependency_lock']['sha256'] == LOCK_SHA256, 'Baseline dependency lock fingerprint mismatch.')
    git = _stage_git_identity()
    eda.require(synthetic or git['head_verified'], 'Baseline execution checkout mismatch.')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        training, config, fingerprints = prep._load_verified_training(root)
        declared_validation = _validation_contract(root, fingerprints)
        eda.require(synthetic or declared_validation == VALIDATION_ID, 'Baseline validation declaration mismatch.')
        observed = prep._reconcile_input(training, config)
        fitted, names, learned, preprocessor_ids = _load_preprocessor(root, fingerprints, observed, synthetic=synthetic)
        train_matrix, _, train_alignment = _transform(fitted, training, names, learned, training=True)
        classifier, fit = model.fit_model(train_matrix, training['income'])
        validation, validation_id = load_validation(root, training, config, fingerprints)
        validation_observed = _validation_observed(training, validation)
        validation_matrix, unknown, validation_alignment = _transform(fitted, validation, names, learned, training=False)
        matrices = {'train': train_matrix, 'validation': validation_matrix}
        targets = {'train': training['income'], 'validation': validation['income']}
        predictions = {key: model.predict(classifier, matrix) for key, matrix in matrices.items()}
        evaluation = {key: model.evaluate(targets[key], *prediction) for key, prediction in predictions.items()}
        with TemporaryDirectory(prefix='baseline_stage_', dir=root) as directory:
            stage = Path(directory)
            staged_model, staged_report = (stage / path for path in OUTPUTS)
            staged_model.parent.mkdir(parents=True)
            staged_report.parent.mkdir(parents=True)
            reload_checks = _verify_reload(classifier, staged_model, matrices, predictions, len(names))
            artefact_id = eda.fingerprint(staged_model)
            report = {
                'metadata': {'schema_version': 1, 'task': 'MIN-TASK-006', 'stage': 'S06',
                             'phase': 'B01' if synthetic else 'B02', 'execution_mode': 'synthetic' if synthetic else 'production',
                             'execution_started_utc': started},
                'provenance': {
                    **git,
                    'source_fingerprints': {f'src/{Path(path).name}': eda.fingerprint(path) for path in
                                            (__file__, model.__file__, pp.__file__, prep.__file__, eda.__file__)},
                    'reference_semantics': 'Assignment SHA-256 is declared by the pinned summary. File identities are recomputed.',
                },
                'environment': environment,
                'input_fingerprints': {'files': fingerprints | {VALIDATION: validation_id},
                                       'declared_references': {'split_summary_sha256': prep.SUMMARY_SHA256,
                                                               'training_sha256': prep.TRAIN_SHA256,
                                                               'validation': declared_validation},
                                       'assignment_sha256': prep.ASSIGNMENT_SHA256, 'assignment_file_rehashed': False,
                                       'record_scope': ['synthetic training', 'synthetic validation'] if synthetic else
                                       [eda.TRAIN, VALIDATION]},
                'preprocessing': {'artefacts': preprocessor_ids, 'ordered_features': list(names), 'learned': learned,
                                  'feature_widths': prep.EXPECTED_WIDTHS, 'transform_only': True,
                                  'fitted_state_unchanged': True, 'validation_unknown_counts': unknown},
                'model_contract': {'parameters': classifier.get_params(), 'sample_weight': None,
                                   'convergence_warning_blocks_publication': True},
                'training': {'observed': observed, 'reference': prep.EXPECTED_INPUT, **fit},
                'validation': {'observed': validation_observed, 'reference': _validation_reference()},
                'learned_parameters': {'coefficients': dict(zip(names, classifier.coef_[0].tolist())),
                                       'intercept': classifier.intercept_.tolist(), 'classes': classifier.classes_.tolist(),
                                       'feature_count': len(names)},
                'matrices': {key: _matrix_summary(matrix) for key, matrix in matrices.items()},
                'prediction_contract': {'positive_class': 1, 'threshold': model.THRESHOLD, 'tie_class': 1,
                                        'probability_sum_atol': model.PROBABILITY_SUM_ATOL},
                'evaluation': evaluation | {'interpretation': {'train': 'in-sample diagnostics',
                                                                 'validation': 'primary out-of-sample baseline'}},
                'alignment': {'train': train_alignment, 'validation': validation_alignment},
                'artefact': {'path': ARTEFACT, **artefact_id, 'reload': reload_checks},
                'verification': {'input_integrity': True, 'preprocessing_reused': True, 'fitted_contract': True,
                                 'partition_disjoint': True, 'warning_scope': 'Load through staged model reload. Fit warnings are separate.',
                                 'runtime_warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured]},
                'limitations': ['Use trusted local Joblib files and compatible dependency versions.',
                                'Caller authorization governs partition access.',
                                'Publication assumes stable filesystem paths and is not crash-atomic. Cleanup can fail.',
                                'Validation measures out-of-sample performance for development. Protected test is reserved.',
                                'Structural validation does not establish the model training provenance.'],
            }
            report_id = _write_report(staged_report, report)
            identities = {ARTEFACT: artefact_id, REPORT: report_id}
            _publish(root, stage, identities)
    return {'report': report, 'published': identities}


def main() -> None:
    """Expose an explicit repository-root run command for later authorization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    result = run_baseline()
    print(f'Baseline published. Report: {REPORT}')
    print(json.dumps(result['published'], sort_keys=True))


if __name__ == '__main__':
    main()
