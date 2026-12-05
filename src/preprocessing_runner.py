"""Training-only preprocessing orchestration for an explicitly authorized run."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import warnings
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from . import eda, preprocessing as pp
from .data_loader import METADATA_COLUMNS, model_predictor_columns, profile_keys, resolve_root


ARTEFACT = 'artifacts/preprocessing/preprocessor.joblib'
REPORT = 'outputs/metrics/preprocessing_summary.json'
OUTPUTS = (ARTEFACT, REPORT)
DEPENDENCY_LOCK = 'requirements-lock.txt'
ACCEPTED_CHECKPOINT = 'f8c27d6fcdd1ad469e3070c700bfe6da38815189'
SUMMARY_SHA256 = 'dd4bb7480d74c170f9a4e2f30146488490eef9665bd3efc761bd351d45527164'
ASSIGNMENT_SHA256 = 'cfc6c9123969129697759538a5e7e236df545d729b2caf6fe66d4f7c3a81b94d'
TRAIN_SHA256 = '78a0d54684ab204f6b28627d3f03de3b00a01a2f982bb79c1b922ea237689c44'
PREDICTORS = pp.NUMERICAL_PREDICTORS + pp.CATEGORICAL_PREDICTORS
SENSITIVE = ('sex', 'race')
EXPECTED_INPUT = {
    'rows': 31259, 'fields': 18, 'predictors': 10, 'unique_record_ids': 31259,
    'targets': {'0': 23779, '1': 7480}, 'distinct_profiles': 25093,
    'missing_by_predictor': dict.fromkeys(PREDICTORS, 0) | {
        'workclass': 1826, 'occupation': 1833, 'native-country': 551,
    },
    'rows_with_missing_predictors': 2355,
    'missing_target_or_sensitive': dict.fromkeys(('income', *SENSITIVE), 0),
}
EXPECTED_WIDTHS = dict.fromkeys(pp.NUMERICAL_PREDICTORS, 1) | dict(zip(
    pp.CATEGORICAL_PREDICTORS, (9, 16, 7, 15, 6, 42),
))


def _verified_environment(root: Path) -> dict:
    data = (root / DEPENDENCY_LOCK).read_bytes()
    pins = {}
    for line in data.decode('utf-8').splitlines():
        if not line.strip():
            continue
        package, separator, pinned = line.strip().partition('==')
        package = package.lower()
        eda.require(bool(package and separator and pinned and package not in pins),
                    'Invalid or duplicate dependency lock entry.')
        pins[package] = pinned
    eda.require(len(pins) == 22, 'Expected 22 pinned dependencies.')
    installed = {}
    for package, pinned in pins.items():
        try:
            installed[package] = version(package)
        except PackageNotFoundError as error:
            raise ValueError(f'Locked dependency is unavailable: {package}.') from error
        eda.require(installed[package] == pinned, f'Locked dependency version mismatch: {package}.')
    python = platform.python_version()
    eda.require(python == '3.11.9', f'Expected Python 3.11.9, observed {python}.')
    return {
        'python': python,
        **{name: installed[name] for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib')},
        'dependency_lock': {'path': DEPENDENCY_LOCK, **eda.fingerprint_bytes(data),
                            'verification': 'installed_versions_match_lock', 'packages_checked': len(installed)},
    }


def _git_identity() -> dict:
    source_root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.check_output(
            ['git', '--no-pager', 'rev-parse', '--verify', 'HEAD'],
            cwd=source_root, stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    return {'accepted_checkpoint': ACCEPTED_CHECKPOINT, 'source_checkout_head': head,
            'head_verified': head is not None,
            'matches_accepted_checkpoint': None if head is None else head == ACCEPTED_CHECKPOINT}


def _load_verified_training(root: Path):
    # Pin the declared training fingerprint before invoking the existing parser.
    # The Stage 04 loader independently checks the raw bytes against this summary.
    data = (root / eda.SUMMARY).read_bytes()
    summary_fingerprint = eda.fingerprint_bytes(data)
    eda.require(summary_fingerprint['sha256'] == SUMMARY_SHA256, 'Preprocessing split summary fingerprint mismatch.')
    summary = json.loads(data)
    training_fingerprint = summary['artefacts'][eda.TRAIN]
    eda.require(
        (summary['algorithm_version'], summary['status'], summary['assignment_sha256'],
         training_fingerprint['sha256']) == ('2.1', 'frozen', ASSIGNMENT_SHA256, TRAIN_SHA256),
        'Preprocessing frozen version, assignment or training fingerprint mismatch.',
    )
    frame, config, fingerprints = eda.load_training(root)
    eda.require(fingerprints[eda.TRAIN] == training_fingerprint
                and fingerprints[eda.SUMMARY] == summary_fingerprint,
                'Training identity changed during verification.')
    return frame, config, fingerprints


def _reconcile_input(frame: pd.DataFrame, config: dict) -> dict:
    eda.require(set(model_predictor_columns(config)) == set(PREDICTORS),
                'Preprocessing predictors disagree with the approved configuration.')
    predictors = frame.loc[:, list(PREDICTORS)]
    missing = predictors.isna()
    observed = {
        'rows': len(frame), 'fields': len(frame.columns), 'predictors': len(PREDICTORS),
        'unique_record_ids': int(frame['record_id'].nunique()),
        'targets': {str(label): int(frame['income'].eq(label).sum()) for label in (0, 1)},
        'distinct_profiles': int(profile_keys(frame, PREDICTORS).nunique()),
        'missing_by_predictor': {name: int(missing[name].sum()) for name in PREDICTORS},
        'rows_with_missing_predictors': int(missing.any(axis=1).sum()),
        'missing_target_or_sensitive': {name: int(frame[name].isna().sum()) for name in ('income', *SENSITIVE)},
    }
    for key, expected in EXPECTED_INPUT.items():
        eda.require(observed[key] == expected,
                    f'Training {key} mismatch: expected {expected!r}, observed {observed[key]!r}.')
    return observed


def _fitted_parameters(fitted) -> dict:
    numerical = fitted.named_transformers_['numerical'].named_steps
    categorical = fitted.named_transformers_['categorical'].named_steps
    scaler = numerical['scaler']
    return {
        'numerical': {
            'medians': numerical['imputer'].statistics_.tolist(),
            'means': scaler.mean_.tolist(), 'variances': scaler.var_.tolist(),
            'scales': scaler.scale_.tolist(), 'samples_seen': scaler.n_samples_seen_.tolist(),
        },
        'categorical': {
            'imputation_values': categorical['imputer'].statistics_.tolist(),
            'vocabularies': {name: levels.tolist() for name, levels in
                             zip(pp.CATEGORICAL_PREDICTORS, categorical['encoder'].categories_)},
        },
    }


def _validate_matrix(frame: pd.DataFrame, matrix, names: tuple, parameters: dict) -> dict:
    numeric = parameters['numerical']
    categorical = parameters['categorical']
    vocabularies = categorical['vocabularies']
    widths = dict.fromkeys(pp.NUMERICAL_PREDICTORS, 1) | {
        name: len(levels) for name, levels in vocabularies.items()
    }
    eda.require(widths == EXPECTED_WIDTHS, f'Preprocessing feature counts mismatch: {widths!r}.')
    eda.require(isspmatrix_csr(matrix) and matrix.dtype == np.float64
                and matrix.shape == (len(frame), sum(widths.values()))
                and len(names) == matrix.shape[1] and len(set(names)) == len(names)
                and np.isfinite(matrix.data).all(), 'Invalid preprocessing matrix format, shape or values.')
    matrix.check_format(full_check=True)
    eda.require(matrix.has_canonical_format, 'Preprocessing matrix must have canonical CSR indices.')
    eda.require(all(np.isfinite(numeric[key]).all() for key in ('medians', 'means', 'variances', 'scales'))
                and np.all(np.asarray(numeric['variances']) >= 0)
                and np.all(np.asarray(numeric['scales']) > 0)
                and numeric['samples_seen'] == len(frame), 'Invalid learned numerical parameters.')
    eda.require(categorical['imputation_values'] == ['Missing'] * len(vocabularies),
                'Invalid learned categorical imputation parameters.')

    # Check each numerical column and categorical block against the original row positions.
    # Only one numerical column is densified at a time.
    for i, name in enumerate(pp.NUMERICAL_PREDICTORS):
        values = frame[name].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        values[np.isnan(values)] = numeric['medians'][i]
        expected = (values - numeric['means'][i]) / numeric['scales'][i]
        eda.require(np.array_equal(matrix[:, i].toarray().ravel(), expected),
                    f'Numerical matrix row alignment mismatch for {name!r}.')
    offset = len(pp.NUMERICAL_PREDICTORS)
    for name, levels in vocabularies.items():
        values = frame[name].astype(object).where(frame[name].notna(), 'Missing')
        eda.require(levels == sorted(values.unique()), f'Learned vocabulary mismatch for {name!r}.')
        codes = pd.Categorical(values, categories=levels).codes
        block = matrix[:, offset:offset + len(levels)]
        eda.require(np.all(np.diff(block.indptr) == 1) and np.all(block.data == 1)
                    and np.array_equal(block.indices, codes),
                    f'Categorical indicators or row alignment mismatch for {name!r}.')
        offset += len(levels)
    return widths


def _verify_reload(fitted, stage_file: Path, frame: pd.DataFrame, matrix, names: tuple, learned: dict) -> None:
    pp.save_preprocessor(fitted, stage_file)
    reloaded = pp.load_trusted_preprocessor(stage_file)
    eda.require(pp.feature_names(reloaded) == names and _fitted_parameters(reloaded) == learned,
                'Reloaded feature names or learned parameters differ.')
    restored = pp.transform_preprocessor(reloaded, frame)
    eda.require(isspmatrix_csr(restored) and restored.dtype == matrix.dtype
                and restored.shape == matrix.shape and all(
                    np.array_equal(getattr(matrix, attr), getattr(restored, attr))
                    for attr in ('data', 'indices', 'indptr')
                ), 'Reloaded CSR matrix differs.')


def _build_report(config, observed, fingerprints, learned, names, widths, matrix, artefact_identity,
                  started, synthetic, environment, runtime_warnings) -> dict:
    storage = {name: int(getattr(matrix, name).nbytes) for name in ('data', 'indices', 'indptr')}
    nonzero = int(np.count_nonzero(matrix.data))
    return {
        'metadata': {'schema_version': 1, 'implementation_version': 1, 'task': 'MIN-TASK-005',
                     'stage': 'S05', 'dataset': config['dataset']['name'], 'partition': 'train',
                     'algorithm_version': '2.1', 'assignment_sha256': ASSIGNMENT_SHA256, 'fit_count': 1,
                     'execution_started_utc': started,
                     'phase': 'P02.3-R01' if synthetic else 'P02.4',
                     'execution_mode': 'synthetic' if synthetic else 'production',
                     'git': _git_identity(),
                     'runtime_warnings': {
                         'records': [{'category': item.category.__name__, 'message': str(item.message)}
                                     for item in runtime_warnings],
                         'scope': 'Training load through staged reload and alignment checks. '
                                  'Test-suite and import warnings are separate.',
                     },
                     'data_access': {'record_scope': 'synthetic_training_only' if synthetic else 'frozen_training_only',
                                     'record_files_read': [eda.TRAIN],
                                     'raw_validation_or_protected_test_records_read': False},
                     'fingerprint_provenance': {
                         'declared_sha256': {'split_summary': SUMMARY_SHA256, 'training_csv': TRAIN_SHA256,
                                             'assignment': ASSIGNMENT_SHA256},
                         'recomputed_file_fingerprints': ['input_fingerprints', 'implementation_fingerprints',
                                                          'environment.dependency_lock', 'artefact'],
                         'assignment_verification': 'declaration authenticated by pinned split summary',
                         'assignment_file_rehashed': False,
                     }},
        'input_fingerprints': fingerprints,
        'implementation_fingerprints': {
            f'src/{Path(path).name}': eda.fingerprint(path) for path in (pp.__file__, __file__)
        },
        'environment': environment,
        'input': {
            'observed': observed, 'reference': deepcopy(EXPECTED_INPUT),
            'fields': {'numerical_predictors': list(pp.NUMERICAL_PREDICTORS),
                       'categorical_predictors': list(pp.CATEGORICAL_PREDICTORS),
                       'sensitive': list(SENSITIVE), 'target': 'income',
                       'excluded': [name for name in config['excluded_predictors'] if name not in SENSITIVE],
                       'provenance': list(METADATA_COLUMNS)},
        },
        'contract': {
            'numerical': {'imputation': 'median', 'scaler': 'StandardScaler', 'with_mean': True, 'with_std': True},
            'categorical': {'imputation': 'constant', 'fill_value': 'Missing', 'keep_empty_features': True,
                            'handle_unknown': 'ignore', 'drop': None, 'sparse_output': True,
                            'min_frequency': None, 'max_categories': None},
            'remainder': 'drop', 'sparse_threshold': 1.0, 'prefixed_feature_names': True,
        },
        'learned': learned,
        'features': {'ordered_names': list(names), 'observed_widths': widths, 'reference_widths': EXPECTED_WIDTHS.copy()},
        'matrix': {'shape': list(matrix.shape), 'format': matrix.format, 'dtype': str(matrix.dtype),
                   'stored_entries': int(matrix.nnz), 'actual_nonzero': nonzero,
                   'density': nonzero / (matrix.shape[0] * matrix.shape[1]),
                   'density_definition': 'actual_nonzero / (rows * columns)',
                   'indices_dtype': str(matrix.indices.dtype), 'indptr_dtype': str(matrix.indptr.dtype),
                   'equivalent_dense_float64_bytes': int(matrix.shape[0] * matrix.shape[1] * np.dtype('float64').itemsize),
                   'array_bytes': storage, 'total_array_bytes': sum(storage.values())},
        'alignment': {'positional_rows_verified': True, 'training_frame_unchanged': True,
                      'observations_preserved': matrix.shape[0] == observed['rows'],
                      'record_order_verified': True, 'target_alignment_verified': True,
                      'sensitive_alignment_verified': True, 'provenance_alignment_verified': True},
        'artefact': {'path': ARTEFACT, **artefact_identity, 'reload': {
            'fitted_contract': True, 'feature_names_exact': True, 'learned_parameters_exact': True,
            'csr_arrays_exact': True,
        }},
        'verification': {'training_integrity': True, 'input_reconciled': True, 'matrix_validated': True,
                         'ordered_feature_names_unique': len(set(names)) == len(names)},
        'limitations': ['Reload is limited to the trusted artefact created in this execution.',
                        'Reuse requires a compatible dependency environment.',
                        'Fitted structural checks do not authenticate training provenance.',
                        'The caller is responsible for partition authorization.',
                        'Multi-file publication has rollback for caught failures and is not crash-atomic.'],
    }


def _write_verified_report(path: Path, report: dict) -> dict:
    eda.require(set(report) == {
        'metadata', 'input_fingerprints', 'implementation_fingerprints', 'environment', 'input',
        'contract', 'learned', 'features', 'matrix', 'alignment', 'artefact', 'verification', 'limitations',
    }, 'Invalid preprocessing report sections.')
    required = {
        'metadata': ('execution_started_utc', 'phase', 'execution_mode', 'algorithm_version', 'partition', 'fit_count'),
        'metadata.git': ('accepted_checkpoint', 'source_checkout_head', 'head_verified', 'matches_accepted_checkpoint'),
        'metadata.runtime_warnings': ('records', 'scope'),
        'metadata.data_access': ('record_scope', 'record_files_read', 'raw_validation_or_protected_test_records_read'),
        'metadata.fingerprint_provenance': ('recomputed_file_fingerprints', 'assignment_verification',
                                            'assignment_file_rehashed'),
        'metadata.fingerprint_provenance.declared_sha256': ('split_summary', 'training_csv', 'assignment'),
        'environment.dependency_lock': ('path', 'sha256', 'bytes', 'verification', 'packages_checked'),
        'matrix': ('shape', 'format', 'dtype', 'stored_entries', 'actual_nonzero', 'density', 'density_definition',
                   'indices_dtype', 'indptr_dtype', 'equivalent_dense_float64_bytes', 'total_array_bytes'),
        'matrix.array_bytes': ('data', 'indices', 'indptr'),
        'alignment': ('positional_rows_verified', 'training_frame_unchanged', 'observations_preserved',
                      'record_order_verified', 'target_alignment_verified', 'sensitive_alignment_verified',
                      'provenance_alignment_verified'),
        'verification': ('training_integrity', 'input_reconciled', 'matrix_validated', 'ordered_feature_names_unique'),
        'artefact': ('path', 'bytes', 'sha256'),
        'artefact.reload': ('fitted_contract', 'feature_names_exact', 'learned_parameters_exact', 'csr_arrays_exact'),
    }
    for section, fields in required.items():
        node = report
        for key in section.split('.'):
            node = node.get(key) if isinstance(node, dict) else None
        eda.require(isinstance(node, dict), f'Missing mandatory preprocessing report section: {section}.')
        for field in fields:
            eda.require(field in node, f'Missing mandatory preprocessing report field: {section}.{field}.')
    encoded = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
    with path.open('xb') as stream:
        stream.write(encoded)
    stored = path.read_bytes()
    eda.require(stored == encoded and json.loads(stored.decode('utf-8')) == report,
                'Staged preprocessing report differs from the validated summary.')
    return eda.fingerprint_bytes(stored)


def _publish(root: Path, stage: Path, identities: dict) -> None:
    created = []
    try:
        for relative in OUTPUTS:
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as output:
                created.append(destination)
                with (stage / relative).open('rb') as source:
                    shutil.copyfileobj(source, output)
        for relative in OUTPUTS:
            eda.require(eda.fingerprint(root / relative) == identities[relative],
                        f'Published preprocessing fingerprint mismatch: {relative}.')
    except BaseException:
        for destination in reversed(created):
            destination.unlink(missing_ok=True)
        raise


def run_preprocessing(root: str | Path | None = None, *, synthetic: bool = False) -> dict:
    """Verify frozen training, fit once, and publish two outputs under the supplied root.

    The default root is the repository. Call only with explicit authorization for
    that root's records and outputs. Use synthetic=True for a separate fixture
    root. Existing destinations cause FileExistsError.
    Validation and I/O errors propagate after staging and owned-file cleanup.
    """
    started = datetime.now(timezone.utc).isoformat()
    root = resolve_root(root)
    if synthetic and root.resolve() == resolve_root().resolve():
        raise ValueError('Synthetic preprocessing requires a separate fixture root.')
    for relative in OUTPUTS:
        if os.path.lexists(root / relative):
            raise FileExistsError(f'Preprocessing output already exists: {relative}.')

    environment = _verified_environment(root)
    with ExitStack() as resources:
        runtime_warnings = resources.enter_context(warnings.catch_warnings(record=True))
        warnings.simplefilter('always')
        frame, config, fingerprints = _load_verified_training(root)
        observed = _reconcile_input(frame, config)
        snapshot = frame.copy(deep=True)
        fitted = pp.fit_preprocessor(frame)
        names = pp.feature_names(fitted)
        matrix = pp.transform_preprocessor(fitted, frame)
        learned = _fitted_parameters(fitted)
        widths = _validate_matrix(snapshot, matrix, names, learned)
        stage = Path(resources.enter_context(TemporaryDirectory(prefix='preprocessing_stage_', dir=root)))
        stage_file = stage / ARTEFACT
        stage_file.parent.mkdir(parents=True)
        _verify_reload(fitted, stage_file, frame, matrix, names, learned)
        pd.testing.assert_frame_equal(frame, snapshot, check_exact=True)
        artefact_identity = eda.fingerprint(stage_file)
        report = _build_report(config, observed, fingerprints, learned, names, widths, matrix, artefact_identity,
                               started, synthetic, environment, runtime_warnings)
        (stage / REPORT).parent.mkdir(parents=True)
        report_identity = _write_verified_report(stage / REPORT, report)
        _publish(root, stage, {ARTEFACT: artefact_identity, REPORT: report_identity})
    return report


def main() -> None:
    """Run the repository-root orchestration using the explicit 'run' subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    report = run_preprocessing()
    print(f"Training-only preprocessing published: {report['matrix']['shape']}")
    print(f"Artefact SHA-256: {report['artefact']['sha256']}")
    print(f'Report: {REPORT}')


if __name__ == '__main__':
    main()
