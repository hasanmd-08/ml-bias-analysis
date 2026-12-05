"""Integration and failure-path tests using a synthetic frozen training root."""
import hashlib
import io
import json
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data_loader, eda, preprocessing as pp, preprocessing_runner as runner
from src import split_persistence, split_persistence_v21


ROOT = Path(__file__).resolve().parents[1]


def fingerprint(data):
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def write(root, path, data):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


@pytest.fixture
def synthetic_root(tmp_path, monkeypatch):
    root = tmp_path / 'repository'
    write(root, runner.DEPENDENCY_LOCK, (ROOT / runner.DEPENDENCY_LOCK).read_bytes())
    config_bytes = (ROOT / eda.CONFIG).read_bytes()
    schema = json.loads(config_bytes)['schema']['columns']
    rows = [
        (20, None, 'Sales', 0),
        (20, None, 'Sales', 1),
        (40, 'Private', 'Sales', 0),
        (60, 'Federal-gov', None, 1),
    ]
    frame = pd.DataFrame([
        [f'adult.data:{i:06d}', 'adult.data', i, age, workclass, 100 + i, 'HS-grad', 9,
         'Never-married', occupation, 'Not-in-family', 'White', 'Female' if i % 2 else 'Male',
         0, 0, 40, 'United-States', label]
        for i, (age, workclass, occupation, label) in enumerate(rows)
    ], columns=[*data_loader.METADATA_COLUMNS, *schema])
    train = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
    frozen = {}
    for path in eda.FROZEN_INPUTS:
        data = config_bytes if path == eda.CONFIG else path.encode('utf-8')
        write(root, path, data)
        frozen[path] = fingerprint(data)
    assignment = fingerprint(b'synthetic assignment')['sha256']
    summary = {
        'algorithm_version': '2.1', 'status': 'frozen', 'assignment_sha256': assignment,
        'integrity': dict.fromkeys(('record_coverage', 'profile_isolation', 'csv_roundtrip',
                                    'repeatability_after_shuffle'), True),
        'balance': {'passed': True, 'partitions': {'train': {'distinct_profiles': 3}}},
        'inputs': frozen, 'target_sizes': {'train': 4},
        'artefacts': {eda.TRAIN: fingerprint(train), 'data/processed/validation.csv': {}},
    }
    summary_bytes = json.dumps(summary, allow_nan=False).encode('utf-8')
    write(root, eda.SUMMARY, summary_bytes)
    write(root, eda.TRAIN, train)
    write(root, 'src/eda.py', b'synthetic loader provenance file')
    for module, summary_name, assignment_name in (
        (eda, 'APPROVED_SUMMARY_SHA256', 'APPROVED_ASSIGNMENT_SHA256'),
        (runner, 'SUMMARY_SHA256', 'ASSIGNMENT_SHA256'),
    ):
        monkeypatch.setattr(module, summary_name, fingerprint(summary_bytes)['sha256'])
        monkeypatch.setattr(module, assignment_name, assignment)
    monkeypatch.setattr(eda, 'EXPECTED_ROWS', 4)
    monkeypatch.setattr(eda, 'EXPECTED_PROFILES', 3)
    monkeypatch.setattr(runner, 'TRAIN_SHA256', fingerprint(train)['sha256'])
    monkeypatch.setattr(runner, 'EXPECTED_INPUT', {
        'rows': 4, 'fields': 18, 'predictors': 10, 'unique_record_ids': 4,
        'targets': {'0': 2, '1': 2}, 'distinct_profiles': 3,
        'missing_by_predictor': dict.fromkeys(runner.PREDICTORS, 0) | {'workclass': 2, 'occupation': 1},
        'rows_with_missing_predictors': 3,
        'missing_target_or_sensitive': {'income': 0, 'sex': 0, 'race': 0},
    })
    monkeypatch.setattr(runner, 'EXPECTED_WIDTHS', dict.fromkeys(runner.PREDICTORS, 1) | {
        'workclass': 3, 'occupation': 2,
    })
    return root


def forbidden(*args, **kwargs):
    pytest.fail('Unexpected data access or fitting')


def assert_clean(root):
    assert not any((root / path).exists() for path in runner.OUTPUTS)
    assert not list(root.glob('preprocessing_stage_*'))


def test_end_to_end_uses_only_verified_training_and_fits_once(synthetic_root, monkeypatch):
    root = synthetic_root
    train_path = root / eda.TRAIN
    train = train_path.read_bytes()
    assert list(train_path.parent.iterdir()) == [train_path]
    assert not (root / 'data/raw').exists()
    reads, fits, transforms = [], [], []
    open_path, read_csv = Path.open, pd.read_csv
    fit = pp.fit_preprocessor
    transform = pp.transform_preprocessor

    def tracked_open(path, mode='r', *args, **kwargs):
        if 'data' in path.parts and {'raw', 'processed'}.intersection(path.parts):
            assert path == train_path and mode == 'rb'
            reads.append(path)
        return open_path(path, mode, *args, **kwargs)

    def tracked_read_csv(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO) and source.getvalue() == train
        return read_csv(source, *args, **kwargs)

    def tracked_fit(frame):
        fits.append(frame.copy(deep=True))
        return fit(frame)

    def tracked_transform(fitted, frame):
        pd.testing.assert_frame_equal(frame, fits[0], check_exact=True)
        matrix = transform(fitted, frame)
        transforms.append(matrix)
        return matrix

    monkeypatch.setattr(Path, 'open', tracked_open)
    monkeypatch.setattr(pd, 'read_csv', tracked_read_csv)
    for function in ('prepare_dataset', 'read_raw_file', 'verify_raw_integrity'):
        monkeypatch.setattr(data_loader, function, forbidden)
    monkeypatch.setattr(split_persistence, 'verify', forbidden)
    monkeypatch.setattr(split_persistence_v21, 'verify', forbidden)
    monkeypatch.setattr(pp, 'fit_preprocessor', tracked_fit)
    monkeypatch.setattr(pp, 'transform_preprocessor', tracked_transform)
    report = runner.run_preprocessing(root, synthetic=True)
    assert reads == [train_path] and len(fits) == 1 and len(transforms) == 2
    for attr in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(transforms[0], attr), getattr(transforms[1], attr))
    assert fits[0]['income'].tolist() == [0, 1, 0, 1]
    assert fits[0]['sex'].tolist() == ['Male', 'Female', 'Male', 'Female']
    assert fits[0]['race'].tolist() == ['White'] * 4
    assert fits[0]['record_id'].tolist() == [f'adult.data:{i:06d}' for i in range(4)]
    assert report['input']['observed'] == report['input']['reference']
    assert report['input']['observed']['distinct_profiles'] == 3
    assert report['learned']['numerical']['medians'] == [30, 0, 0, 40]
    assert report['learned']['categorical']['vocabularies']['workclass'] == ['Federal-gov', 'Missing', 'Private']
    assert report['features']['ordered_names'][4:7] == [
        'categorical__workclass_Federal-gov', 'categorical__workclass_Missing', 'categorical__workclass_Private',
    ]
    assert report['metadata']['partition'] == 'train' and report['metadata']['fit_count'] == 1
    assert report['matrix']['shape'] == [4, 13]
    assert report['matrix']['format'] == 'csr' and report['matrix']['dtype'] == 'float64'
    assert report['matrix']['actual_nonzero'] == 28
    assert report['matrix']['stored_entries'] >= 28
    assert report['matrix']['density'] == pytest.approx(28 / 52)
    assert report['matrix']['total_array_bytes'] == sum(report['matrix']['array_bytes'].values())
    assert all(report['alignment'].values()) and all(report['verification'].values())
    assert report['metadata']['runtime_warnings']['records'] == []
    assert all(report['artefact']['reload'].values())
    assert report['artefact']['path'] == runner.ARTEFACT
    assert {k: report['artefact'][k] for k in ('bytes', 'sha256')} == fingerprint((root / runner.ARTEFACT).read_bytes())
    assert report['input_fingerprints'][eda.TRAIN] == fingerprint(train)
    data = (root / runner.REPORT).read_bytes()
    assert b'\r' not in data and data.endswith(b'\n')
    assert json.loads(data.decode('utf-8'), parse_constant=forbidden) == report
    assert set(report) == {
        'metadata', 'input_fingerprints', 'implementation_fingerprints', 'environment', 'input',
        'contract', 'learned', 'features', 'matrix', 'alignment', 'artefact', 'verification', 'limitations',
    }
    assert not list(root.glob('preprocessing_stage_*'))


@pytest.mark.parametrize(('path', 'message'), [
    (eda.SUMMARY, 'split summary fingerprint'), (eda.TRAIN, 'Training CSV fingerprint'),
])
def test_tampered_input_fails_before_parse_or_fit(synthetic_root, monkeypatch, path, message):
    root = synthetic_root
    target = root / path
    target.write_bytes(target.read_bytes() + b'\n')
    monkeypatch.setattr(pd, 'read_csv', forbidden)
    monkeypatch.setattr(pp, 'fit_preprocessor', forbidden)
    with pytest.raises(ValueError, match=message):
        runner.run_preprocessing(root, synthetic=True)
    assert_clean(root)


def test_wrong_declared_training_reference_rejected_before_loader(synthetic_root, monkeypatch):
    monkeypatch.setattr(runner, 'TRAIN_SHA256', '0' * 64)
    monkeypatch.setattr(eda, 'load_training', forbidden)
    with pytest.raises(ValueError, match='assignment or training fingerprint'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize('key', ['rows', 'targets', 'distinct_profiles', 'missing_by_predictor',
                                'rows_with_missing_predictors'])
def test_input_reconciliation_fails_before_fit(synthetic_root, monkeypatch, key):
    monkeypatch.setitem(runner.EXPECTED_INPUT, key, None)
    monkeypatch.setattr(pp, 'fit_preprocessor', forbidden)
    with pytest.raises(ValueError, match=key):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize('output', runner.OUTPUTS)
def test_existing_output_rejected_before_loading(synthetic_root, monkeypatch, output):
    write(synthetic_root, output, b'owner output')
    monkeypatch.setattr(eda, 'load_training', forbidden)
    with pytest.raises(FileExistsError, match=Path(output).name):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert (synthetic_root / output).read_bytes() == b'owner output'
    assert not (synthetic_root / next(path for path in runner.OUTPUTS if path != output)).exists()
    assert not list(synthetic_root.glob('preprocessing_stage_*'))


def test_bad_feature_count_rejected(synthetic_root, monkeypatch):
    monkeypatch.setitem(runner.EXPECTED_WIDTHS, 'workclass', 42)
    with pytest.raises(ValueError, match='feature counts mismatch'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize(('change', 'message'), [
    ('dense', 'matrix format'), ('nonfinite', 'matrix format'), ('reorder', 'row alignment'),
    ('indicator', 'Categorical indicators'),
])
def test_invalid_matrix_rejected(synthetic_root, monkeypatch, change, message):
    transform = pp.transform_preprocessor

    def changed(fitted, frame):
        matrix = transform(fitted, frame)
        if change == 'dense':
            return matrix.toarray()
        if change == 'reorder':
            return matrix[::-1]
        if change == 'indicator':
            matrix.data[np.flatnonzero(matrix.indices >= 4)[0]] = 2
        else:
            matrix.data[0] = np.inf
        return matrix

    monkeypatch.setattr(pp, 'transform_preprocessor', changed)
    with pytest.raises(ValueError, match=message):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize(('key', 'value'), [('medians', np.nan), ('variances', -1), ('scales', 0)])
def test_invalid_learned_numerical_parameters_rejected(synthetic_root, monkeypatch, key, value):
    parameters = runner._fitted_parameters

    def changed(fitted):
        result = parameters(fitted)
        result['numerical'][key][0] = value
        return result

    monkeypatch.setattr(runner, '_fitted_parameters', changed)
    with pytest.raises(ValueError, match='Invalid learned numerical'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


def test_wrong_learned_vocabulary_rejected(synthetic_root, monkeypatch):
    parameters = runner._fitted_parameters

    def changed(fitted):
        result = parameters(fitted)
        result['categorical']['vocabularies']['workclass'][0] = 'Wrong'
        return result

    monkeypatch.setattr(runner, '_fitted_parameters', changed)
    with pytest.raises(ValueError, match='Learned vocabulary mismatch'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


def test_frame_mutation_detected_before_publication(synthetic_root, monkeypatch):
    fit = pp.fit_preprocessor

    def mutate(frame):
        frame['income'] = 1
        return fit(frame)

    monkeypatch.setattr(pp, 'fit_preprocessor', mutate)
    with pytest.raises(AssertionError, match='income'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize(('failure', 'error', 'message'), [
    ('serialize', OSError, 'injected serialization failure'),
    ('reload', EOFError, ''),
    ('parameters', ValueError, 'learned parameters differ'),
    ('matrix', ValueError, 'Reloaded CSR matrix differs'),
    ('json', ValueError, 'Out of range float'),
    ('sections', ValueError, 'Invalid preprocessing report sections'),
])
def test_staging_failure_cleans_outputs(synthetic_root, monkeypatch, failure, error, message):
    if failure == 'serialize':
        def fail(_, stream):
            stream.write(b'partial')
            raise OSError('injected serialization failure')
        monkeypatch.setattr(pp.joblib, 'dump', fail)
    elif failure in ('reload', 'parameters'):
        save = pp.save_preprocessor
        load = pp.load_trusted_preprocessor

        def corrupt(fitted, path):
            save(fitted, path)
            path.write_bytes(b'')

        def altered(path):
            fitted = load(path)
            fitted.named_transformers_['numerical']['scaler'].mean_[0] += 1
            return fitted

        if failure == 'reload':
            monkeypatch.setattr(pp, 'save_preprocessor', corrupt)
        else:
            monkeypatch.setattr(pp, 'load_trusted_preprocessor', altered)
    elif failure == 'matrix':
        load = pp.load_trusted_preprocessor
        transform = pp.transform_preprocessor
        restored = []

        def track(path):
            fitted = load(path)
            restored.append(fitted)
            return fitted

        def alter(fitted, frame):
            matrix = transform(fitted, frame)
            if restored and fitted is restored[0]:
                matrix.data[0] = np.nextafter(matrix.data[0], np.inf)
            return matrix

        monkeypatch.setattr(pp, 'load_trusted_preprocessor', track)
        monkeypatch.setattr(pp, 'transform_preprocessor', alter)
    else:
        build = runner._build_report

        def invalid_report(*args):
            report = build(*args)
            if failure == 'json':
                report['matrix']['density'] = np.nan
            else:
                del report['alignment']
            return report

        monkeypatch.setattr(runner, '_build_report', invalid_report)
    with pytest.raises(error, match=message):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize('failure', ['partial_copy', 'fingerprint', 'destination_collision'])
def test_publication_failure_rolls_back_only_owned_files(synthetic_root, monkeypatch, failure):
    root = synthetic_root
    existing = root / 'outputs/metrics/keep.txt'
    write(root, 'outputs/metrics/keep.txt', b'existing file')
    copy = runner.shutil.copyfileobj
    destination = root / runner.REPORT
    artefact = root / runner.ARTEFACT

    def copy_with_failure(source, output):
        path = Path(output.name)
        if path == artefact and failure == 'destination_collision':
            copy(source, output)
            write(root, runner.REPORT, b'destination appeared after preflight')
            return
        if path == destination:
            assert artefact.stat().st_size > 0
            if failure == 'partial_copy':
                output.write(b'partial')
                raise OSError('injected copy failure')
            if failure == 'fingerprint':
                output.write(b'wrong bytes')
                return
        copy(source, output)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', copy_with_failure)
    errors = {'partial_copy': (OSError, 'injected copy failure'),
              'fingerprint': (ValueError, 'Published preprocessing fingerprint mismatch'),
              'destination_collision': (FileExistsError, '')}
    error, message = errors[failure]
    with pytest.raises(error, match=message):
        runner.run_preprocessing(root, synthetic=True)
    if failure == 'destination_collision':
        assert destination.read_bytes() == b'destination appeared after preflight'
        assert not artefact.exists()
    else:
        assert_clean(root)
    assert existing.read_bytes() == b'existing file'
    assert not list(root.glob('preprocessing_stage_*'))


def test_report_provenance_matrix_and_runtime_warning(synthetic_root, monkeypatch):
    fit = pp.fit_preprocessor

    def emit_warning(frame):
        warnings.warn('synthetic preprocessing warning', RuntimeWarning, stacklevel=2)
        return fit(frame)

    monkeypatch.setattr(pp, 'fit_preprocessor', emit_warning)
    before = datetime.now(timezone.utc)
    report = runner.run_preprocessing(synthetic_root, synthetic=True)
    metadata = report['metadata']
    started = datetime.fromisoformat(metadata['execution_started_utc'])
    assert started.utcoffset() == timedelta(0)
    assert before <= started <= datetime.now(timezone.utc)
    assert (metadata['phase'], metadata['execution_mode']) == ('P02.3-R01', 'synthetic')
    git = metadata['git']
    assert git['accepted_checkpoint'] == 'f8c27d6fcdd1ad469e3070c700bfe6da38815189'
    assert git['head_verified'] is True and len(git['source_checkout_head']) == 40
    assert git['matches_accepted_checkpoint'] == (git['source_checkout_head'] == git['accepted_checkpoint'])
    provenance = metadata['fingerprint_provenance']
    declared = provenance['declared_sha256']
    for key, path in (('split_summary', eda.SUMMARY), ('training_csv', eda.TRAIN)):
        assert declared[key] == fingerprint((synthetic_root / path).read_bytes())['sha256']
        assert report['input_fingerprints'][path]['sha256'] == declared[key]
    assert declared['assignment'] == metadata['assignment_sha256']
    assert provenance['assignment_file_rehashed'] is False
    assert provenance['assignment_verification'] == 'declaration authenticated by pinned split summary'
    assert 'input_fingerprints' in provenance['recomputed_file_fingerprints']
    lock = report['environment']['dependency_lock']
    assert lock == {
        'path': runner.DEPENDENCY_LOCK, **fingerprint((synthetic_root / runner.DEPENDENCY_LOCK).read_bytes()),
        'verification': 'installed_versions_match_lock', 'packages_checked': 22,
    }

    matrix = report['matrix']
    assert matrix['density_definition'] == 'actual_nonzero / (rows * columns)'
    assert matrix['indices_dtype'] == matrix['indptr_dtype'] == 'int32'
    assert matrix['equivalent_dense_float64_bytes'] == 416
    assert all(report['alignment'][key] is True for key in (
        'observations_preserved', 'record_order_verified', 'target_alignment_verified',
        'sensitive_alignment_verified', 'provenance_alignment_verified',
    ))
    verification = report['verification']
    assert verification['ordered_feature_names_unique'] is True
    assert metadata['data_access'] == {
        'record_scope': 'synthetic_training_only', 'record_files_read': [eda.TRAIN],
        'raw_validation_or_protected_test_records_read': False,
    }
    assert metadata['runtime_warnings']['records'] == [
        {'category': 'RuntimeWarning', 'message': 'synthetic preprocessing warning'},
    ]
    assert 'Test-suite' in metadata['runtime_warnings']['scope']
    assert any('compatible dependency' in item for item in report['limitations'])
    assert any('partition authorization' in item for item in report['limitations'])
    assert any('authenticate training provenance' in item for item in report['limitations'])
    assert json.loads((synthetic_root / runner.REPORT).read_bytes()) == report


def test_dependency_mismatch_rejected_before_loading(synthetic_root, monkeypatch):
    lock = synthetic_root / runner.DEPENDENCY_LOCK
    lock.write_bytes(lock.read_bytes().replace(b'numpy==1.26.4', b'numpy==0.0.0'))
    monkeypatch.setattr(eda, 'load_training', forbidden)
    monkeypatch.setattr(pp, 'fit_preprocessor', forbidden)
    with pytest.raises(ValueError, match='Locked dependency version mismatch: numpy'):
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert_clean(synthetic_root)


@pytest.mark.parametrize('path', [
    'metadata.fingerprint_provenance.declared_sha256.assignment',
    'environment.dependency_lock.sha256',
    'matrix.indices_dtype',
    'matrix.array_bytes.indptr',
    'artefact.sha256',
    'artefact.reload.csr_arrays_exact',
])
def test_missing_mandatory_nested_field_prevents_publication(synthetic_root, monkeypatch, path):
    build = runner._build_report

    def incomplete(*args):
        report = build(*args)
        parent = report
        *sections, field = path.split('.')
        for section in sections:
            parent = parent[section]
        del parent[field]
        return report

    monkeypatch.setattr(runner, '_build_report', incomplete)
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises(ValueError, match=r'Missing mandatory preprocessing report field: ') as error:
        runner.run_preprocessing(synthetic_root, synthetic=True)
    assert str(error.value).endswith(f'{path}.')
    assert_clean(synthetic_root)
