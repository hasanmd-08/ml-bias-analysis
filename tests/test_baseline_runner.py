"""Synthetic integrity, execution and publication tests for the baseline runner."""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning

from src import baseline_model as model, baseline_runner as runner, data_loader, eda
from src import preprocessing as pp, preprocessing_runner as prep, split_persistence_v21
from test_preprocessing_runner import fingerprint, synthetic_root, write


def forbid(*args, **kwargs):
    pytest.fail('Unexpected record access, fit or publication')


def authenticate_validation(root, monkeypatch, payload, *, declared=None):
    summary = json.loads((root / eda.SUMMARY).read_bytes())
    summary['target_sizes']['validation'] = 2
    summary['balance']['partitions']['validation'] = {'distinct_profiles': 2}
    summary['artefacts'][runner.VALIDATION] = fingerprint(payload) if declared is None else declared
    encoded = json.dumps(summary, allow_nan=False).encode('utf-8')
    write(root, eda.SUMMARY, encoded)
    write(root, runner.VALIDATION, payload)
    identity = fingerprint(encoded)['sha256']
    monkeypatch.setattr(eda, 'APPROVED_SUMMARY_SHA256', identity)
    monkeypatch.setattr(prep, 'SUMMARY_SHA256', identity)


@pytest.fixture
def root(synthetic_root, monkeypatch):
    root = synthetic_root
    # Synthetic training comes from the accepted Stage 05 fixture.
    source = (root / eda.TRAIN).read_bytes().decode('utf-8').splitlines()
    rows = [source[1].split(','), source[2].split(',')]
    for i, row in enumerate(rows):
        row[:5] = [f'adult.test:{i:06d}', 'adult.test', str(i), str(70 + 5 * i), 'State-gov']
    validation = ('\n'.join([source[0], *[','.join(row) for row in rows]]) + '\n').encode()
    authenticate_validation(root, monkeypatch, validation)
    monkeypatch.setattr(runner, 'VALIDATION_ROWS', 2)
    monkeypatch.setattr(runner, 'VALIDATION_PROFILES', 2)
    prep.run_preprocessing(root, synthetic=True)
    for name, path in (('PREPROCESSOR_ID', prep.ARTEFACT), ('PREPROCESSING_REPORT_ID', prep.REPORT)):
        monkeypatch.setattr(runner, name, fingerprint((root / path).read_bytes()))
    return root


def assert_clean(root):
    assert not any((root / rel).exists() for rel in runner.OUTPUTS)
    assert not list(root.glob('baseline_stage_*'))


def test_end_to_end_verified_partitions_fit_order_and_publication(root, monkeypatch):
    partitions = [root / name for name in (eda.TRAIN, runner.VALIDATION)]
    contents = [path.read_bytes() for path in partitions]
    assert sorted(partitions[0].parent.iterdir()) == sorted(partitions)
    assert not (root / 'data/raw').exists()
    events, consumed = [], []
    original_open, read_csv, fit = Path.open, pd.read_csv, LogisticRegression.fit
    transform = pp.transform_preprocessor

    def open_record(path, mode='r', *args, **kwargs):
        if 'data' in path.parts and {'raw', 'processed'}.intersection(path.parts):
            assert path in partitions and mode == 'rb'
            events.append(path.name)
        return original_open(path, mode, *args, **kwargs)

    def parse(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO) and source.getvalue() in contents
        return read_csv(source, *args, **kwargs)

    def train(self, matrix, target, **kwargs):
        assert not kwargs
        assert events == ['train.csv']
        assert matrix.shape == (4, 13)
        np.testing.assert_array_equal(target, [0, 1, 0, 1])
        fitted = fit(self, matrix, target)
        events.append('fit completed')
        return fitted

    def observed_transform(fitted, frame):
        before = frame.copy(deep=True)
        result = transform(fitted, frame)
        pd.testing.assert_frame_equal(frame, before, check_exact=True)
        consumed.append((before, result))
        return result

    monkeypatch.setattr(Path, 'open', open_record)
    monkeypatch.setattr(pd, 'read_csv', parse)
    monkeypatch.setattr(LogisticRegression, 'fit', train)
    monkeypatch.setattr(pp, 'fit_preprocessor', forbid)
    monkeypatch.setattr(ColumnTransformer, 'fit', forbid)
    monkeypatch.setattr(ColumnTransformer, 'fit_transform', forbid)
    monkeypatch.setattr(pp, 'transform_preprocessor', observed_transform)
    for name in ('prepare_dataset', 'read_raw_file', 'verify_raw_integrity'):
        monkeypatch.setattr(data_loader, name, forbid)
    monkeypatch.setattr(split_persistence_v21, 'verify', forbid)
    result = runner.run_baseline(root, synthetic=True)
    assert events == ['train.csv', 'fit completed', 'validation.csv']
    assert [matrix.shape for _, matrix in consumed] == [(4, 13), (2, 13)]
    held, matrix = consumed[1]
    assert held['record_id'].tolist() == ['adult.test:000000', 'adult.test:000001']
    assert held['income'].tolist() == [0, 1] and held['sex'].tolist() == ['Male', 'Female']
    assert held['race'].tolist() == ['White', 'White'] and held['source_row_number'].tolist() == [0, 1]
    assert matrix[:, 4:7].nnz == 0
    report = result['report']
    assert report['metadata']['execution_mode'] == 'synthetic' and report['metadata']['phase'] == 'B01'
    assert report['preprocessing']['validation_unknown_counts']['workclass'] == 2
    assert report['training']['fit_count'] == 1 and report['training']['observed']['distinct_profiles'] == 3
    assert list(report['learned_parameters']['coefficients']) == report['preprocessing']['ordered_features']
    assert report['evaluation']['train']['actual_counts'] == {'0': 2, '1': 2}
    assert report['evaluation']['validation']['actual_counts'] == {'0': 1, '1': 1}
    assert report['validation'] == {
        'observed': {'rows': 2, 'distinct_profiles': 2, 'unique_record_ids': 2,
                     'actual_counts': {'0': 1, '1': 1}, 'record_id_overlap': 0, 'profile_overlap': 0},
        'reference': {'rows': 2, 'distinct_profiles': 2, 'unique_record_ids': 2,
                      'record_id_overlap': 0, 'profile_overlap': 0},
    }
    assert all(report['artefact']['reload'].values())
    assert all(all(flags.values()) for flags in report['alignment'].values())
    assert result['published'] == {p: fingerprint((root / p).read_bytes()) for p in runner.OUTPUTS}
    raw = (root / runner.REPORT).read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw
    assert json.loads(raw.decode('utf-8'), parse_constant=forbid) == report
    assert not list(root.glob('baseline_stage_*'))


@pytest.mark.parametrize(('relative', 'message'), [
    (eda.SUMMARY, 'split summary fingerprint'), (eda.TRAIN, 'Training CSV fingerprint'),
    (runner.VALIDATION, 'Validation CSV fingerprint'),
    (prep.ARTEFACT, 'Preprocessor artefact fingerprint'), (prep.REPORT, 'Preprocessing report fingerprint'),
])
def test_bad_fingerprints_stop_before_affected_parse_or_deserialization(root, monkeypatch, relative, message):
    path = root / relative
    path.write_bytes(path.read_bytes() + b'\n')
    if relative in (eda.SUMMARY, eda.TRAIN):
        monkeypatch.setattr(pd, 'read_csv', forbid)
        monkeypatch.setattr(model, 'fit_model', forbid)
    elif relative == runner.VALIDATION:
        parse = pd.read_csv
        expected = (root / eda.TRAIN).read_bytes()

        def training_only(source, *args, **kwargs):
            assert source.getvalue() == expected
            return parse(source, *args, **kwargs)

        monkeypatch.setattr(pd, 'read_csv', training_only)
    else:
        monkeypatch.setattr(pp, 'load_trusted_preprocessor', forbid)
        monkeypatch.setattr(model, 'fit_model', forbid)
    with pytest.raises(ValueError, match=message):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


@pytest.mark.parametrize(('change', 'message'), [
    ('declaration', 'Invalid declared validation identity'),
    ('record', 'record-ID overlap'), ('profile', 'predictor-profile overlap'),
    ('target', 'binary target mismatch'), ('columns', 'schema mismatch'),
])
def test_restricted_validation_rejects_invalid_metadata_or_rows(root, monkeypatch, change, message):
    data = (root / runner.VALIDATION).read_bytes()
    declared = None
    if change == 'record':
        data = data.replace(b'adult.test:000000,adult.test,0', b'adult.data:000000,adult.data,0', 1)
    elif change == 'profile':
        data = data.replace(b',70,State-gov,', b',20,,', 1)
    elif change == 'target':
        data = data.replace(b'United-States,0\n', b'United-States,256\n', 1)
    elif change == 'columns':
        data = data.replace(b',fnlwgt,', b',weight,', 1)
    else:
        declared = {'sha256': 'invalid', 'bytes': len(data)}
    authenticate_validation(root, monkeypatch, data, declared=declared)
    training, config, inputs = prep._load_verified_training(root)
    if change == 'declaration':
        monkeypatch.setattr(pd, 'read_csv', forbid)
    with pytest.raises(ValueError, match=message):
        runner.load_validation(root, training, config, inputs)
    assert_clean(root)


@pytest.mark.parametrize('path', runner.OUTPUTS)
def test_preexisting_destination_blocks_record_loading(root, monkeypatch, path):
    write(root, path, b'owner file')
    monkeypatch.setattr(prep, '_load_verified_training', forbid)
    with pytest.raises(FileExistsError, match=Path(path).name):
        runner.run_baseline(root, synthetic=True)
    assert (root / path).read_bytes() == b'owner file'


def test_convergence_failure_blocks_validation_and_publication(root, monkeypatch):
    fit = LogisticRegression.fit

    def warn(self, *args):
        warnings.warn('synthetic convergence warning', ConvergenceWarning)
        return fit(self, *args)

    monkeypatch.setattr(LogisticRegression, 'fit', warn)
    monkeypatch.setattr(runner, 'load_validation', forbid)
    with pytest.raises(RuntimeError, match='convergence failure'):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


@pytest.mark.parametrize(('case', 'error', 'message'), [
    ('serialize', OSError, 'synthetic write failure'), ('corrupt', EOFError, ''),
    ('reload_state', ValueError, 'fitted model differs'),
    ('reload_predictions', ValueError, 'predictions differ: validation'),
    ('missing', ValueError, 'Incomplete baseline report section: artefact.reload'),
    ('marginals', ValueError, 'Inconsistent baseline partition report: validation'),
    ('nonfinite', ValueError, 'Out of range float'),
])
def test_staging_failure_cleans_temporary_outputs(root, monkeypatch, case, error, message):
    if case == 'serialize':
        def fail(_, stream):
            stream.write(b'partial')
            raise OSError('synthetic write failure')
        monkeypatch.setattr(model.joblib, 'dump', fail)
    elif case == 'corrupt':
        save = model.save_model

        def corrupt(fitted, path, width):
            save(fitted, path, width)
            path.write_bytes(b'')

        monkeypatch.setattr(model, 'save_model', corrupt)
    elif case == 'reload_state':
        load = model.load_trusted_model

        def alter(path, count):
            restored = load(path, count)
            restored.coef_[0, 0] += 1
            return restored

        monkeypatch.setattr(model, 'load_trusted_model', alter)
    elif case == 'reload_predictions':
        predict = model.predict
        applications = []

        def altered(fitted, matrix):
            probabilities, labels = predict(fitted, matrix)
            applications.append(matrix.shape)
            if len(applications) == 4:
                probabilities[0] = np.nextafter(probabilities[0], 1)
            return probabilities, labels

        monkeypatch.setattr(model, 'predict', altered)
    else:
        write_report = runner._write_report

        def altered_report(path, report):
            if case == 'missing':
                del report['artefact']['reload']['training_predictions_exact']
            elif case == 'marginals':
                report['evaluation']['validation']['actual_counts'] = {'0': 2, '1': 0}
            else:
                report['limitations'].append(np.nan)
            return write_report(path, report)

        monkeypatch.setattr(runner, '_write_report', altered_report)
    with pytest.raises(error, match=message):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


@pytest.mark.parametrize('case', ['collision', 'copy_error', 'fingerprint'])
def test_publication_rollback_preserves_unrelated_files(root, monkeypatch, case):
    write(root, 'outputs/metrics/keep.txt', b'preserved')
    copy = runner.shutil.copyfileobj
    report = root / runner.REPORT
    artefact = root / runner.ARTEFACT

    def altered(source, destination):
        path = Path(destination.name)
        if path == artefact and case == 'collision':
            copy(source, destination)
            with report.open('xb') as owner:
                owner.write(b'colliding owner file')
        elif path == report:
            assert artefact.is_file()
            destination.write(b'partial report')
            if case == 'copy_error':
                raise OSError('synthetic copy failure')
        else:
            copy(source, destination)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', altered)
    error, message = {'collision': (FileExistsError, ''), 'copy_error': (OSError, 'synthetic copy'),
                      'fingerprint': (ValueError, 'Published baseline fingerprint mismatch')}[case]
    with pytest.raises(error, match=message):
        runner.run_baseline(root, synthetic=True)
    if case == 'collision':
        assert report.read_bytes() == b'colliding owner file' and not artefact.exists()
    else:
        assert_clean(root)
    assert (root / 'outputs/metrics/keep.txt').read_bytes() == b'preserved'
    assert not list(root.glob('baseline_stage_*'))


@pytest.mark.parametrize(('head', 'inherited', 'verified'), [
    (runner.CHECKPOINT, False, True),
    ('0' * 40, True, False),
    (None, True, False),
])
def test_stage_git_provenance_is_truthful_for_synthetic_run(root, monkeypatch, head, inherited, verified):
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': head, 'head_verified': inherited})
    provenance = runner.run_baseline(root, synthetic=True)['report']['provenance']
    assert provenance['accepted_checkpoint'] == runner.CHECKPOINT
    assert provenance['source_checkout_head'] == head and provenance['head_verified'] is verified


@pytest.mark.parametrize('head', ['0' * 40, None])
def test_production_checkout_mismatch_stops_before_loading(root, monkeypatch, head):
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': head, 'head_verified': True})
    monkeypatch.setattr(prep, '_load_verified_training', forbid)
    with pytest.raises(ValueError, match='Baseline execution checkout mismatch'):
        runner.run_baseline(root)
    assert_clean(root)


def test_matching_production_checkpoint_reaches_training_gate(root, monkeypatch):
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': runner.CHECKPOINT, 'head_verified': False})

    def stop_without_loading(path):
        assert path == root
        raise RuntimeError('synthetic stop at training gate')

    monkeypatch.setattr(prep, '_load_verified_training', stop_without_loading)
    with pytest.raises(RuntimeError, match='synthetic stop at training gate'):
        runner.run_baseline(root)
    assert_clean(root)


@pytest.mark.parametrize(('path', 'value', 'message'), [
    ('metadata.schema_version', 2, 'report metadata'),
    ('metadata.execution_started_utc', '2026-12-02T12:00:00', 'report metadata'),
    ('metadata.phase', 'B02', 'report metadata'),
    ('provenance.head_verified', False, 'report checkout verification'),
    ('evaluation.validation.metrics.accuracy.value', 1.1, 'metric report: validation.accuracy'),
    ('evaluation.validation.metrics.accuracy.value', 0.125, 'metric report: validation.accuracy'),
    ('evaluation.validation.metrics.average_precision.value', -0.1, 'metric report: validation.average_precision'),
    ('evaluation.validation.metrics.roc_auc.status', 'requires_both_classes', 'metric report: validation.roc_auc'),
    ('evaluation.validation.metrics.log_loss.value', -0.1, 'metric report: validation.log_loss'),
    ('evaluation.validation.metrics.log_loss.value', np.inf, 'metric report: validation.log_loss'),
    ('model_contract.parameters.C', 2.0, 'feature or model contract'),
    ('model_contract.sample_weight', 'weighted', 'feature or model contract'),
    ('training.fit_seconds', np.nan, 'feature or model contract'),
    ('training.iterations', [1001], 'feature or model contract'),
    ('learned_parameters.intercept', [np.inf], 'feature or model contract'),
    ('prediction_contract.threshold', 0.6, 'feature or model contract'),
    ('prediction_contract.tie_class', 0, 'feature or model contract'),
    ('artefact.reload.validation_predictions_exact', False, 'artefact or verification evidence'),
    ('artefact.bytes', 0, 'artefact or verification evidence'),
    ('preprocessing.transform_only', False, 'report preprocessing contract'),
    ('preprocessing.fitted_state_unchanged', False, 'report preprocessing contract'),
    ('verification.input_integrity', False, 'artefact or verification evidence'),
    ('input_fingerprints.assignment_file_rehashed', True, 'declared or recomputed input identities'),
    ('matrices.validation.array_bytes.indices', 12, 'partition report: validation'),
    ('matrices.validation.indices_dtype', 'float64', 'partition report: validation'),
    ('matrices.validation.density_definition', 'stored_entries / rows', 'partition report: validation'),
    ('validation.observed.distinct_profiles', 1, 'validation observed/reference counts'),
    ('validation.observed.unique_record_ids', 1, 'validation observed/reference counts'),
    ('validation.observed.rows', 3, 'validation observed/reference counts'),
    ('validation.observed.record_id_overlap', 1, 'validation observed/reference counts'),
    ('validation.observed.profile_overlap', 1, 'validation observed/reference counts'),
    ('validation.observed.actual_counts', {'0': 2, '1': 0}, 'partition report: validation'),
])
def test_semantically_invalid_report_never_publishes(root, monkeypatch, path, value, message):
    write_report = runner._write_report
    monkeypatch.setattr(prep, '_git_identity',
                        lambda: {'source_checkout_head': runner.CHECKPOINT, 'head_verified': False})

    def alter(path_on_disk, report):
        node = report
        *sections, field = path.split('.')
        for section in sections:
            node = node[section]
        node[field] = value
        return write_report(path_on_disk, report)

    monkeypatch.setattr(runner, '_write_report', alter)
    monkeypatch.setattr(runner, '_publish', forbid)
    with pytest.raises(ValueError, match=message):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


def test_false_production_checkout_attestation_is_rejected_in_report(root, monkeypatch):
    write_report = runner._write_report
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': '0' * 40, 'head_verified': True})

    def alter(path, report):
        report['metadata'].update(execution_mode='production', phase='B02')
        return write_report(path, report)

    monkeypatch.setattr(runner, '_write_report', alter)
    monkeypatch.setattr(runner, '_publish', forbid)
    with pytest.raises(ValueError, match='Stage 06 report checkout verification'):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


def test_incorrect_undefined_metric_reason_never_publishes(root, monkeypatch):
    write_report = runner._write_report

    def alter(path, report):
        evaluation = model.evaluate([0, 1], [0.1, 0.2], [0, 0])
        assert evaluation['metrics']['precision']['status'] == 'no_predicted_positives'
        evaluation['metrics']['precision']['status'] = 'no_actual_positives'
        report['evaluation']['validation'] = evaluation
        return write_report(path, report)

    monkeypatch.setattr(runner, '_write_report', alter)
    monkeypatch.setattr(runner, '_publish', forbid)
    with pytest.raises(ValueError, match='metric report: validation.precision'):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)


@pytest.mark.parametrize(('partition', 'change', 'error', 'message'), [
    ('train', 'order', ValueError, 'row alignment'),
    ('validation', 'order', ValueError, 'row alignment'),
    ('train', 'sex', AssertionError, 'sex'),
    ('validation', 'source_file', AssertionError, 'source_file'),
])
def test_alignment_failure_blocks_publication(root, monkeypatch, partition, change, error, message):
    transform = pp.transform_preprocessor

    def altered(fitted, frame):
        matrix = transform(fitted, frame)
        if len(frame) == (4 if partition == 'train' else 2):
            if change == 'order':
                return matrix[::-1]
            frame[change] = 'mutated'
        return matrix

    monkeypatch.setattr(pp, 'transform_preprocessor', altered)
    monkeypatch.setattr(runner, '_publish', forbid)
    with pytest.raises(error, match=message):
        runner.run_baseline(root, synthetic=True)
    assert_clean(root)
