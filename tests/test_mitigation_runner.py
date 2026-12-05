import csv
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src import baseline_model as model, baseline_runner as baseline, data_loader, eda, mitigation
from src import fairness_runner as fairness, mitigation_runner as runner, preprocessing as pp, preprocessing_runner as prep
from test_baseline_runner import root  # pytest fixture
from test_fairness_runner import prepared  # pytest fixture
from test_preprocessing_runner import forbidden, synthetic_root as base_synthetic_root


@pytest.fixture
def synthetic_root(base_synthetic_root, monkeypatch):
    """Reuse the baseline fixture with a positive, non-independent 2×2 table."""
    root = base_synthetic_root
    train = root / eda.TRAIN
    header, *rows = list(csv.reader(io.StringIO(train.read_text(encoding='utf-8'))))
    index = header.index('sex')
    rows[2][index], rows[3][index] = 'Female', 'Male'
    for i, source in enumerate(rows[:2], 4):
        row = source.copy()
        row[0], row[2] = f'adult.data:{i:06d}', str(i)
        rows.append(row)
    payload = io.StringIO()
    csv.writer(payload, lineterminator='\n').writerows([header, *rows])
    train.write_bytes(payload.getvalue().encode('utf-8'))
    identity = eda.fingerprint(train)
    split = root / eda.SUMMARY
    summary = json.loads(split.read_bytes())
    summary['artefacts'][eda.TRAIN] = identity
    summary['target_sizes']['train'] = 6
    split.write_bytes(json.dumps(summary).encode('utf-8'))
    digest = eda.fingerprint(split)['sha256']
    monkeypatch.setattr(eda, 'APPROVED_SUMMARY_SHA256', digest)
    monkeypatch.setattr(eda, 'EXPECTED_ROWS', 6)
    monkeypatch.setattr(prep, 'SUMMARY_SHA256', digest)
    monkeypatch.setattr(prep, 'TRAIN_SHA256', identity['sha256'])
    monkeypatch.setattr(prep, 'EXPECTED_INPUT', prep.EXPECTED_INPUT | {
        'rows': 6, 'unique_record_ids': 6, 'targets': {'0': 3, '1': 3}, 'rows_with_missing_predictors': 5,
        'missing_by_predictor': prep.EXPECTED_INPUT['missing_by_predictor'] | {'workclass': 4},
    })
    return root


@pytest.fixture
def fixture_root(prepared, monkeypatch):
    # Carry only the comparison references consumed by mitigation.
    # No comparative fairness scoring is needed to prepare a fixture.
    path = prepared / fairness.REPORT
    path.write_bytes(json.dumps({
        'metadata': {'execution_mode': 'synthetic'},
        'input_fingerprints': {'files': {baseline.REPORT: fairness.BASELINE_IDS[baseline.REPORT]},
                               'validation_declaration': fairness.VALIDATION_ID,
                               'assignment_declaration': prep.ASSIGNMENT_SHA256},
    }).encode('utf-8'))
    monkeypatch.setattr(runner, 'FAIRNESS_ID', eda.fingerprint(path))
    return prepared


def assert_clean(root):
    assert not any((root / path).exists() for path in runner.OUTPUTS)
    assert not list(root.glob('mitigation_stage_*'))


def test_synthetic_end_to_end_fits_before_validation_and_evaluates_unweighted(fixture_root, monkeypatch):
    root = fixture_root
    validation = root / baseline.VALIDATION
    data = validation.read_bytes()
    validation.unlink()
    original_open, original_fit = Path.open, LogisticRegression.fit
    trusted_classifier, trusted_preprocessor = model.load_trusted_model, pp.load_trusted_preprocessor
    original_reweigh, original_evaluate = mitigation.reweigh, model.evaluate
    original_validation = baseline.load_validation
    events = []

    def guarded_open(path, *args, **kwargs):
        if ('data' in path.parts and {'raw', 'processed'}.intersection(path.parts)) or path.name == 'split_indices.json':
            assert path in (root / eda.TRAIN, validation)
            events.append(('file', path.name))
        return original_open(path, *args, **kwargs)

    def reweigh(sex, target):
        assert not validation.exists()
        events.append(('weights', len(sex)))
        return original_reweigh(sex, target)

    def fit(self, x, y, *, sample_weight):
        assert not validation.exists()
        np.testing.assert_array_equal(y, [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(sample_weight, [.75, .75, 1.5, 1.5, .75, .75])
        result = original_fit(self, x, y, sample_weight=sample_weight)
        events.append(('fit', x.shape[0]))
        return result

    def load_validation(path, *args):
        assert path == root and ('fit', 6) in events and not validation.exists()
        validation.write_bytes(data)
        return original_validation(path, *args)

    def load_model(path, count):
        assert path.is_relative_to(root) and path.name == Path(runner.ARTEFACT).name
        assert any(p.startswith('mitigation_stage_') for p in path.parts)
        return trusted_classifier(path, count)

    def load_preprocessor(path):
        assert path == root / prep.ARTEFACT
        return trusted_preprocessor(path)

    def evaluate(target, probabilities, predictions):
        result = original_evaluate(target, probabilities, predictions)
        assert result['metrics']['accuracy']['value'] == float(np.mean(np.asarray(target) == predictions))
        events.append(('evaluate', len(target)))
        return result

    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(LogisticRegression, 'fit', fit)
    monkeypatch.setattr(mitigation, 'reweigh', reweigh)
    monkeypatch.setattr(baseline, 'load_validation', load_validation)
    monkeypatch.setattr(model, 'load_trusted_model', load_model)
    monkeypatch.setattr(pp, 'load_trusted_preprocessor', load_preprocessor)
    monkeypatch.setattr(model, 'evaluate', evaluate)
    monkeypatch.setattr(pp, 'fit_preprocessor', forbidden)
    monkeypatch.setattr(ColumnTransformer, 'fit', forbidden)
    monkeypatch.setattr(ColumnTransformer, 'fit_transform', forbidden)
    for name in ('read_raw_file', 'prepare_dataset', 'verify_raw_integrity'):
        monkeypatch.setattr(data_loader, name, forbidden)
    result = runner.run_mitigation(root, synthetic=True)
    report = result['report']
    assert events == [('file', 'train.csv'), ('weights', 6), ('fit', 6), ('file', 'validation.csv'),
                      ('file', 'validation.csv'), ('evaluate', 6), ('evaluate', 2)]
    assert report['metadata']['phase'] == 'M01' and report['metadata']['execution_mode'] == 'synthetic'
    assert report['reweighing_diagnostics']['joint_counts'] == {'Female': {'0': 1, '1': 2}, 'Male': {'0': 2, '1': 1}}
    assert report['validation']['newly_measured'] and report['prediction_contract']['unweighted']
    assert all(report['preprocessing']['alignment'][p]['target_aligned'] for p in ('train', 'validation'))
    assert all(report['persistence']['reload'].values())
    assert set(result['published']) == set(runner.OUTPUTS)
    assert result['published'] == {p: eda.fingerprint(root / p) for p in runner.OUTPUTS}
    raw = (root / runner.REPORT).read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw and fairness._strict_json(raw) == report
    assert not list(root.glob('mitigation_stage_*'))


@pytest.mark.parametrize('kind', ['exception', 'warning'])
def test_fit_failure_blocks_validation_and_publication(fixture_root, monkeypatch, kind):
    def fit(*args, **kwargs):
        if kind == 'exception':
            raise RuntimeError('synthetic fit failure')
        import warnings
        warnings.warn('synthetic fit failure', ConvergenceWarning)

    monkeypatch.setattr(LogisticRegression, 'fit', fit)
    monkeypatch.setattr(baseline, 'load_validation', forbidden)
    with pytest.raises(RuntimeError, match='synthetic fit failure'):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


@pytest.mark.parametrize('path', [eda.SUMMARY, eda.CONFIG, eda.TRAIN, baseline.ARTEFACT,
                                  baseline.REPORT, prep.ARTEFACT, prep.REPORT, fairness.REPORT])
def test_tampered_input_blocks_fit(fixture_root, monkeypatch, path):
    target = fixture_root / path
    target.write_bytes(target.read_bytes() + b' ')
    monkeypatch.setattr(mitigation, 'fit_weighted', forbidden)
    monkeypatch.setattr(pp, 'load_trusted_preprocessor', forbidden)
    monkeypatch.setattr(model, 'load_trusted_model', forbidden)
    with pytest.raises(ValueError, match='[Ff]ingerprint'):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


def test_tampered_validation_rejected_after_fit(fixture_root):
    path = fixture_root / baseline.VALIDATION
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='Validation CSV fingerprint mismatch'):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


@pytest.mark.parametrize('kind', ['record', 'profile', 'align', 'weights'])
def test_overlap_and_alignment_rejected(fixture_root, monkeypatch, kind):
    if kind in ('record', 'profile'):
        load = baseline.load_validation

        def overlap(root, training, *args):
            frame, identity = load(root, training, *args)
            fields = ['record_id'] if kind == 'record' else list(prep.PREDICTORS)
            for field in fields:
                frame.loc[frame.index[0], field] = training.iloc[0][field]
            return frame, identity

        monkeypatch.setattr(baseline, 'load_validation', overlap)
        match = 'partition overlap'
    elif kind == 'align':
        transform = baseline._transform

        def alter(processor, frame, *args, **kwargs):
            result = transform(processor, frame, *args, **kwargs)
            frame.loc[frame.index[0], 'sex'] = 'Female'
            return result

        monkeypatch.setattr(baseline, '_transform', alter)
        match = 'audit alignment'
    else:
        reweigh = mitigation.reweigh

        def reorder(*args):
            weights, diagnostics = reweigh(*args)
            return np.roll(weights, 1), diagnostics

        monkeypatch.setattr(mitigation, 'reweigh', reorder)
        match = 'sample-weight row alignment'
    with pytest.raises(ValueError, match=match):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


@pytest.mark.parametrize('head', [None, 'a' * 40])
def test_production_checkpoint_blocks_inputs(monkeypatch, tmp_path, head):
    # Exercise the production-mode branch against an empty temporary checkout.
    monkeypatch.setattr(runner, 'resolve_root', lambda root=None: tmp_path)
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': head})
    monkeypatch.setattr(runner, '_authenticate', forbidden)
    monkeypatch.setattr(prep, '_load_verified_training', forbidden)
    with pytest.raises(ValueError, match='checkout mismatch'):
        runner.run_mitigation()
    assert_clean(tmp_path)


def test_synthetic_mode_rejects_execution_repository(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'resolve_root', lambda root=None: tmp_path)
    monkeypatch.setattr(prep, '_git_identity', forbidden)
    with pytest.raises(ValueError, match='separate fixture root'):
        runner.run_mitigation(tmp_path, synthetic=True)


@pytest.mark.parametrize(('section', 'fields', 'value', 'match'), [
    ('reweighing_diagnostics', ('weighted_joint_totals', 'Female', '0'), 0, 'weighted joint total'),
    ('reweighing_diagnostics', ('weight_summary', 'sum'), 7, 'actual vector total'),
    ('evaluation', ('train', 'metrics', 'accuracy', 'value'), -1, 'Invalid baseline metric'),
    ('evaluation', ('validation', 'actual_counts', '0'), 3, 'evaluation count mismatch'),
    ('model_contract', ('sample_weight',), None, 'fitting contract'),
    ('training', ('fit_count',), 2, 'training evidence mismatch'),
    ('verification', ('weight_alignment',), False, 'verification evidence'),
    ('persistence', ('sha256',), '0' * 64, 'staged classifier fingerprint'),
])
def test_semantically_invalid_staged_report_rejected(fixture_root, monkeypatch, section, fields, value, match):
    original = runner._validate_report

    def validate(decoded, staged_model, expected):
        report = deepcopy(decoded)
        entry = report[section]
        for field in fields[:-1]:
            entry = entry[field]
        entry[fields[-1]] = value
        return original(report, staged_model, expected)

    monkeypatch.setattr(runner, '_validate_report', validate)
    with pytest.raises(ValueError, match=match):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


@pytest.mark.parametrize('value', [b'{"x": 1, "x": 2}', b'{"x": NaN}', b'{"x": Infinity}',
                                  b'{"x": -Infinity}', b'{"x": 1e999}', b'{"x": "\xff"}'])
def test_strict_staged_json_rejection(fixture_root, monkeypatch, value):
    parse = fairness._strict_json

    def corrupt(data):
        if b'MIN-TASK-008' in data:
            return parse(value)
        return parse(data)

    monkeypatch.setattr(fairness, '_strict_json', corrupt)
    with pytest.raises(ValueError):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert_clean(fixture_root)


@pytest.mark.parametrize('path', runner.OUTPUTS)
def test_existing_destination_preserved_before_loading(fixture_root, monkeypatch, path):
    destination = fixture_root / path
    destination.write_bytes(b'owner output')
    monkeypatch.setattr(prep, '_load_verified_training', forbidden)
    with pytest.raises(FileExistsError, match='output already exists'):
        runner.run_mitigation(fixture_root, synthetic=True)
    assert destination.read_bytes() == b'owner output'
    assert not (fixture_root / next(p for p in runner.OUTPUTS if p != path)).exists()
    assert not list(fixture_root.glob('mitigation_stage_*'))


@pytest.mark.parametrize('failure', ['copy', 'collision', 'fingerprint'])
def test_publication_rollback_preserves_owner_files(fixture_root, monkeypatch, failure):
    root = fixture_root
    destination = root / runner.REPORT
    original_copy = runner.shutil.copyfileobj
    original_fingerprint = eda.fingerprint
    sentinel = root / 'outputs/metrics/owner.txt'
    sentinel.write_bytes(b'owner')

    def copy(source, output):
        original_copy(source, output)
        if Path(output.name) == root / runner.ARTEFACT and failure == 'collision':
            destination.write_bytes(b'late owner output')
        if Path(output.name) == destination and failure == 'copy':
            raise OSError('synthetic publication failure')

    def fingerprint(path):
        return {'bytes': 1, 'sha256': '0' * 64} if path == destination else original_fingerprint(path)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', copy)
    if failure == 'fingerprint':
        monkeypatch.setattr(eda, 'fingerprint', fingerprint)
    with pytest.raises((ValueError, OSError)):
        runner.run_mitigation(root, synthetic=True)
    assert sentinel.read_bytes() == b'owner'
    assert not (root / runner.ARTEFACT).exists()
    if failure == 'collision':
        assert destination.read_bytes() == b'late owner output'
    else:
        assert not destination.exists()
    assert not list(root.glob('mitigation_stage_*'))
