from itertools import product
from math import log
from pathlib import Path

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src import comparison_runner as runner, fairness
from src import baseline_model as model, baseline_runner as baseline, eda
from src import fairness_runner as accepted, mitigation_runner as mitigation
from src import preprocessing as pp, preprocessing_runner as prep
from test_baseline_runner import root  # pytest fixture
from test_fairness_runner import prepared  # pytest fixture
from test_mitigation_runner import synthetic_root  # pytest fixture
from test_preprocessing_runner import forbidden, synthetic_root as base_synthetic_root


@pytest.fixture
def comparison_root(prepared, monkeypatch):
    accepted.run_fairness(prepared, synthetic=True)
    monkeypatch.setattr(mitigation, 'FAIRNESS_ID', eda.fingerprint(prepared / accepted.REPORT))
    mitigation.run_mitigation(prepared, synthetic=True)
    monkeypatch.setattr(runner, 'MITIGATION_IDS', {p: eda.fingerprint(prepared / p) for p in mitigation.OUTPUTS})
    (prepared / eda.TRAIN).unlink()
    return prepared


def assert_clean(root, *, preserved=()):
    assert {p for p in runner.OUTPUTS if (root / p).exists()} == set(preserved)
    assert not list(root.glob('comparison_stage_*'))
    assert not accepted.plt.get_fignums()


@pytest.mark.parametrize(('first', 'second', 'ideal', 'delta', 'improvement', 'percent', 'classification'), [
    (-.5, .125, 0, .625, .375, 75, 'improved'),
    (-.25, .375, 0, .625, -.125, -50, 'deteriorated'),
    (-.2, .2, 0, .4, 0, 0, 'unchanged'),
    (.5, .75, 1, .25, .25, 50, 'improved'),
    (1.5, 1.75, 1, .25, -.25, -50, 'deteriorated'),
    (.5, 1.25, 1, .75, .25, 50, 'improved'),
    (.25, .25 + 5e-13, 0, 5e-13, -5e-13, -2e-10, 'unchanged'),
])
def test_parity_changes(first, second, ideal, delta, improvement, percent, classification):
    result = runner.metric_change(fairness.metric(first), fairness.metric(second), ideal=ideal)
    assert result['delta'] == pytest.approx(delta, abs=1e-16)
    assert result['parity_improvement'] == pytest.approx(improvement, abs=1e-16)
    assert result['percent_parity_distance_reduction'] == pytest.approx(percent, abs=1e-14)
    assert result['classification'] == classification


@pytest.mark.parametrize('baseline_value', [1, 1 + 5e-13])
def test_percentage_undefined_at_baseline_parity(baseline_value):
    result = runner.metric_change(fairness.metric(baseline_value), fairness.metric(.5), ideal=1)
    assert result['classification'] == 'deteriorated'
    assert result['parity_improvement'] == pytest.approx(-.5)
    assert result['percent_parity_distance_reduction'] is None
    assert result['percent_status'] == 'baseline_distance_within_tolerance'


def test_undefined_metric_preserves_original_status():
    missing = fairness.metric(status='undefined_tpr', affected_groups=[{'reason': 'no_actual_positives'}])
    result = runner.metric_change(fairness.metric(.4), missing, ideal=0)
    assert result['mitigated'] == missing
    assert result['baseline_parity_distance'] == .4
    assert result['status'] == result['classification'] == result['percent_status'] == 'not_evaluable'
    for key in ('delta', 'mitigated_parity_distance', 'parity_improvement', 'percent_parity_distance_reduction'):
        assert result[key] is None


def test_predictive_reproduction_known_answer():
    expected = {
        'observations': 4, 'label_order': [0, 1], 'confusion_matrix': [[1, 1], [1, 1]],
        'actual_counts': {'0': 2, '1': 2}, 'predicted_counts': {'0': 2, '1': 2},
        'metrics': {key: fairness.metric(value) for key, value in {
            'accuracy': .5, 'balanced_accuracy': .5, 'precision': .5, 'recall': .5,
            'specificity': .5, 'f1': .5, 'roc_auc': .75, 'average_precision': 5 / 6,
            'log_loss': -log(.9 * .4 * .4 * .9) / 4, 'majority_class_accuracy': .5,
        }.items()},
    }
    actual = model.evaluate([0, 0, 1, 1], [.1, .6, .4, .9], [0, 1, 0, 1])
    evidence = accepted._reconciliation(expected, actual, {'record_id_overlap': 0, 'profile_overlap': 0},
                                        {'rows': 4, 'actual_counts': {'0': 2, '1': 2}})
    assert evidence['status'] == 'matched'
    assert len(evidence['metrics']) == 10
    runner._match(expected, actual, 'synthetic predictive reference')
    with pytest.raises(ValueError, match='large_value'):
        runner._match(1000.0, 1000.0 + 1e-10, 'large_value')


def test_full_group_coverage_and_known_fairlearn_results():
    cells = list(product(fairness.DOMAINS['sex'], fairness.DOMAINS['race'], (0, 1)))
    sensitive = pd.DataFrame([(sex, race) for sex, race, _ in cells], columns=['sex', 'race'])
    actual = [label for _, _, label in cells]
    predict_baseline = [int(sex == 'Male') for sex, _, _ in cells]
    first, second = (fairness.assess(actual, predicted, sensitive) for predicted in (predict_baseline, actual))
    assert tuple(len(section['groups']) for section in first['group_metrics'].values()) == (2, 5, 10)
    assert len(first['pairwise_fairness']['race']) == 4
    assert all(g['support']['low_support'] for g in second['group_metrics']['intersection']['groups'])
    for assessment, confusion in ((first, [[5, 5], [5, 5]]), (second, [[10, 0], [0, 10]])):
        assert runner._marginals(assessment, {'observations': 20, 'confusion_matrix': confusion}) == {
            'sex': True, 'race': True}
        assert all(len(evidence['between_groups']) == 6 for evidence in assessment['cross_verification'].values())
        assert all(evidence['between_groups']['demographic_parity_difference']['status'] == 'matched'
                   for evidence in assessment['cross_verification'].values())
    changes = runner._fairness_changes(first, second)
    spd = changes['directional']['sex'][0]['metrics']['spd']
    assert (spd['baseline']['value'], spd['mitigated']['value'], spd['parity_improvement']) == (-1, 0, 1)
    assert changes['multigroup']['intersection']['metrics']['equalized_odds_difference']['parity_improvement'] == 1
    assert changes['group_outcomes']['sex'][0]['rates']['tpr']['delta'] == 1


def test_end_to_end_validation_only_shared_transform_and_publication(comparison_root, monkeypatch):
    root = comparison_root
    reads, transforms, predictions, buffers = [], [], [], []
    open_path, transform, predict, load = Path.open, pp.transform_preprocessor, model.predict, runner.joblib.load
    approved_bytes = [(root / p).read_bytes() for p in (prep.ARTEFACT, baseline.ARTEFACT, mitigation.ARTEFACT)]

    def guarded_open(path, *args, **kwargs):
        if 'data' in path.parts or path.name == 'split_indices.json':
            assert path == root / baseline.VALIDATION
            reads.append(path)
        return open_path(path, *args, **kwargs)

    def tracked_transform(*args):
        matrix = transform(*args)
        transforms.append(matrix)
        return matrix

    def tracked_predict(classifier, matrix):
        predictions.append(matrix)
        return predict(classifier, matrix)

    def guarded_load(buffer):
        buffers.append(buffer.getvalue())
        assert buffers[-1] == approved_bytes[len(buffers) - 1]
        return load(buffer)

    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(pp, 'transform_preprocessor', tracked_transform)
    monkeypatch.setattr(model, 'predict', tracked_predict)
    monkeypatch.setattr(runner.joblib, 'load', guarded_load)
    for obj, name in ((ColumnTransformer, 'fit'), (ColumnTransformer, 'fit_transform'),
                      (LogisticRegression, 'fit'), (prep, '_load_verified_training'), (baseline, 'load_validation')):
        monkeypatch.setattr(obj, name, forbidden)
    result = runner.run_comparison(root, synthetic=True)
    report = result['report']
    assert reads == [root / baseline.VALIDATION]
    assert len(buffers) == 3 and len(transforms) == 1 and len(predictions) == 2
    assert all(matrix is transforms[0] for matrix in predictions)
    assert report['evaluation_contract']['population']['actual_counts'] == {'0': 1, '1': 1}
    assert report['evaluation_contract']['fit_count'] == 0
    assert report['prediction_contract']['tie_class'] == 1
    assert report['baseline_fairness_reproduction']['status'] == 'matched'
    assert report['input_fingerprints']['record_access_scope'] == [baseline.VALIDATION]
    for name in runner.MODELS:
        evidence = report['predictive_reproduction'][name]
        assert all(evidence['exact_checks'].values()) and len(evidence['metrics']) == 10
        assert evidence['inherited_disjointness']['newly_measured'] is False
    assert report['verification']['runtime_warnings'] == []
    assert result['published'] == {p: eda.fingerprint(root / p) for p in runner.OUTPUTS}
    for p in runner.FIGURES:
        assert accepted._figure_identity(root / p) == result['published'][p]
    raw = (root / runner.REPORT).read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw and accepted._strict_json(raw) == report
    assert_clean(root, preserved=runner.OUTPUTS)


@pytest.mark.parametrize('path', [eda.CONFIG, eda.SUMMARY, baseline.VALIDATION, prep.ARTEFACT, prep.REPORT,
                                  baseline.ARTEFACT, baseline.REPORT, accepted.REPORT, *mitigation.OUTPUTS])
def test_input_tampering_blocks_deserialization(comparison_root, monkeypatch, path):
    target = comparison_root / path
    target.write_bytes(target.read_bytes() + b' ')
    monkeypatch.setattr(runner.joblib, 'load', forbidden)
    with pytest.raises(ValueError, match='Fingerprint mismatch'):
        runner.run_comparison(comparison_root, synthetic=True)
    assert_clean(comparison_root)


def test_checkpoint_gate_and_real_repository_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, '_authenticate', forbidden)
    monkeypatch.setattr(accepted, 'load_validation', forbidden)
    with pytest.raises(ValueError, match='separate fixture root'):
        runner.run_comparison(runner.resolve_root(), synthetic=True)
    monkeypatch.setattr(runner, 'resolve_root', lambda root=None: tmp_path)
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': runner.CHECKPOINT[:7]})
    with pytest.raises(ValueError, match='checkout mismatch'):
        runner.run_comparison()
    assert_clean(tmp_path)


@pytest.mark.parametrize('kind', ['predictive', 'fairness', 'library', 'frame', 'estimator', 'matrix', 'marginal'])
def test_reproduction_and_preservation_gates(comparison_root, monkeypatch, kind):
    if kind in ('predictive', 'frame', 'estimator', 'matrix'):
        predict = model.predict
        frame = []
        transform = baseline._transform

        def track(processor, validation, *args, **kwargs):
            frame.append(validation)
            return transform(processor, validation, *args, **kwargs)

        def alter(estimator, matrix):
            probabilities, predictions = predict(estimator, matrix)
            if kind == 'frame':
                frame[0].loc[:, 'source_file'] = 'changed'
            elif kind == 'estimator':
                estimator.intercept_[0] += 1
            elif kind == 'matrix':
                matrix.data[0] += 1
            else:
                probabilities = probabilities * .99 + .005
            return probabilities, predictions

        monkeypatch.setattr(baseline, '_transform', track)
        monkeypatch.setattr(model, 'predict', alter)
        match = {'predictive': 'reproduction failed', 'frame': 'source_file',
                 'estimator': 'fitted state changed', 'matrix': 'matrix changed'}[kind]
    elif kind == 'library':
        monkeypatch.setattr(fairness.fl, 'demographic_parity_difference', lambda *a, **k: 2.0)
        match = 'Fairlearn defined-metric mismatch'
    else:
        assess = fairness.assess
        calls = []

        def alter(*args):
            result = assess(*args)
            calls.append(1)
            if kind == 'fairness':
                result['group_metrics']['sex']['groups'][0]['support']['low_support'] = False
            elif len(calls) == 2:
                result['group_metrics']['intersection']['groups'][0]['counts']['total'] += 1
            return result

        monkeypatch.setattr(fairness, 'assess', alter)
        match = 'FA-01 group_metrics' if kind == 'fairness' else 'marginal mismatch'
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises((ValueError, AssertionError), match=match):
        runner.run_comparison(comparison_root, synthetic=True)
    assert_clean(comparison_root)


@pytest.mark.parametrize('payload', [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}',
                                     b'{"a":1e999}', b'{"a":"\xff"}'])
def test_strict_json_rejects_invalid_bytes(payload):
    with pytest.raises(ValueError):
        accepted._strict_json(payload)


def test_invalid_staged_png_prevents_publication(comparison_root, monkeypatch):
    plots = runner._plots

    def alter(stage, *args):
        manifest = plots(stage, *args)
        (stage / runner.FIGURES[0]).write_bytes(b'not a PNG')
        return manifest

    monkeypatch.setattr(runner, '_plots', alter)
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises(OSError):
        runner.run_comparison(comparison_root, synthetic=True)
    assert_clean(comparison_root)


def test_existing_output_blocks_all_input_reads(tmp_path, monkeypatch):
    destination = tmp_path / runner.REPORT
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b'owner file')
    monkeypatch.setattr(runner, '_authenticate', forbidden)
    with pytest.raises(FileExistsError):
        runner.run_comparison(tmp_path, synthetic=True)
    assert destination.read_bytes() == b'owner file'
    assert_clean(tmp_path, preserved=(runner.REPORT,))


@pytest.mark.parametrize('failure', ['late_collision', 'partial_copy', 'published_fingerprint'])
def test_publication_rollback_and_stage_cleanup(comparison_root, monkeypatch, failure):
    root = comparison_root
    target = root / runner.REPORT
    sentinel = target.with_name('owner.txt')
    sentinel.write_bytes(b'owner file')
    copy = runner.shutil.copyfileobj
    fingerprint = eda.fingerprint

    def inject(source, output):
        if Path(output.name) == target and failure == 'partial_copy':
            output.write(b'partial')
            raise OSError('partial synthetic copy')
        copy(source, output)
        if Path(output.name) == root / runner.FIGURES[0] and failure == 'late_collision':
            target.write_bytes(b'late owner file')

    def alter(path):
        return {'bytes': 0, 'sha256': '0' * 64} if path == target else fingerprint(path)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', inject)
    if failure == 'published_fingerprint':
        monkeypatch.setattr(eda, 'fingerprint', alter)
    with pytest.raises((OSError, ValueError)):
        runner.run_comparison(root, synthetic=True)
    assert sentinel.read_bytes() == b'owner file'
    if failure == 'late_collision':
        assert target.read_bytes() == b'late owner file'
    assert_clean(root, preserved=(runner.REPORT,) if failure == 'late_collision' else ())
