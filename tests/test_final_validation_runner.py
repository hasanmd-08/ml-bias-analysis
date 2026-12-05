import csv
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src import baseline_model as model, baseline_runner as baseline, comparison_runner as cmp, eda, fairness
from src import final_validation_runner as runner, monitoring_runner as mon
from src import preprocessing as pp, preprocessing_runner as prep
from test_fairness_runner import prepared  # pytest fixture
from test_comparison_runner import comparison_root  # pytest fixture
from test_mitigation_runner import synthetic_root as weighted_root  # pytest fixture
from test_preprocessing_runner import forbidden, synthetic_root as base_synthetic_root, write


def _records(header, first_row, ages, provenance_offset):
    rows = [header]
    for i, (sex, race, target) in enumerate(product(fairness.DOMAINS['sex'], fairness.DOMAINS['race'], (0, 1))):
        number = provenance_offset + i
        row = dict(zip(header, first_row))
        row.update(record_id=f'adult.test:{number:06d}', source_file='adult.test',
                   source_row_number=number, age=ages[i], workclass='State-gov',
                   sex=sex, race=race, income=target)
        rows.append([row[k] for k in header])
    output = io.StringIO()
    csv.writer(output, lineterminator='\n').writerows(rows)
    return output.getvalue().encode()


@pytest.fixture
def root(weighted_root, monkeypatch):
    """Prepare two independent, balanced, fully crossed synthetic evaluation partitions."""
    path = weighted_root
    header, row, *_ = csv.reader(io.StringIO((path / eda.TRAIN).read_text(encoding='utf-8')))
    # Validation and test use distinct predictor profiles and IDs.
    validation = _records(header, row, list(range(21, 40)) + [41], 100)
    test = _records(header, row, list(range(61, 81)), 200)
    split = json.loads((path / eda.SUMMARY).read_bytes())
    for partition, name, data in (('validation', baseline.VALIDATION, validation),
                                  ('protected_test', runner.TEST, test)):
        write(path, name, data)
        split['artefacts'][name] = eda.fingerprint_bytes(data)
        split['target_sizes'][partition] = 20
        split['balance']['partitions'][partition] = {'records': 20, 'distinct_profiles': 20}
    encoded = json.dumps(split).encode()
    write(path, eda.SUMMARY, encoded)
    identity = eda.fingerprint_bytes(encoded)['sha256']
    monkeypatch.setattr(eda, 'APPROVED_SUMMARY_SHA256', identity)
    monkeypatch.setattr(prep, 'SUMMARY_SHA256', identity)
    monkeypatch.setattr(baseline, 'VALIDATION_ROWS', 20)
    monkeypatch.setattr(baseline, 'VALIDATION_PROFILES', 20)
    prep.run_preprocessing(path, synthetic=True)
    for key, relative in (('PREPROCESSOR_ID', prep.ARTEFACT), ('PREPROCESSING_REPORT_ID', prep.REPORT)):
        monkeypatch.setattr(baseline, key, eda.fingerprint(path / relative))
    return path


@pytest.fixture
def final_fixture(comparison_root):
    root = comparison_root.resolve()
    assert not root.is_relative_to(mon._repository())
    cmp.run_comparison(root, synthetic=True)
    mon.run_monitoring(root, synthetic=True, fixture_identity=eda.fingerprint(root / mon.CA01))
    identities = {p: eda.fingerprint(root / p) for p in (mon.CA01, mon.REPORT, runner.TEST)}
    (root / baseline.VALIDATION).unlink()
    return root, identities


def clean(root, preserved=()):
    assert {p for p in runner.OUTPUTS if (root / p).exists()} == set(preserved)
    assert not list(root.glob('final_validation_stage_*'))
    assert not runner.accepted.plt.get_fignums()


@pytest.mark.parametrize(('validation', 'test', 'expected'), [
    ('improved', 'improved', 'improvement_reproduced'),
    ('improved', 'deteriorated', 'improvement_reversed'),
    ('improved', 'unchanged', 'effect_not_reproduced'),
    ('deteriorated', 'improved', 'deterioration_reversed'),
    ('deteriorated', 'deteriorated', 'deterioration_persisted'),
    ('deteriorated', 'unchanged', 'effect_not_reproduced'),
    ('unchanged', 'improved', 'new_observed_movement'),
    ('unchanged', 'deteriorated', 'new_observed_movement'),
    ('unchanged', 'unchanged', 'unchanged_both'),
    ('not_evaluable', 'improved', 'not_evaluable'),
    ('deteriorated', 'not_evaluable', 'not_evaluable'),
    ('not_evaluable', 'not_evaluable', 'not_evaluable'),
])
def test_descriptive_classifications(validation, test, expected):
    assert runner.generalization_status(validation, test) == expected


def test_generalization_known_effects_probability_metrics_and_crossing_parity():
    cases = [('log_loss', .6, .4, .5, .75, None, 'improvement_reversed', .45, -.45),
             ('roc_auc', .75, .5, .5, .75, None, 'deterioration_reversed', .5, .5),
             ('dir', .5, 1.25, .75, 1.5, 1, 'improvement_reversed', 0, -.5)]
    for key, a, b, c, d, ideal, expected, signed, advantage in cases:
        context = {'id': key, 'metric': key, 'category': 'predictive' if ideal is None else 'directional'}
        previous = context | runner._change(fairness.metric(a), fairness.metric(b), key, ideal)
        current = context | runner._change(fairness.metric(c), fairness.metric(d), key, ideal)
        transfers, effects = runner._generalize([previous], [current])
        result = effects[0]
        assert result['classification'] == expected
        assert result['test_minus_validation_signed_effect'] == pytest.approx(signed)
        field = 'favorable_change' if ideal is None else 'parity_improvement'
        assert result[f'test_minus_validation_{field}'] == pytest.approx(advantage)
        assert transfers['baseline'][0]['validation']['value'] == a
        assert transfers['mitigated'][0]['test']['value'] == d
    missing = runner._change(fairness.metric(status='undefined_tpr'), fairness.metric(.5), 'eoppd', 0)
    assert missing['delta'] is missing['parity_improvement'] is missing['percent_parity_distance_reduction'] is None


def test_frozen_contract_predicts_positive_at_probability_tie():
    classifier = model.build_model()
    classifier.coef_ = np.array([[1.]])
    classifier.intercept_ = np.array([0.])
    classifier.classes_ = np.array([0, 1])
    classifier.n_features_in_ = 1
    classifier.n_iter_ = np.array([1], dtype=np.int32)
    matrix = csr_matrix(np.array([[-1.], [0.], [1.]]))
    scores, predictions = model.predict(classifier, matrix)
    assert scores[1] == .5 and predictions.tolist() == [0, 1, 1]
    assert runner.accepted._prediction_contract(1)['tie_class'] == 1


def test_protected_test_integration_and_published_figures(final_fixture, monkeypatch):
    root, identities = final_fixture
    assert sorted(p.name for p in (root / 'data/processed').iterdir()) == ['test.csv']
    approved_bytes = [(root / p).read_bytes() for p in (prep.ARTEFACT, baseline.ARTEFACT, cmp.mitigation.ARTEFACT)]
    initial = {p: eda.fingerprint(root / p) for p in identities}
    opened, matrices, transformations, buffers = [], [], [], []
    open_path, transform, predict, load = Path.open, pp.transform_preprocessor, model.predict, runner.joblib.load

    def guarded_open(path, *args, **kwargs):
        if 'data' in path.parts or path.name == 'split_indices.json':
            assert path == root / runner.TEST
            opened.append(path)
        return open_path(path, *args, **kwargs)

    def track_transform(*args):
        output = transform(*args)
        transformations.append(output)
        return output

    def track_prediction(classifier, matrix):
        matrices.append(matrix)
        return predict(classifier, matrix)

    def guard_load(buffer):
        assert buffer.getvalue() == approved_bytes[len(buffers)]
        buffers.append(buffer)
        return load(buffer)

    for obj, name in ((ColumnTransformer, 'fit'), (ColumnTransformer, 'fit_transform'),
                      (LogisticRegression, 'fit'), (baseline, 'load_validation'), (prep, '_load_verified_training')):
        monkeypatch.setattr(obj, name, forbidden)
    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(pp, 'transform_preprocessor', track_transform)
    monkeypatch.setattr(model, 'predict', track_prediction)
    monkeypatch.setattr(runner.joblib, 'load', guard_load)
    result = runner.run_final_validation(root, synthetic=True, fixture_ids=identities)
    assert opened == [root / runner.TEST]
    assert len(buffers) == 3 and len(transformations) == 1 and len(matrices) == 2
    assert all(matrix is transformations[0] for matrix in matrices)
    report = result['report']
    test = report['protected_test']
    assert test['population'] == {'rows': 20, 'unique_record_ids': 20, 'distinct_profiles': 20,
                                  'actual_counts': {'0': 10, '1': 10}}
    assert test['transformation']['fits'] == 0 and test['prediction_contract']['unweighted']
    assert all(test['transformation'][k] for k in ('frame_preserved', 'matrix_preserved', 'estimator_states_preserved'))
    assert report['provenance']['split_disjointness']['newly_measured'] is False
    assert report['input_fingerprints']['record_access_scope'] == [runner.TEST]
    assert len(report['test_mitigation']['fairness']) == 43 and len(report['test_mitigation']['group_outcomes']) == 17
    assert len(report['generalization']['mitigation_effects']) == 53
    assert all(len(values) == 53 for values in report['generalization']['within_model_validation_to_test'].values())
    for assessment in report['fairness_assessments'].values():
        assert all(section['status'] == 'all_defined_comparisons_matched'
                   for section in assessment['cross_verification'].values())
    assert report['verification']['runtime_warnings'] == []
    raw = (root / runner.REPORT).read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw and runner.accepted._strict_json(raw) == report
    for p, size in zip(runner.FIGURES, ([3300, 2200], [3520, 2860], [3300, 1980]), strict=True):
        manifest = runner._figure_manifest(root / p)
        assert manifest == report['figures'][p] and manifest['dimensions_px'] == size and manifest['dpi'] == 220
    assert result['published'] == {p: eda.fingerprint(root / p) for p in runner.OUTPUTS}
    assert {p: eda.fingerprint(root / p) for p in identities} == initial
    clean(root, runner.OUTPUTS)


def test_checkpoint_and_production_root_gates(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='separate fixture root'):
        runner.run_final_validation(mon._repository(), synthetic=True, fixture_ids={})
    monkeypatch.setattr(mon, '_repository', lambda: tmp_path)
    monkeypatch.setattr(mon, '_head', lambda root: runner.CHECKPOINT[:7])
    monkeypatch.setattr(runner, '_authenticate', forbidden)
    monkeypatch.setattr(runner, '_load_test', forbidden)
    with pytest.raises(ValueError, match='checkout mismatch'):
        runner.run_final_validation()
    clean(tmp_path)


@pytest.mark.parametrize('relative', [mon.CA01, mon.REPORT, cmp.mitigation.ARTEFACT, runner.TEST])
def test_tampered_fingerprints_block_parse_or_model_load(final_fixture, monkeypatch, relative):
    root, identities = final_fixture
    path = root / relative
    path.write_bytes(path.read_bytes() + b' ')
    monkeypatch.setattr(runner.joblib, 'load', forbidden)
    monkeypatch.setattr(runner.pd, 'read_csv', forbidden)
    if relative != runner.TEST:
        monkeypatch.setattr(runner, '_load_test', forbidden)
    with pytest.raises(ValueError, match='Fingerprint mismatch'):
        runner.run_final_validation(root, synthetic=True, fixture_ids=identities)
    clean(root)


@pytest.mark.parametrize(('kind', 'reason'), [
    ('matrix', 'matrix changed'), ('estimator', 'estimator state changed'), ('frame', 'source_file'),
])
def test_post_inference_mutation_is_rejected(final_fixture, monkeypatch, kind, reason):
    root, identities = final_fixture
    real_load, predict = runner._load_test, model.predict
    frame = []

    def load(*args):
        result = real_load(*args)
        frame.append(result[0])
        return result

    def alter(classifier, matrix):
        result = predict(classifier, matrix)
        if kind == 'matrix':
            matrix.data[0] += 1
        elif kind == 'estimator':
            classifier.coef_[0, 0] += 1
        else:
            frame[0]['source_file'] = 'changed'
        return result

    monkeypatch.setattr(runner, '_load_test', load)
    monkeypatch.setattr(model, 'predict', alter)
    monkeypatch.setattr(runner, '_plots', forbidden)
    with pytest.raises((ValueError, AssertionError), match=reason):
        runner.run_final_validation(root, synthetic=True, fixture_ids=identities)
    clean(root)


def test_undefined_plotting_and_low_support_markers():
    plt = runner.accepted.plt
    fig, ax = plt.subplots()
    try:
        row = {'test': runner._change(fairness.metric(status='undefined_tpr'), fairness.metric(0), 'eoppd', 0)}
        runner._paired(ax, [row], ['Small group *'], 'test', runner.FAIRNESS_COLORS, (-100, 100), 'Points',
                       scale=100, ideal=0)
        assert [t.get_text() for t in ax.texts] == ['Undefined', '0.0']
        assert ax.get_yticklabels()[0].get_text() == 'Small group *'
    finally:
        plt.close(fig)


def test_invalid_png_and_exclusive_output_gate(tmp_path, monkeypatch):
    path = tmp_path / runner.REPORT
    path.parent.mkdir(parents=True)
    path.write_bytes(b'owner')
    monkeypatch.setattr(runner, '_authenticate', forbidden)
    with pytest.raises(FileExistsError):
        runner.run_final_validation(tmp_path, synthetic=True, fixture_ids={})
    assert path.read_bytes() == b'owner'
    with pytest.raises(OSError):
        runner._figure_manifest(path)


@pytest.mark.parametrize('failure', ['late_collision', 'copy', 'verification'])
def test_exclusive_publication_rolls_back_only_created_outputs(tmp_path, monkeypatch, failure):
    root, stage = tmp_path / 'final', tmp_path / 'stage'
    sentinel = root / 'outputs/metrics/owner.txt'
    write(root, 'outputs/metrics/owner.txt', b'owner')
    data = b'unit-test staged bytes'
    for relative in runner.OUTPUTS:
        write(stage, relative, data)
    original_copy = runner.shutil.copyfileobj
    target = root / runner.REPORT

    def copy(source, output):
        original_copy(source, output)
        if Path(output.name) == root / runner.FIGURES[0] and failure == 'late_collision':
            target.write_bytes(b'late owner')
        if Path(output.name) == target and failure == 'copy':
            raise OSError('copy failed')
        if Path(output.name) == target and failure == 'verification':
            output.write(b'changed')

    monkeypatch.setattr(runner.shutil, 'copyfileobj', copy)
    with pytest.raises((ValueError, OSError)):
        runner._publish(root, stage, dict.fromkeys(runner.OUTPUTS, eda.fingerprint_bytes(data)))
    assert sentinel.read_bytes() == b'owner'
    if failure == 'late_collision':
        assert target.read_bytes() == b'late owner'
    clean(root, (runner.REPORT,) if failure == 'late_collision' else ())


def test_render_failure_cleans_staging(final_fixture, monkeypatch):
    root, identities = final_fixture

    def fail(*args, **kwargs):
        raise OSError('render interrupted')

    monkeypatch.setattr(runner.accepted.plt.Figure, 'savefig', fail)
    with pytest.raises(OSError, match='render interrupted'):
        runner.run_final_validation(root, synthetic=True, fixture_ids=identities)
    clean(root)
