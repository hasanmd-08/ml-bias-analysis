from itertools import product
import json
from pathlib import Path

import pandas as pd
import pytest

from src import baseline_model, comparison_runner, fairness, monitoring_runner as runner


@pytest.fixture(scope='module')
def aggregate_bytes():
    """Build independent synthetic populations and serialize the accepted aggregate schema."""
    cells = list(product(fairness.DOMAINS['sex'], fairness.DOMAINS['race'], (0, 1)))
    observed = [target for _, _, target in cells]
    sensitive = pd.DataFrame([(sex, race) for sex, race, _ in cells], columns=['sex', 'race'])
    baseline = [int(sex == 'Male') for sex, _, _ in cells]
    mitigated = [int(target == 1 and (sex, race) != ('Female', 'Other')) for sex, race, target in cells]
    scores = [[.75 if value else .25 for value in predicted] for predicted in (baseline, mitigated)]
    results = [baseline_model.evaluate(observed, score, labels)
               for score, labels in zip(scores, (baseline, mitigated))]
    assessments = [fairness.assess(observed, labels, sensitive) for labels in (baseline, mitigated)]
    population = {'rows': 20, 'unique_record_ids': 20, 'distinct_profiles': 18, 'actual_counts': {'0': 10, '1': 10}}
    reproduction = [comparison_runner.accepted._reconciliation(
        value, value, {'record_id_overlap': 0, 'profile_overlap': 0}, population) for value in results]
    report = {
        'metadata': {'schema_version': 1, 'task': 'MIN-TASK-009', 'stage': 'S09', 'phase': 'C01',
                     'execution_mode': 'synthetic', 'execution_started_utc': '2026-01-01T01:00:00+00:00'},
        'provenance': {'accepted_checkpoint': runner.UPSTREAM_CHECKPOINT,
                       'source_checkout_head': '0' * 40, 'head_verified': False},
        'support_policy': comparison_runner.accepted.SUPPORT_POLICY,
        'comparison_policy': {'delta': 'mitigated minus baseline',
                              'parity_improvement': 'baseline distance minus mitigated distance',
                              'absolute_tolerance': 1e-12, 'relative_tolerance': 0},
        'evaluation_contract': {'partition': 'validation', 'fit_count': 0, 'transformation_count': 1,
                                'population': population},
        'prediction_contract': comparison_runner.accepted._prediction_contract(3),
        'input_fingerprints': {'record_access_scope': ['data/processed/validation.csv']},
        'predictive_reproduction': dict(zip(runner.MODELS, reproduction)),
        'baseline_fairness_reproduction': {'status': 'matched', 'absolute_tolerance': 1e-12, 'relative_tolerance': 0},
        'predictive_changes': comparison_runner._changes(*(value['metrics'] for value in results)),
        'fairness': dict(zip(runner.MODELS, assessments)),
        'fairness_changes': comparison_runner._fairness_changes(*assessments),
    }
    return json.dumps(report, allow_nan=False).encode()


@pytest.fixture
def fixture_root(tmp_path, aggregate_bytes):
    root = tmp_path.resolve()
    assert not root.is_relative_to(runner._repository())
    path = root / runner.CA01
    path.parent.mkdir(parents=True)
    path.write_bytes(aggregate_bytes)
    return root


def run(root):
    return runner.run_monitoring(root, synthetic=True, fixture_identity=runner._fingerprint((root / runner.CA01).read_bytes()))


def clean(root, preserved=()):
    assert {p for p in runner.OUTPUTS if (root / p).exists()} == set(preserved)
    assert not list(root.glob('monitoring_stage_*'))


@pytest.mark.parametrize(('metric', 'a', 'b', 'expected'), [
    ('accuracy', .25, .5, 'improved'), ('accuracy', .75, .5, 'deteriorated'),
    ('log_loss', .75, .5, 'improved'), ('log_loss', .5, .75, 'deteriorated'),
    ('log_loss', 0.0, 1e-12, 'unchanged'), ('accuracy', 0.0, 1.01e-12, 'improved'),
    ('accuracy', None, .5, 'not_evaluable'),
])
def test_predictive_alert_direction(metric, a, b, expected):
    first, second = fairness.metric(a, 'no_actual_positives' if a is None else 'defined'), fairness.metric(b)
    published = {'baseline': first, 'mitigated': second, 'delta': None if a is None else b - a,
                 'status': 'not_evaluable' if a is None else 'evaluated'}
    records = []
    runner._comparisons(records, {metric: published}, {metric: first}, {metric: second}, (metric,), {}, 'predictive')
    assert records[0]['classification'] == expected
    assert records[0]['baseline']['status'] == first['status']


@pytest.mark.parametrize(('a', 'b', 'ideal', 'improvement', 'classification'), [
    (-.5, .125, 0, .375, 'improved'), (.75, 1.5, 1, -.25, 'deteriorated'),
    (.75, 1.25, 1, 0, 'unchanged'), (1.5, 1.25, 1, .25, 'improved'),
    (0.0, 1e-12, 0, -1e-12, 'unchanged'), (1.0, .5, 1, -.5, 'deteriorated'),
    (None, .75, 1, None, 'not_evaluable'),
])
def test_distance_to_parity(a, b, ideal, improvement, classification):
    left = fairness.metric(a, 'zero_reference_selection_rate' if a is None else 'defined')
    result = runner._parity(runner._change(left, fairness.metric(b)), ideal)
    assert result['classification'] == classification
    assert result['parity_improvement'] == improvement
    if a in (None, 0.0, 1.0):
        assert result['percent_parity_distance_reduction'] is None
    if a is None:
        assert result['delta'] is None and result['baseline']['status'] == 'zero_reference_selection_rate'


@pytest.mark.parametrize(('ratio', 'screened'), [(.799999999999, True), (.8, False), (1.4, False)])
def test_screening_boundary_and_ratio_orientation(ratio, screened):
    change = runner._parity(runner._change(fairness.metric(.25), fairness.metric(ratio)), 1)
    row = {'id': 'directional.sex.Female.Male.dir', 'reference': 'Male', 'comparison': 'Female', 'metric': 'dir'} | change
    all_indicators = runner._indicators([], [row], [])
    indicators = {e['category']: e for e in all_indicators if e['model'] == 'mitigated'}
    assert any(e['category'] == 'selection_ratio_below_threshold' and e['model'] == 'baseline'
               for e in all_indicators)
    assert row['classification'] == 'improved'
    assert 'remaining_parity_distance' in indicators
    assert ('selection_ratio_below_threshold' in indicators) is screened
    if screened:
        screen = indicators['selection_ratio_below_threshold']
        assert (screen['value'], screen['reference'], screen['comparison']) == (ratio, 'Male', 'Female')


def test_synthetic_publication_isolated_and_consistent(fixture_root, monkeypatch):
    original_open = Path.open
    input_reads = []
    data = (fixture_root / runner.CA01).read_bytes()
    identity = runner._fingerprint(data)

    def guarded_open(path, *args, **kwargs):
        assert path.is_relative_to(fixture_root)
        assert not {'data', 'artifacts'}.intersection(path.parts)
        if path == fixture_root / runner.CA01:
            input_reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded_open)
    result = runner.run_monitoring(fixture_root, synthetic=True, fixture_identity=identity)
    report = result['report']
    assert input_reads == [fixture_root / runner.CA01]
    assert report['evaluation_scope']['record_access_scope'] == []
    assert report['provenance']['accepted_checkpoint'] != report['provenance']['upstream_checkpoint']
    assert len(report['predictive_diagnostics']) == 10
    assert len(report['fairness_diagnostics']) == 43
    assert len(report['group_outcomes']) == 17
    predictions = {e['metric']: e for e in report['predictive_diagnostics']}
    assert predictions['accuracy']['baseline']['value'] == .5
    assert predictions['accuracy']['mitigated']['value'] == .95
    assert predictions['accuracy']['classification'] == 'improved'
    female_other = next(g for g in report['group_outcomes'] if g['group'] == {'sex': 'Female', 'race': 'Other'})
    assert female_other['confusion_matrices'] == dict.fromkeys(runner.MODELS, [[1, 0], [1, 0]])
    assert female_other['rates']['selection_rate']['mitigated']['value'] == 0
    assert female_other['rates']['precision']['mitigated'] == {'value': None, 'status': 'no_predicted_positives'}
    assert female_other['support']['warnings'] == ['below_minimum_total', 'below_minimum_actual_positive',
                                                   'below_minimum_actual_negative']
    categories = {i['category'] for i in report['absolute_indicators'] if i['record_id'] == female_other['id']}
    assert categories == {'zero_selection_rate', 'undefined_metric', 'not_evaluable', 'low_support'}
    ids = [e['id'] for e in report['absolute_indicators']]
    assert len(ids) == len(set(ids))
    raw = (fixture_root / runner.REPORT).read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw and runner._strict_json(raw) == report
    html = (fixture_root / runner.DASHBOARD).read_bytes()
    assert report['dashboard'] == {'path': runner.DASHBOARD, **runner._fingerprint(html)}
    assert html == runner._dashboard(runner._strict_json(raw)).encode()
    assert b'Undefined (No predicted positives)' in html and b'Offline validation diagnostics' in html
    assert result['published'] == {p: runner._fingerprint((fixture_root / p).read_bytes()) for p in runner.OUTPUTS}
    assert (fixture_root / runner.CA01).read_bytes() == data
    clean(fixture_root, runner.OUTPUTS)


@pytest.mark.parametrize(('path', 'value', 'reason'), [
    (('metadata', 'execution_mode'), 'production', 'execution'),
    (('provenance', 'accepted_checkpoint'), runner.CHECKPOINT, 'checkpoint'),
    (('predictive_changes', 'accuracy', 'delta'), .123, 'arithmetic'),
    (('fairness_changes', 'directional', 'sex', 0, 'metrics', 'dir', 'classification'), 'unchanged', 'arithmetic'),
    (('fairness_changes', 'multigroup', 'sex', 'metrics', 'demographic_parity_difference',
      'percent_parity_distance_reduction'), -100, 'arithmetic'),
    (('fairness', 'baseline', 'group_metrics', 'sex', 'groups', 0, 'group', 'sex'), 'Male', 'Duplicate'),
    (('fairness', 'baseline', 'group_metrics', 'sex', 'groups', 0, 'support', 'low_support'), False, 'support'),
    (('fairness', 'baseline', 'group_metrics', 'intersection', 'groups'), [], 'coverage'),
    (('fairness', 'baseline', 'group_metrics', 'sex', 'groups', 0, 'rates', 'precision', 'status'), 'defined', 'status'),
    (('predictive_changes',), {}, 'coverage'),
])
def test_authentic_but_invalid_aggregate_is_rejected(fixture_root, path, value, reason):
    file = fixture_root / runner.CA01
    report = runner._strict_json(file.read_bytes())
    section = report
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    file.write_bytes(json.dumps(report).encode())
    with pytest.raises(ValueError, match=reason):
        run(fixture_root)
    clean(fixture_root)


def test_tampering_rejected_before_json_parse(fixture_root, monkeypatch):
    path = fixture_root / runner.CA01
    data = path.read_bytes()
    path.write_bytes(data + b' ')
    monkeypatch.setattr(runner, '_strict_json', lambda *args: pytest.fail('Parsed unverified input'))
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        runner.run_monitoring(fixture_root, synthetic=True, fixture_identity=runner._fingerprint(data))
    clean(fixture_root)


def test_matching_overall_counts_do_not_mask_bad_intersectional_marginals(fixture_root):
    path = fixture_root / runner.CA01
    report = runner._strict_json(path.read_bytes())
    groups = report['fairness']['baseline']['group_metrics']['intersection']['groups']
    female, male = [next(row for row in groups if row['group'] == {'sex': sex, 'race': 'Black'})
                    for sex in ('Female', 'Male')]
    female['group'], male['group'] = male['group'], female['group']
    path.write_bytes(json.dumps(report).encode())
    with pytest.raises(ValueError, match='Intersectional marginal'):
        run(fixture_root)
    clean(fixture_root)


@pytest.mark.parametrize('payload', [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}',
                                     b'{"x":-Infinity}', b'{"x":1e999}', b'{"x":"\xff"}'])
def test_strict_json_rejects_invalid_payload(payload):
    with pytest.raises(ValueError):
        runner._strict_json(payload)


def test_production_root_isolation_and_full_checkpoint_gate(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='separate fixture root'):
        runner.run_monitoring(runner._repository(), synthetic=True, fixture_identity={})
    monkeypatch.setattr(runner, '_repository', lambda: tmp_path.resolve())
    monkeypatch.setattr(runner, '_head', lambda root: runner.CHECKPOINT[:7])
    monkeypatch.setattr(Path, 'read_bytes', lambda path: pytest.fail('Opened CA-01 before checkpoint verification'))
    with pytest.raises(ValueError, match='checkout mismatch'):
        runner.run_monitoring()
    clean(tmp_path)


def test_escape_and_active_resource_rejection():
    markup = runner._table('Title " < >', ('Header',), [('<script>alert(1)</script> &',)])
    assert '&lt;script&gt;alert(1)&lt;/script&gt; &amp;' in markup
    assert 'aria-label="Title &quot; &lt; &gt;"' in markup
    with pytest.raises(ValueError, match='external resource'):
        runner._validate_dashboard(b'<img src="https://example.invalid/">', '')


@pytest.mark.parametrize('relative', runner.OUTPUTS)
def test_existing_output_preserved(fixture_root, relative):
    target = fixture_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b'owner')
    with pytest.raises(FileExistsError):
        run(fixture_root)
    assert target.read_bytes() == b'owner'
    clean(fixture_root, (relative,))


@pytest.mark.parametrize('failure', ['late_collision', 'partial_write', 'fingerprint', 'staged_dashboard'])
def test_failed_publication_rolls_back_and_cleans_stage(fixture_root, monkeypatch, failure):
    report = fixture_root / runner.REPORT
    dashboard = fixture_root / runner.DASHBOARD
    copy = runner.shutil.copyfileobj
    validate = runner._validate_dashboard

    def alter(source, destination):
        target = Path(destination.name)
        copy(source, destination)
        if target == dashboard and failure == 'late_collision':
            report.write_bytes(b'late owner')
        if target == report and failure == 'partial_write':
            raise OSError('copy failed')
        if target == report and failure == 'fingerprint':
            destination.write(b'changed')

    monkeypatch.setattr(runner.shutil, 'copyfileobj', alter)
    if failure == 'staged_dashboard':
        monkeypatch.setattr(runner, '_validate_dashboard', lambda data, expected: validate(data + b'x', expected))
    with pytest.raises((OSError, ValueError)):
        run(fixture_root)
    if failure == 'late_collision':
        assert report.read_bytes() == b'late owner'
    clean(fixture_root, (runner.REPORT,) if failure == 'late_collision' else ())
