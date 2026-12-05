import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import pytest

from src import showcase_dashboard as dashboard


def _metric(value, status='defined'):
    return {'value': value, 'status': status}


@pytest.fixture
def reports():
    """Build paired synthetic aggregates without scientific imports or row-level inputs."""
    def partition(base, mitigated, first_matrix, second_matrix, offset):
        predictive = []
        for metric in dashboard.PREDICTIVE:
            a, b = ((_metric(None, 'no_predicted_positives'), _metric(mitigated)) if metric == 'precision'
                    else (_metric(base), _metric(mitigated)))
            predictive.append({'id': 'predictive.' + metric, 'category': 'predictive', 'metric': metric,
                               'baseline': a, 'mitigated': b, 'delta': None if a['value'] is None else mitigated-base,
                               'classification': 'not_evaluable' if a['value'] is None else 'improved'})
        directional = [('sex', 'Female', 'Male')] + [('race', x, 'White') for x in ('A', 'B', 'C', 'D')]
        fairness = []
        for scheme, comparison, reference in directional:
            for metric in ('spd', 'dir', 'eoppd', 'fpr_difference', 'eoddsd'):
                fairness.append({'id': f'{scheme}.{comparison}.{metric}', 'category': 'directional', 'metric': metric,
                                 'scheme': scheme, 'comparison': comparison, 'reference': reference})
        for scheme in dashboard.GROUPS:
            for metric in ('demographic_parity_difference', 'demographic_parity_ratio', 'tpr_difference',
                           'fpr_difference', 'equalized_odds_difference', 'equalized_odds_ratio'):
                fairness.append({'id': f'{scheme}.{metric}', 'category': 'multigroup', 'metric': metric,
                                 'scheme': scheme})
        for row in fairness:
            ideal = int(row['metric'] == 'dir' or row['metric'].endswith('_ratio'))
            row.update(baseline=_metric(.5), mitigated=_metric(.25), delta=-.25, ideal=ideal,
                       baseline_parity_distance=.5, mitigated_parity_distance=abs(ideal-.25),
                       parity_improvement=.5-abs(ideal-.25), percent_parity_distance_reduction=50 if not ideal else -50,
                       classification='deteriorated' if ideal else 'improved')
        groups = []
        for scheme, size in dashboard.GROUPS.items():
            for i in range(size):
                label = '<script>&' if i == 0 else f'{scheme} {i}'
                group = {'sex': label} if scheme == 'sex' else {'race': label}
                if scheme == 'intersection':
                    group['sex'] = 'Female'
                groups.append({'id': f'group.{scheme}.{i}', 'scheme': scheme, 'group': group,
                               'rates': {k: {'baseline': _metric(base), 'mitigated': _metric(mitigated)}
                                         for k in dashboard.RATES}})
        outcomes = {name: {'observations': 20 + offset, 'actual_counts': {'0': 10 + offset, '1': 10},
                           'confusion_matrix': matrix, 'metrics': {r['metric']: r[name] for r in predictive}}
                    for name, matrix in zip(dashboard.MODELS, (first_matrix, second_matrix))}
        flags = [{'id': 'flag.undefined', 'record_id': 'predictive.precision', 'category': 'undefined_metric'}]
        population = {'rows': 20 + offset, 'distinct_profiles': 17 + offset, 'actual_counts': {'0': 10 + offset, '1': 10}}
        return population, outcomes, predictive, fairness, groups, flags

    a, b = (partition(.5, .75, [[5,5],[5,5]], [[7,3],[2,8]], 0),
            partition(.6, .8, [[9,3],[5,5]], [[11,1],[3,7]], 2))
    metadata = {'metadata': {'execution_mode': 'synthetic'}}
    ca = metadata | {'evaluation_contract': {'population': a[0]},
                     'predictive_reproduction': {k: {'observed': v} for k, v in a[1].items()}}
    mon = metadata | dict(zip(('predictive_diagnostics','fairness_diagnostics','group_outcomes','absolute_indicators'),a[2:]))
    mon['policy'] = {'selection_ratio_screening_threshold': .8, 'support_thresholds': {
        'total': 30, 'actual_positive': 10, 'actual_negative': 10}}
    effects = [x | {'validation': x, 'test': y, 'classification': 'unchanged_both'}
               for x, y in zip(a[2]+a[3], b[2]+b[3], strict=True)]
    transfers = {k: [{'id': x['id'], 'validation': x[k], 'test': y[k]}
                     for x, y in zip(a[2]+a[3], b[2]+b[3], strict=True)] for k in dashboard.MODELS}
    final = metadata | {'test_mitigation': dict(zip(('predictive','fairness','group_outcomes'), b[2:5])),
                        'protected_test': {'population': b[0]}, 'predictive_results': b[1],
                        'diagnostics': {'absolute_indicators': b[5]},
                        'generalization': {'mitigation_effects': effects, 'within_model_validation_to_test': transfers}}
    return ca, mon, final


@pytest.fixture
def isolated(tmp_path, reports):
    identities = {}
    for (label,(relative,_,_)), r in zip(dashboard.SOURCES.items(), reports, strict=True):
        p = tmp_path / relative
        p.parent.mkdir(exist_ok=True, parents=True)
        data = json.dumps(r, allow_nan=False).encode()
        p.write_bytes(data)
        identities[label] = len(data), hashlib.sha256(data).hexdigest()
    (tmp_path / dashboard.OUTPUT).parent.mkdir(parents=True)
    return tmp_path, identities


@pytest.mark.parametrize('value', [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}',
                                   b'{"a":1e999}', b'{"a":"\xff"}'])
def test_strict_json_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        dashboard.strict_json(value)


def test_script_data_escapes_closing_tags_and_round_trips():
    sample = {'label': '</ScRiPt><script>alert("é")</script>&.\u2028', 'status': None}
    data = dashboard.embedded_json(sample)
    assert not any(c in data for c in '<>&')
    assert json.loads(data) == sample
    with pytest.raises(ValueError):
        dashboard.embedded_json({'value': float('inf')})


def test_checkpoint_rejected_before_opening_aggregate(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, '_repository', lambda: tmp_path)
    monkeypatch.setattr(dashboard, '_head', lambda root: dashboard.CHECKPOINT[:7])
    monkeypatch.setattr(Path, 'read_bytes', lambda p: pytest.fail('read before checkpoint'))
    with pytest.raises(ValueError, match='checkout mismatch'):
        dashboard.run()


def test_synthetic_cannot_read_from_production():
    with pytest.raises(ValueError, match='execution root'):
        dashboard.run(dashboard._repository(), fixture_identities={})


@pytest.mark.parametrize('label', dashboard.SOURCES)
def test_tampered_aggregate_rejected(isolated, label):
    root, identities = isolated
    path = root / dashboard.SOURCES[label][0]
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        dashboard.run(root, fixture_identities=identities)
    assert not (root / dashboard.OUTPUT).exists()


@pytest.mark.parametrize('kind', ['metric', 'fairness', 'groups', 'indicator', 'transfer'])
def test_incomplete_aggregate_coverage_is_rejected(reports, kind):
    _, mon, final = reports
    if kind == 'transfer':
        final['generalization']['within_model_validation_to_test']['baseline'].pop()
    else:
        keys = {'metric': 'predictive_diagnostics', 'fairness': 'fairness_diagnostics',
                'groups': 'group_outcomes', 'indicator': 'absolute_indicators'}
        if kind == 'indicator':
            mon[keys[kind]][0]['record_id'] = 'missing'
        else:
            mon[keys[kind]].pop()
    with pytest.raises(ValueError, match='coverage|unavailable'):
        dashboard.build_payload(*reports, synthetic=True)


def test_publication_covers_both_partitions_and_keeps_originals(isolated, monkeypatch):
    root, identities = isolated
    original_html = root / 'outputs/reports/monitoring_dashboard.html'
    original_html.write_bytes(b'original HTML')
    allowed = {relative for relative,_,_ in dashboard.SOURCES.values()}
    source = {p: (root / p).read_bytes() for p in allowed}
    open_path = Path.open
    reads = []

    def guard(path, *args, **kwargs):
        relative = path.relative_to(root).as_posix()
        assert relative in allowed | {dashboard.OUTPUT, 'outputs/reports/monitoring_dashboard.html'}
        reads.append(relative)
        return open_path(path,*args,**kwargs)

    monkeypatch.setattr(Path, 'open', guard)
    result = dashboard.run(root, fixture_identities=identities)
    assert set(reads) == allowed | {dashboard.OUTPUT}
    data = (root / dashboard.OUTPUT).read_bytes()
    encoded = re.search(rb'<script type="application/json" id="aggregate-data">(.*?)</script>',data,re.S)[1]
    payload = dashboard.strict_json(encoded)
    assert result['sha256'] == hashlib.sha256(data).hexdigest()
    assert not b'\r' in data and data.endswith(b'\n')
    for p, n, accuracy in (('validation',20,.5),('test',22,.6)):
        partition = payload['partitions'][p]
        assert partition['population']['rows'] == n
        assert partition['predictive'][0]['baseline']['value'] == accuracy
        assert [len(partition[k]) for k in ('predictive','fairness','groups','indicators')] == [10,43,17,1]
        assert sum(len(g['rates']) for g in partition['groups']) == 221
        assert partition['predictive'][2]['baseline'] == {'value': None, 'status': 'no_predicted_positives'}
    assert len(payload['effects']) == 53 and all(len(rows)==53 for rows in payload['transfers'].values())
    assert all((root / p).read_bytes() == raw for p, raw in source.items())
    assert original_html.read_bytes() == b'original HTML'


def test_exclusive_collision_preserves_existing_output(isolated):
    root, identities = isolated
    path = root / dashboard.OUTPUT
    path.write_bytes(b'owner')
    with pytest.raises(FileExistsError):
        dashboard.run(root,fixture_identities=identities)
    assert path.read_bytes() == b'owner'


def test_template_uses_local_controls_and_safe_dom_sinks():
    class Inspect(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key,value in attrs:
                assert key not in ('src','srcset') and not key.startswith('on')
                if key=='href':
                    assert value.startswith('#')

    Inspect().feed(dashboard.HTML)
    assert 'default-src \'none\'' in dashboard.HTML
    for id in ('partition','fair-scheme','fair-comparison','fair-metric','group-scheme','group-name','group-metric',
               'effect-family','transfer-model','indicator-category'):
        assert f'id="{id}"' in dashboard.HTML and repr(id) in dashboard.SCRIPT
    assert not any(k in dashboard.SCRIPT for k in ('innerHTML','outerHTML','insertAdjacentHTML','fetch('))
    assert 'textContent' in dashboard.SCRIPT and 'addEventListener' in dashboard.SCRIPT
    source = Path(dashboard.__file__).read_text(encoding='utf-8')
    assert not any(f'import {name}' in source for name in ('joblib','pandas','sklearn','fairlearn'))
