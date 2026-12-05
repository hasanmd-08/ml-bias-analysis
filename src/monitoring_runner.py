"""Build offline validation diagnostics from the authenticated comparison aggregate."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from html import escape
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

CHECKPOINT = '648ee2ec7c209825812bcb58ab116f4a21dd3a28'
UPSTREAM_CHECKPOINT = '08c6bbb154e79d2a4181375350871b3f9577a02d'
CA01 = 'outputs/metrics/comparison_summary.json'
CA01_ID = {'bytes': 389321, 'sha256': 'bb5320c9565e9986c818ec9e40d59e79f240a98cfe203233f9c31508c44c7a42'}
DASHBOARD = 'outputs/reports/monitoring_dashboard.html'
REPORT = 'outputs/metrics/monitoring_summary.json'
OUTPUTS = (DASHBOARD, REPORT)
ATOL = 1e-12
SCREENING_RATIO = .80
MODELS = ('baseline', 'mitigated')
PREDICTIVE = ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1', 'roc_auc',
              'average_precision', 'log_loss', 'majority_class_accuracy')
DIRECTIONAL = ('spd', 'dir', 'eoppd', 'fpr_difference', 'eoddsd')
MULTIGROUP = ('demographic_parity_difference', 'demographic_parity_ratio', 'tpr_difference',
              'fpr_difference', 'equalized_odds_difference', 'equalized_odds_ratio')
RATIOS = {'dir', 'demographic_parity_ratio', 'equalized_odds_ratio'}
RATES = ('population_share', 'actual_positive_rate', 'selection_rate', 'accuracy', 'balanced_accuracy',
         'precision', 'tpr', 'tnr', 'fpr', 'fnr', 'f1', 'recall', 'specificity')
SUPPORT = {'total': 30, 'actual_positive': 10, 'actual_negative': 10}
DOMAINS = {'sex': ('Female', 'Male'),
           'race': ('Amer-Indian-Eskimo', 'Asian-Pac-Islander', 'Black', 'Other', 'White')}
SCHEMES = {'sex': ('sex',), 'race': ('race',), 'intersection': ('sex', 'race')}
CONTRASTS = {'sex': ('Male', ('Female',)), 'race': ('White', DOMAINS['race'][:-1])}
STATUSES = ('improved', 'deteriorated', 'unchanged', 'not_evaluable')
LIMITATIONS = [
    'This is a fixed, offline comparison on a development validation partition.',
    'The 0.80 selection-rate ratio is a descriptive screening heuristic. Directional ratios retain their reference.',
    'Directional and between-group indicators overlap. Their counts do not represent independent fairness dimensions.',
    'Small groups have limited support. Historical labels may encode bias.',
    'The diagnostics establish no temporal drift, causal effect, statistical significance, legal compliance, '
    'or deployment readiness.',
    'Publication assumes stable filesystem paths. An interruption can leave partial outputs and rollback can fail.',
]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _strict_json(data):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), 'Duplicate JSON key.')
        return result

    def invalid(text):
        raise ValueError(f'Nonfinite JSON number: {text}.')

    def finite(text):
        value = float(text)
        return value if math.isfinite(value) else invalid(text)

    return json.loads(data.decode('utf-8'), object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)


def _fingerprint(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.isclose(a, b, abs_tol=ATOL, rel_tol=0)
    return a == b


def _classify(advantage):
    if advantage is None:
        return 'not_evaluable'
    if abs(advantage) <= ATOL:
        return 'unchanged'
    return 'improved' if advantage > 0 else 'deteriorated'


def _value(metric):
    value, status = metric['value'], metric['status']
    _require(isinstance(status, str) and bool(status)
             and ((value is None and status != 'defined') or
                  (type(value) in (int, float) and math.isfinite(value) and status == 'defined')),
             'Invalid upstream metric value or status.')
    return value


def _change(first, second):
    a, b = _value(first), _value(second)
    delta = None if a is None or b is None else b - a
    return {'baseline': first, 'mitigated': second, 'delta': delta,
            'status': 'not_evaluable' if delta is None else 'evaluated'}


def _parity(change, ideal):
    a, b = (change[model]['value'] for model in MODELS)
    left, right = (None if value is None else abs(value - ideal) for value in (a, b))
    improvement = None if left is None or right is None else left - right
    percent, percent_status = None, 'not_evaluable'
    if improvement is not None:
        if left <= ATOL:
            percent_status = 'baseline_distance_within_tolerance'
        else:
            percent, percent_status = 100 * (improvement / left), 'defined'
    return change | {'ideal': ideal, 'baseline_parity_distance': left, 'mitigated_parity_distance': right,
                     'parity_improvement': improvement, 'classification': _classify(improvement),
                     'percent_parity_distance_reduction': percent, 'percent_status': percent_status}


def _metrics(values, names, context):
    _require(values.keys() == set(names), f'Incomplete metric coverage: {context}.')
    return {key: _value(values[key]) for key in names}


def _rate(a, b):
    return a / b if b else None


def _assert_metric(metric, value, reason='defined'):
    _require(_same(_value(metric), value) and (value is not None or metric['status'] == reason),
             'Aggregate metric disagrees with its denominators or status.')


def _group(group, population):
    matrix = group['confusion_matrix']
    _require(group['label_order'] == [0, 1] and len(matrix) == 2 and all(len(row) == 2 for row in matrix)
             and all(type(n) is int and n >= 0 for row in matrix for n in row), 'Invalid group confusion matrix.')
    (tn, fp), (fn, tp) = matrix
    n, positive, negative = tn + fp + fn + tp, tp + fn, tn + fp
    counts = {'total': n, 'actual_positive': positive, 'actual_negative': negative,
              'predicted_positive': tp + fp, 'predicted_negative': tn + fn}
    _require(0 < n <= population and _same(group['counts'], counts), 'Group counts do not match the matrix.')
    conditions = {key: counts[key] >= threshold for key, threshold in SUPPORT.items()}
    _require(group['support'] == {'conditions': conditions, 'low_support': not all(conditions.values()),
                                 'warnings': [f'below_minimum_{key}' for key in conditions if not conditions[key]]},
             'Group support does not match the accepted thresholds.')
    tpr, tnr = _rate(tp, positive), _rate(tn, negative)
    expected = {
        'population_share': (n / population, 'defined'), 'actual_positive_rate': (positive / n, 'defined'),
        'selection_rate': ((tp + fp) / n, 'defined'), 'accuracy': ((tp + tn) / n, 'defined'),
        'balanced_accuracy': ((tpr + tnr) / 2 if positive and negative else None, 'requires_both_classes'),
        'precision': (_rate(tp, tp + fp), 'no_predicted_positives'),
        'tpr': (tpr, 'no_actual_positives'), 'recall': (tpr, 'no_actual_positives'),
        'tnr': (tnr, 'no_actual_negatives'), 'specificity': (tnr, 'no_actual_negatives'),
        'fpr': (_rate(fp, negative), 'no_actual_negatives'), 'fnr': (_rate(fn, positive), 'no_actual_positives'),
        'f1': (_rate(2 * tp, 2 * tp + fp + fn), 'no_actual_or_predicted_positives'),
    }
    _metrics(group['rates'], RATES, 'group outcomes')
    for key, (value, reason) in expected.items():
        _assert_metric(group['rates'][key], value, reason)


def _sums(groups):
    return [[sum(g['confusion_matrix'][i][j] for g in groups) for j in range(2)] for i in range(2)]


def _group_index(model, evaluation, population):
    overall = model['overall']
    _group(overall, population['rows'])
    _require(overall['group'] == {} and overall['counts']['total'] == population['rows']
             and overall['confusion_matrix'] == evaluation['confusion_matrix']
             and {'0': overall['counts']['actual_negative'], '1': overall['counts']['actual_positive']}
             == evaluation['actual_counts'] == population['actual_counts']
             and {'0': overall['counts']['predicted_negative'], '1': overall['counts']['predicted_positive']}
             == evaluation['predicted_counts'] and evaluation['label_order'] == [0, 1]
             and evaluation['observations'] == population['rows'], 'Predictive and group populations disagree.')
    result = {}
    _require(model['group_metrics'].keys() == SCHEMES.keys(), 'Invalid grouping schemes.')
    for scheme, columns in SCHEMES.items():
        section = model['group_metrics'][scheme]
        groups = {}
        for row in section['groups']:
            identity = row['group']
            _require(identity.keys() == set(columns) and all(identity[k] in DOMAINS[k] for k in columns),
                     'Invalid demographic identity.')
            key = tuple(identity[k] for k in columns)
            _require(key not in groups, 'Duplicate demographic identity.')
            _group(row, population['rows'])
            groups[key] = row
        _require(len(groups) == math.prod(len(DOMAINS[k]) for k in columns)
                 and _sums(groups.values()) == overall['confusion_matrix']
                 and section['reconciliation'] == dict.fromkeys(('counts', 'confusion', 'population_share'), True),
                 'Incomplete demographic coverage or inconsistent group reconciliation.')
        result[scheme] = groups
    for i, scheme in enumerate(('sex', 'race')):
        for (label,), group in result[scheme].items():
            marginal = [row for key, row in result['intersection'].items() if key[i] == label]
            _require(_sums(marginal) == group['confusion_matrix'], 'Intersectional marginal does not reconcile.')
    return result


def _verify_directional(metrics, reference, comparison):
    ref, comp = (group['rates'] for group in (reference, comparison))
    sr, sc = (rates['selection_rate']['value'] for rates in (ref, comp))
    _assert_metric(metrics['spd'], sc - sr)
    _assert_metric(metrics['dir'], _rate(sc, sr), 'zero_reference_selection_rate')
    gaps = []
    for key, rate in (('eoppd', 'tpr'), ('fpr_difference', 'fpr')):
        left, right = ref[rate]['value'], comp[rate]['value']
        gap = None if left is None or right is None else right - left
        _assert_metric(metrics[key], gap, f'undefined_{rate}')
        gaps.append(gap)
    _assert_metric(metrics['eoddsd'], None if None in gaps else max(map(abs, gaps)),
                   'undefined_odds_components')


def _verify_multigroup(metrics, groups):
    def spread(rate, ratio=False):
        values = [row['rates'][rate]['value'] for row in groups]
        if None in values:
            return None, 'undefined_group_rate'
        if ratio:
            return _rate(min(values), max(values)), 'zero_maximum_rate'
        return max(values) - min(values), 'defined'

    tpr, fpr = spread('tpr'), spread('fpr')
    difference = [tpr[0], fpr[0]]
    ratios = [spread(rate, ratio=True)[0] for rate in ('tpr', 'fpr')]
    expected = (spread('selection_rate'), spread('selection_rate', True), tpr, fpr,
                (None if None in difference else max(difference), 'undefined_odds_components'),
                (None if None in ratios else min(ratios), 'undefined_odds_components'))
    for name, (value, reason) in zip(MULTIGROUP, expected):
        _assert_metric(metrics[name], value, reason)


def _comparisons(records, published, first, second, names, context, scope):
    for metrics in (published, first, second):
        _require(metrics.keys() == set(names), f'Incomplete {scope} comparison coverage.')
    for key in names:
        change = _change(first[key], second[key])
        if scope == 'predictive':
            delta = change['delta']
            advantage = -delta if key == 'log_loss' and delta is not None else delta
            expected = change
            change = change | {'classification': _classify(advantage)}
        else:
            change = _parity(change, int(key in RATIOS))
            expected = change
        _require(_same(expected, published[key]), f'Published {scope} arithmetic mismatch: {key}.')
        records.append(context | {'id': '.'.join((scope, *context.get('key', []), key)),
                                  'category': scope, 'metric': key, **change})


def _fairness_records(source, models, groups):
    records = []
    upstream = source['fairness_changes']
    _require(upstream.keys() == {'directional', 'multigroup', 'group_outcomes'}
             and upstream['directional'].keys() == CONTRASTS.keys()
             and upstream['multigroup'].keys() == SCHEMES.keys()
             and all(model['pairwise_fairness'].keys() == CONTRASTS.keys()
                     and model['multigroup_fairness'].keys() == SCHEMES.keys() for model in models),
             'Invalid fairness comparison schemes.')
    for scheme, (reference, comparisons) in CONTRASTS.items():
        published = upstream['directional'][scheme]
        sections = [model['pairwise_fairness'][scheme] for model in models]
        for entries in (published, *sections):
            _require(len(entries) == len(comparisons) and {e['comparison'] for e in entries} == set(comparisons),
                     'Invalid directional contrast coverage.')
        for label in comparisons:
            p, a, b = [next(e for e in entries if e['comparison'] == label) for entries in (published, *sections)]
            for entry, index in zip((a, b), groups):
                _verify_directional(entry['metrics'], index[scheme][(reference,)], index[scheme][(label,)])
            low = [row['group'] for role in (reference, label) if
                   (row := groups[0][scheme][(role,)])['support']['low_support']]
            expected = {'reference': reference, 'comparison': label, 'low_support_groups': low}
            if scheme == 'race':
                expected['primary'] = label == 'Black'
            _require(all({k: v for k, v in e.items() if k != 'metrics'} == expected for e in (p, a, b)),
                     'Directional reference orientation or support mismatch.')
            _comparisons(records, p['metrics'], a['metrics'], b['metrics'], DIRECTIONAL,
                         {'key': [scheme, label, reference], 'scheme': scheme,
                          'comparison': label, 'reference': reference}, 'directional')
    for scheme in SCHEMES:
        p = upstream['multigroup'][scheme]
        a, b = (model['multigroup_fairness'][scheme] for model in models)
        for entry, index in zip((a, b), groups):
            _verify_multigroup(entry['metrics'], list(index[scheme].values()))
        low = [row['group'] for row in groups[0][scheme].values() if row['support']['low_support']]
        _require(all(e['low_support_groups'] == low for e in (p, a, b)), 'Multigroup support mismatch.')
        _comparisons(records, p['metrics'], a['metrics'], b['metrics'], MULTIGROUP,
                     {'key': [scheme], 'scheme': scheme}, 'multigroup')
    return records


def _group_records(upstream, groups):
    records = []
    _require(upstream.keys() == SCHEMES.keys(), 'Invalid group comparison schemes.')
    for scheme, columns in SCHEMES.items():
        published = {tuple(row['group'][c] for c in columns): row for row in upstream[scheme]}
        _require(len(upstream[scheme]) == len(published) and published.keys() == groups[0][scheme].keys(),
                 'Invalid group comparison identities.')
        for key, a in sorted(groups[0][scheme].items()):
            b, p = groups[1][scheme][key], published[key]
            _require(a['support'] == b['support'] == p['support'] and all(a['counts'][k] == b['counts'][k]
                     for k in SUPPORT), 'Group population or support changed between models.')
            rates = {k: _change(a['rates'][k], b['rates'][k]) for k in RATES}
            counts = {k: {'baseline': value, 'mitigated': b['counts'][k], 'delta': b['counts'][k] - value}
                      for k, value in a['counts'].items()}
            _require(_same(rates, p['rates']) and _same(counts, p['counts']),
                     'Published group outcome changes do not reconcile.')
            records.append({'id': '.'.join(('group', scheme, *key)), 'scheme': scheme, 'group': a['group'],
                            'support': a['support'], 'counts': counts, 'rates': rates,
                            'confusion_matrices': {name: row['confusion_matrix'] for name, row in zip(MODELS, (a, b))}})
    return records


def _aggregate(source, synthetic):
    metadata, provenance = source['metadata'], source['provenance']
    mode, phase = ('synthetic', 'C01') if synthetic else ('production', 'C02')
    _require(tuple(metadata[k] for k in ('schema_version', 'task', 'stage', 'execution_mode', 'phase')) ==
             (1, 'MIN-TASK-009', 'S09', mode, phase)
             and datetime.fromisoformat(metadata['execution_started_utc']).utcoffset() == timezone.utc.utcoffset(None)
             and provenance['accepted_checkpoint'] == UPSTREAM_CHECKPOINT
             and provenance['head_verified'] is (provenance['source_checkout_head'] == UPSTREAM_CHECKPOINT)
             and (synthetic or provenance['head_verified']), 'Invalid CA-01 execution or upstream checkpoint.')
    _require(_same(source['support_policy']['thresholds'], SUPPORT)
             and source['comparison_policy'] == {'delta': 'mitigated minus baseline',
                 'parity_improvement': 'baseline distance minus mitigated distance',
                 'absolute_tolerance': ATOL, 'relative_tolerance': 0}, 'Invalid upstream diagnostic policy.')
    evaluation = source['evaluation_contract']
    population = evaluation['population']
    _require(evaluation['partition'] == 'validation' and evaluation['fit_count'] == 0
             and evaluation['transformation_count'] == 1
             and source['prediction_contract']['unweighted'] is True
             and source['input_fingerprints']['record_access_scope'] == ['data/processed/validation.csv']
             and population['rows'] == population['unique_record_ids']
             and 0 < population['distinct_profiles'] <= population['rows']
             and (synthetic or (population['rows'], population['distinct_profiles'], population['actual_counts'])
                  == (7815, 6345, {'0': 5943, '1': 1872})), 'Invalid CA-01 validation scope.')
    predictive, models, groups = [], [], []
    metrics = []
    for name in MODELS:
        evidence = source['predictive_reproduction'][name]
        observed, reference = evidence['observed'], evidence['reference']
        values = _metrics(observed['metrics'], PREDICTIVE, name)
        _require(evidence['status'] == 'matched' and evidence['absolute_tolerance'] == ATOL
                 and all(evidence['exact_checks'].values()) and _same(observed, reference),
                 'Upstream predictive reproduction failed.')
        _require(all(value is None or 0 <= value <= (math.inf if key == 'log_loss' else 1)
                     for key, value in values.items()), 'Predictive metric outside its range.')
        metrics.append(observed['metrics'])
        models.append(source['fairness'][name])
        groups.append(_group_index(models[-1], observed, population))
        overall = models[-1]['overall']
        for key in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1'):
            _require(_same(observed['metrics'][key], overall['rates'][key]), 'Overall predictive rates disagree.')
        _assert_metric(observed['metrics']['majority_class_accuracy'],
                       max(population['actual_counts'].values()) / population['rows'])
    reproduction = source['baseline_fairness_reproduction']
    _require(reproduction['status'] == 'matched' and reproduction['absolute_tolerance'] == ATOL
             and reproduction['relative_tolerance'] == 0, 'Upstream baseline fairness reproduction failed.')
    _comparisons(predictive, source['predictive_changes'], *metrics, PREDICTIVE, {}, 'predictive')
    return (predictive, _fairness_records(source, models, groups),
            _group_records(source['fairness_changes']['group_outcomes'], groups))


def _indicators(predictive, fairness, groups):
    indicators = []

    def add(category, record, model=None, metric=None, **evidence):
        parts = [category, record['id'], *([metric] if metric else []), *([model] if model else [])]
        indicators.append({'id': '.'.join(parts), 'category': category, 'record_id': record['id'],
                           'status': 'flagged', 'model': model, 'metric': metric or record.get('metric'), **evidence})

    for entry in (*predictive, *fairness):
        if entry['classification'] == 'not_evaluable':
            add('not_evaluable', entry)
        distance = entry.get('mitigated_parity_distance')
        if distance is not None and distance > ATOL:
            add('remaining_parity_distance', entry, 'mitigated', value=distance, ideal=entry['ideal'])
        for model in MODELS:
            value = entry[model]['value']
            if value is None:
                add('undefined_metric', entry, model, value=None, reason=entry[model]['status'])
            elif entry['metric'] in {'dir', 'demographic_parity_ratio'} and value < SCREENING_RATIO:
                add('selection_ratio_below_threshold', entry, model, value=value, threshold=SCREENING_RATIO,
                    reference=entry.get('reference'), comparison=entry.get('comparison'))
    for entry in groups:
        if entry['support']['low_support']:
            add('low_support', entry, reasons=entry['support']['warnings'])
        for metric, values in entry['rates'].items():
            if values['status'] == 'not_evaluable':
                add('not_evaluable', entry, metric=metric)
            for model in MODELS:
                if values[model]['value'] is None:
                    add('undefined_metric', entry, model, metric, value=None, reason=values[model]['status'])
                if metric == 'selection_rate' and values[model]['value'] == 0:
                    add('zero_selection_rate', entry, model, metric, value=0)
    return sorted(indicators, key=lambda entry: (entry['category'], entry['id']))


METRIC_LABELS = {'spd': 'Selection-rate difference', 'dir': 'Selection-rate ratio',
                 'eoppd': 'True positive rate difference', 'fpr_difference': 'False positive rate difference',
                 'tpr_difference': 'True positive rate difference', 'eoddsd': 'Equalized-odds difference',
                 'roc_auc': 'ROC AUC', 'tpr': 'True positive rate', 'fpr': 'False positive rate'}
TITLES = {'sex': 'Sex', 'race': 'Race', 'intersection': 'Sex × Race'}
STYLE = """
* { box-sizing: border-box }
body { margin: 0; background: #eef3f6; color: #182f3a; font: 1rem/1.5 system-ui, sans-serif }
main { max-width: 86rem; margin: auto; padding: clamp(1rem,4vw,3rem) }
header { background: #123b46; color: white; padding: clamp(1.4rem,4vw,3rem); border-radius: 1rem }
h1,h2,h3,p { margin-top: 0 }
header p { margin-bottom: 0; max-width: 66ch }
section { margin-top: 1.6rem; background: white; padding: clamp(.9rem,2vw,1.6rem); border-radius: .75rem }
.cards { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit,minmax(min(100%,14rem),1fr)) }
.cards article { background: #e6f1ef; border-left: .3rem solid #29796d; border-radius: .5rem; padding: 1rem }
.cards p { margin: .25rem 0 0 }
.number { font-variant-numeric: tabular-nums; font-weight: 650 }
.scroll { overflow-x: auto; margin: 1rem 0 }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums }
caption { text-align: left; font-weight: 700; padding-bottom: .4rem }
th,td { text-align: left; padding: .55rem .7rem; border-bottom: 1px solid #d6e1e4; vertical-align: top }
thead { background: #dcebed }
tbody tr:nth-child(even) { background: #f4f8f9 }
summary { cursor: pointer; font-weight: 650; padding: .35rem 0 }
.scroll:focus-visible,summary:focus-visible { outline: 3px solid #29796d; outline-offset: 2px }
"""


def _label(value):
    return METRIC_LABELS.get(value, str(value).replace('_', ' ').capitalize())


def _number(value):
    if value is None:
        return '—'
    if value != 0 and abs(value) < .00005:
        return f'{value:.3g}'
    return f'{value:.4f}'


def _cell(metric):
    return 'Undefined (' + _label(metric['status']) + ')' if metric['value'] is None else _number(metric['value'])


def _table(title, headers, rows):
    def row(cells, heading=False):
        tags = ['th scope="col"'] * len(cells) if heading else ['th scope="row"', *(['td'] * (len(cells) - 1))]
        return '<tr>' + ''.join(f'<{tag}>{escape(str(value))}</{tag.split()[0]}>'
                                for tag, value in zip(tags, cells, strict=True)) + '</tr>'

    return (f'<div class="scroll" role="region" tabindex="0" aria-label="{escape(title)}">'
            f'<table><caption>{escape(title)}</caption><thead>{row(headers, True)}</thead>'
            f'<tbody>{"".join(row(cells) for cells in rows)}</tbody></table></div>')


def _name(entry):
    if 'group' in entry:
        return ' / '.join(entry['group'][key] for key in SCHEMES[entry['scheme']])
    if 'reference' in entry:
        return f'{entry["comparison"]} versus {entry["reference"]} · {_label(entry["metric"])}'
    if 'scheme' in entry:
        return f'{TITLES[entry["scheme"]]} · {_label(entry["metric"])}'
    return _label(entry['metric'])


def _dashboard(report):
    predictive, fairness, groups = (report[k] for k in
                                    ('predictive_diagnostics', 'fairness_diagnostics', 'group_outcomes'))
    by_id = {row['id']: row for row in (*predictive, *fairness, *groups)}
    cards = []
    for title, key in (
        ('Accuracy', 'predictive.accuracy'),
        ('Demographic parity · Female versus Male', 'directional.sex.Female.Male.spd'),
        ('Equal opportunity · Female versus Male', 'directional.sex.Female.Male.eoppd'),
    ):
        row = by_id[key]
        cards.append(f'<article><h3>{escape(title)}</h3><p class="number">{escape(_cell(row["baseline"]))} → '
                     f'{escape(_cell(row["mitigated"]))}</p><p>{escape(_label(row["classification"]))}</p></article>')

    def comparison_row(row):
        return (_name(row), _cell(row['baseline']), _cell(row['mitigated']), _number(row['delta']),
                _label(row['classification']))

    headers = ('Metric', 'Baseline', 'Mitigated', 'Signed change', 'Status')
    prediction_table = _table('Predictive comparisons', headers, map(comparison_row, predictive))
    fairness_tables = ''.join(_table(title, (*headers, 'Parity distance (B → M)', 'Parity improvement', 'Reduction (%)'),
        (comparison_row(row) + (f'{_number(row["baseline_parity_distance"])} → '
                                f'{_number(row["mitigated_parity_distance"])}',
                                _number(row['parity_improvement']),
                                _number(row['percent_parity_distance_reduction']) if
                                row['percent_status'] == 'defined' else _label(row['percent_status']))
         for row in fairness if row['category'] == category))
        for title, category in (('Directional fairness comparisons', 'directional'),
                                ('Between-group fairness comparisons', 'multigroup')))
    deteriorated = [row for row in (*predictive, *fairness) if row['classification'] == 'deteriorated']
    bad_table = _table('Comparative deterioration', headers, map(comparison_row, deteriorated)) if deteriorated else (
        '<p>No comparative deterioration was flagged.</p>')

    def indicator_row(indicator):
        label = _name(by_id[indicator['record_id']])
        if indicator['record_id'].startswith('group.') and indicator['metric']:
            label += ' · ' + _label(indicator['metric'])
        evidence = indicator.get('reason') or ', '.join(indicator.get('reasons', ()))
        if not evidence:
            evidence = _number(indicator.get('value'))
        return label, _label(indicator['category']), _label(indicator['model'] or 'comparison'), _label(evidence)

    indicators = report['absolute_indicators']
    indicator_table = _table('Absolute indicators', ('Diagnostic', 'Indicator', 'Applies to', 'Evidence'),
                             map(indicator_row, indicators))
    group_table = _table('Group support', ('Group', 'Total', 'Actual positives', 'Actual negatives', 'Support'),
                         ((_name(row), *(row['counts'][key]['baseline'] for key in SUPPORT),
                           ', '.join(map(_label, row['support']['warnings'])) or 'Meets all thresholds') for row in groups))
    group_rates = _table('Group outcome rates', ('Group', 'Rate', 'Baseline', 'Mitigated', 'Signed change'),
                         ((_name(row), _label(key), _cell(rate['baseline']), _cell(rate['mitigated']),
                           _number(rate['delta'])) for row in groups for key, rate in row['rates'].items()))
    limits = ''.join(f'<li>{escape(text)}</li>' for text in report['limitations'])
    count = report['evaluation_scope']['population']['rows']
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offline validation diagnostics</title><style>{STYLE}</style></head><body><main>
<header><h1>Offline validation diagnostics</h1><p>Baseline and training-reweighed classifiers on {count:,}
validation observations. Changes are mitigated minus baseline.</p></header>
<section><h2>Key comparisons</h2><div class="cards">{''.join(cards)}</div></section>
<section><h2>Predictive performance</h2>{prediction_table}</section>
<section><h2>Fairness comparisons</h2>{fairness_tables}</section>
<section><h2>Deterioration diagnostics</h2>{bad_table}</section>
<section><h2>Unresolved disparities and other indicators</h2>{indicator_table}</section>
<section><h2>Group support and undefined metrics</h2>{group_table}
<details><summary>All group outcome rates</summary>{group_rates}</details></section>
<section><h2>Methodology and limitations</h2><p>Fairness improvement is baseline minus mitigated
distance from parity. Difference metrics target zero and ratios target one. Absolute tolerance is
1e-12 with zero relative tolerance. The screening threshold is strictly below 0.80.</p><ul>{limits}</ul></section>
</main></body></html>
"""


def _validate_dashboard(data, expected):
    class Audit(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags = Counter()

        def handle_starttag(self, tag, attrs):
            self.tags[tag] += 1
            _require(tag not in {'script', 'link', 'base', 'iframe', 'object', 'img', 'embed'}
                     and not any(k.startswith('on') or k in {'src', 'href', 'srcset'} for k, _ in attrs),
                     'Dashboard contains an active or external resource.')

    text = data.decode('utf-8')
    audit = Audit()
    audit.feed(text)
    audit.close()
    _require(text == expected and text.endswith('\n') and '\r' not in text
             and all(audit.tags[tag] == 1 for tag in ('html', 'main', 'title', 'h1', 'style'))
             and audit.tags['table'] >= 6, 'Staged dashboard validation failed.')


def _publish(root, stage, identities):
    created = []
    try:
        for relative in OUTPUTS:
            destination = root / relative
            _require(destination.parent.resolve() == destination.parent, 'Monitoring output parent redirects.')
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                created.append(destination)
                with (stage / relative).open('rb') as source:
                    shutil.copyfileobj(source, stream)
        for relative in OUTPUTS:
            _require(_fingerprint((root / relative).read_bytes()) == identities[relative],
                     f'Published monitoring fingerprint mismatch: {relative}.')
    except BaseException as error:
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup:
                error.add_note(f'Monitoring rollback failed for {path}: {cleanup}')
        raise


def _stage(root, report):
    with TemporaryDirectory(prefix='monitoring_stage_', dir=root) as folder:
        stage = Path(folder)
        html = _dashboard(report)
        dashboard, summary = (stage / relative for relative in OUTPUTS)
        for path in (dashboard, summary):
            path.parent.mkdir(parents=True, exist_ok=True)
        dashboard.write_bytes(html.encode('utf-8'))
        data = dashboard.read_bytes()
        _validate_dashboard(data, html)
        report['dashboard'] = {'path': DASHBOARD, **_fingerprint(data)}
        report['verification']['staged_dashboard_verified'] = True
        encoded = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
        summary.write_bytes(encoded)
        staged = summary.read_bytes()
        decoded = _strict_json(staged)
        _require(staged == encoded and staged.endswith(b'\n') and b'\r' not in staged and decoded == report
                 and _dashboard(decoded) == html, 'Staged monitoring JSON or dashboard reconciliation failed.')
        identities = {DASHBOARD: _fingerprint(data), REPORT: _fingerprint(staged)}
        _publish(root, stage, identities)
    return identities


def _repository():
    return Path(__file__).resolve().parents[1]


def _head(root):
    return subprocess.check_output(['git', '--no-replace-objects', 'rev-parse', '--verify', 'HEAD'],
                                   cwd=root, text=True, timeout=5).strip()


def run_monitoring(root=None, *, synthetic=False, fixture_identity=None):
    """Authenticate one aggregate input and publish its offline diagnostics."""
    started = datetime.now(timezone.utc).isoformat()
    repository = _repository()
    root = repository if root is None else Path(root).expanduser().resolve()
    _require((not root.is_relative_to(repository) and not repository.is_relative_to(root))
             if synthetic else root == repository, 'Synthetic monitoring requires a separate fixture root.')
    _require((fixture_identity is not None) == synthetic, 'Fixture fingerprint is required only in synthetic mode.')
    head = _head(root) if not synthetic else None
    _require(synthetic or head == CHECKPOINT, 'Monitoring checkout mismatch.')
    for relative in OUTPUTS:
        path = root / relative
        _require(path.parent.resolve() == path.parent, 'Monitoring output parent redirects.')
        if os.path.lexists(path):
            raise FileExistsError(f'Monitoring output already exists: {relative}.')
    path = root / CA01
    _require(path.resolve() == path, 'Comparison aggregate input redirects.')
    data = path.read_bytes()
    identity = _fingerprint(data)
    _require(identity == (fixture_identity if synthetic else CA01_ID), 'Comparison aggregate fingerprint mismatch.')
    try:
        source = _strict_json(data)
        predictive, fairness, groups = _aggregate(source, synthetic)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('Incomplete or invalid CA-01 aggregate schema.') from error
    indicators = _indicators(predictive, fairness, groups)
    report = {
        'metadata': {'schema_version': 1, 'task': 'MIN-TASK-010', 'stage': 'S10',
                     'phase': 'N01' if synthetic else 'N02',
                     'execution_mode': 'synthetic' if synthetic else 'production', 'execution_started_utc': started},
        'provenance': {'accepted_checkpoint': CHECKPOINT, 'source_checkout_head': head,
                       'head_verified': head == CHECKPOINT, 'upstream_checkpoint': UPSTREAM_CHECKPOINT,
                       'upstream_execution': source['metadata']},
        'input_fingerprint': {'path': CA01, **identity},
        'evaluation_scope': {'partition': 'validation', 'mode': 'offline_fixed_comparison',
                             'population': source['evaluation_contract']['population'], 'record_access_scope': []},
        'policy': {'absolute_tolerance': ATOL, 'relative_tolerance': 0, 'support_thresholds': SUPPORT,
                   'selection_ratio_screening_threshold': SCREENING_RATIO,
                   'ratio_screened_models': list(MODELS), 'remaining_distance_model': 'mitigated',
                   'predictive_lower_is_better': ['log_loss'],
                   'fairness_difference_ideal': 0, 'fairness_ratio_ideal': 1},
        'predictive_diagnostics': predictive, 'fairness_diagnostics': fairness, 'group_outcomes': groups,
        'absolute_indicators': indicators,
        'counts': {'comparative': {category: {status: sum(row['category'] == category and
                    row['classification'] == status for row in (*predictive, *fairness)) for status in STATUSES}
                    for category in ('predictive', 'directional', 'multigroup')},
                   'absolute_by_category': dict(sorted(Counter(row['category'] for row in indicators).items())),
                   'absolute_by_status': {'flagged': len(indicators)},
                   'group_records': len(groups)},
        'verification': {'input_authenticated_before_parse': True, 'comparison_arithmetic_reconciled': True,
                         'group_and_intersectional_totals_reconciled': True, 'scientific_inputs': [CA01],
                         'publication': 'exclusive with staged-to-published fingerprint verification'},
        'limitations': LIMITATIONS,
    }
    return {'report': report, 'published': _stage(root, report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    print(json.dumps(run_monitoring()['published'], sort_keys=True))


if __name__ == '__main__':
    main()
