"""Unweighted binary group metrics and independent Fairlearn verification."""
from __future__ import annotations

import math
from functools import partial

import numpy as np
import pandas as pd
from fairlearn import metrics as fl
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ATOL = 1e-12
SUPPORT = {'total': 30, 'actual_positive': 10, 'actual_negative': 10}
DOMAINS = {
    'sex': ('Female', 'Male'),
    'race': ('Amer-Indian-Eskimo', 'Asian-Pac-Islander', 'Black', 'Other', 'White'),
}
SCHEMES = {'sex': ('sex',), 'race': ('race',), 'intersection': ('sex', 'race')}


def metric(value=None, status='defined', **details):
    return {'value': None if value is None else float(value), 'status': status, **details}


def _ratio(num, den, reason):
    return metric(num / den) if den else metric(status=reason)


def _group(key, confusion, total):
    tn, fp, fn, tp = confusion
    n = tn + fp + fn + tp
    positive, negative = tp + fn, tn + fp
    counts = {'total': n, 'actual_positive': positive, 'actual_negative': negative,
              'predicted_positive': tp + fp, 'predicted_negative': tn + fn}
    conditions = {name: counts[name] >= threshold for name, threshold in SUPPORT.items()}
    rates = {
        'population_share': _ratio(n, total, 'no_observations'),
        'actual_positive_rate': _ratio(positive, n, 'no_observations'),
        'selection_rate': _ratio(tp + fp, n, 'no_observations'),
        'accuracy': _ratio(tp + tn, n, 'no_observations'),
        'balanced_accuracy': metric((tp / positive + tn / negative) / 2) if positive and negative
        else metric(status='requires_both_classes'),
        'precision': _ratio(tp, tp + fp, 'no_predicted_positives'),
        'tpr': _ratio(tp, positive, 'no_actual_positives'),
        'tnr': _ratio(tn, negative, 'no_actual_negatives'),
        'fpr': _ratio(fp, negative, 'no_actual_negatives'),
        'fnr': _ratio(fn, positive, 'no_actual_positives'),
        'f1': _ratio(2 * tp, 2 * tp + fp + fn, 'no_actual_or_predicted_positives'),
    }
    rates['recall'], rates['specificity'] = rates['tpr'].copy(), rates['tnr'].copy()
    return {'group': key, 'counts': counts, 'confusion_matrix': [[tn, fp], [fn, tp]], 'label_order': [0, 1],
            'rates': rates, 'support': {'conditions': conditions, 'low_support': not all(conditions.values()),
                                       'warnings': [f'below_minimum_{name}' for name in conditions if not conditions[name]]}}


def _aligned(actual, predicted, sensitive):
    indexed = [obj.index for obj in (actual, predicted, sensitive) if isinstance(obj, (pd.Series, pd.DataFrame))]
    if indexed and any(not idx.equals(indexed[0]) for idx in indexed[1:]):
        raise ValueError('Misaligned indexed fairness inputs.')
    y, pred = np.asarray(actual), np.asarray(predicted)
    if (y.ndim != 1 or not y.size or pred.shape != y.shape or any(
            values.dtype.kind not in 'iu' or not np.isin(values, [0, 1]).all() for values in (y, pred))):
        raise ValueError('Fairness labels must be aligned one-dimensional nonempty binary integer arrays.')
    return y, pred


def _confusion(y, pred):
    return np.bincount(2 * y.astype(int) + pred.astype(int), minlength=4).tolist()


def group_metrics(actual, predicted, sensitive: pd.DataFrame):
    """Return aggregate metrics for sex, race and structured observed intersections."""
    y, pred = _aligned(actual, predicted, sensitive)
    if (not isinstance(sensitive, pd.DataFrame) or not sensitive.columns.is_unique
            or len(sensitive) != len(y) or any(k not in sensitive or not sensitive[k].isin(domain).all()
                                               for k, domain in DOMAINS.items())):
        raise ValueError('Invalid or missing sensitive values or dimensions.')
    overall = _group({}, _confusion(y, pred), len(y))
    schemes = {}
    for scheme, columns in SCHEMES.items():
        values = sensitive.loc[:, list(columns)].reset_index(drop=True)
        groups = []
        for key, rows in values.groupby(list(columns), sort=True, observed=True).indices.items():
            parts = key if isinstance(key, tuple) else (key,)
            groups.append(_group(dict(zip(columns, parts)), _confusion(y[rows], pred[rows]), len(y)))
        schemes[scheme] = {'groups': groups, 'reconciliation': reconcile(groups, overall)}
    return overall, schemes


def reconcile(groups, overall):
    checks = {
        'counts': all(sum(g['counts'][k] for g in groups) == n for k, n in overall['counts'].items()),
        'confusion': all(sum(g['confusion_matrix'][i][j] for g in groups) == overall['confusion_matrix'][i][j]
                         for i in range(2) for j in range(2)),
        'population_share': math.isclose(sum(g['rates']['population_share']['value'] for g in groups), 1,
                                         rel_tol=0, abs_tol=ATOL),
    }
    if not all(checks.values()):
        raise ValueError('Fairness group reconciliation failed.')
    return checks


def _low(groups):
    return [g['group'] for g in groups if g['support']['low_support']]


def directional(groups, column, reference, comparison):
    """Compute signed comparison-minus-reference metrics and the directional ratio."""
    by_value = {g['group'][column]: g for g in groups}
    ref, comp = by_value.get(reference), by_value.get(comparison)
    missing = 'missing_reference_group' if ref is None else 'missing_comparison_group' if comp is None else None
    if missing:
        metrics = {name: metric(status=missing) for name in ('spd', 'dir', 'eoppd', 'fpr_difference', 'eoddsd')}
    else:
        sr, sc = (g['rates']['selection_rate']['value'] for g in (ref, comp))
        metrics = {'spd': metric(sc - sr), 'dir': _ratio(sc, sr, 'zero_reference_selection_rate')}
        for name, rate in (('eoppd', 'tpr'), ('fpr_difference', 'fpr')):
            r, c = (g['rates'][rate]['value'] for g in (ref, comp))
            affected = [{'group': g['group'], 'reason': g['rates'][rate]['status']}
                        for g in (ref, comp) if g['rates'][rate]['value'] is None]
            metrics[name] = (metric(c - r) if not affected else
                             metric(status=f'undefined_{rate}', affected_groups=affected))
        components = {k: metrics[k] for k in ('eoppd', 'fpr_difference')}
        values = [result['value'] for result in components.values()]
        metrics['eoddsd'] = (metric(max(map(abs, values))) if None not in values else
                            metric(status='undefined_odds_components', components=components))
    return {'reference': reference, 'comparison': comparison, 'metrics': metrics,
            'low_support_groups': _low([g for g in (ref, comp) if g is not None])}


def multigroup(groups):
    """Calculate full-scope between-groups worst-case disparities."""
    def component(rate, ratio=False):
        if len(groups) < 2:
            return metric(status='insufficient_observed_groups')
        missing = [{'group': g['group'], 'reason': g['rates'][rate]['status']}
                   for g in groups if g['rates'][rate]['value'] is None]
        if missing:
            return metric(status='undefined_group_rate', affected_groups=missing)
        values = [g['rates'][rate]['value'] for g in groups]
        return (_ratio(min(values), max(values), 'zero_maximum_rate') if ratio
                else metric(max(values) - min(values)))

    def odds(parts, combine):
        if len(groups) < 2:
            return metric(status='insufficient_observed_groups')
        values = [item['value'] for item in parts.values()]
        return (metric(combine(values)) if None not in values else
                metric(status='undefined_odds_components', components=parts))

    tpr, fpr = component('tpr'), component('fpr')
    return {'metrics': {'demographic_parity_difference': component('selection_rate'),
                        'demographic_parity_ratio': component('selection_rate', True),
                        'tpr_difference': tpr, 'fpr_difference': fpr,
                        'equalized_odds_difference': odds({'tpr': tpr, 'fpr': fpr}, max),
                        'equalized_odds_ratio': odds({'tpr': component('tpr', True),
                                                     'fpr': component('fpr', True)}, min)},
            'low_support_groups': _low(groups)}


def compare(manual, library):
    value = manual['value']
    if value is None:
        return {'manual': manual, 'fairlearn': None, 'status': 'not_applicable',
                'absolute_discrepancy': None, 'reason': manual['status']}
    observed = float(library)
    if not math.isclose(value, observed, abs_tol=ATOL, rel_tol=0):
        raise ValueError(f'Fairlearn defined-metric mismatch: manual={value}, library={observed}.')
    return {'manual': manual, 'fairlearn': observed, 'status': 'matched',
            'absolute_discrepancy': abs(value - observed)}


def verify_fairlearn(y, pred, sensitive, groups, aggregate):
    """Compare only mathematically defined equivalents with Fairlearn 0.12."""
    def rate_if_supported(function, label):
        return lambda a, b: function(a, b, pos_label=1) if label in a else np.nan

    functions = {
        'support': lambda a, b: len(a),
        'selection_rate': fl.selection_rate,
        'tpr': rate_if_supported(fl.true_positive_rate, 1),
        'fpr': rate_if_supported(fl.false_positive_rate, 0),
        'accuracy': accuracy_score,
        'precision': partial(precision_score, zero_division=0),
        'f1': partial(f1_score, zero_division=0),
        'tnr': partial(recall_score, pos_label=0, zero_division=0),
        'balanced_accuracy': partial(recall_score, labels=[0, 1], average='macro', zero_division=0),
    }
    frame = fl.MetricFrame(metrics=functions, y_true=y, y_pred=pred, sensitive_features=sensitive)
    evidence = []
    for group in groups:
        key = tuple(group['group'][name] for name in sensitive)
        values = frame.by_group.loc[key if len(key) > 1 else key[0]]
        manual = group['rates'] | {'support': metric(group['counts']['total'])}
        evidence.append({'group': group['group'], 'metrics': {k: compare(manual[k], values[k]) for k in functions}})
    between = {
        'demographic_parity_difference': fl.demographic_parity_difference,
        'demographic_parity_ratio': fl.demographic_parity_ratio,
        'equalized_odds_difference': partial(fl.equalized_odds_difference, agg='worst_case'),
        'equalized_odds_ratio': partial(fl.equalized_odds_ratio, agg='worst_case'),
        'tpr_difference': lambda *a, **kw: frame.difference(method='between_groups')['tpr'],
        'fpr_difference': lambda *a, **kw: frame.difference(method='between_groups')['fpr'],
    }
    return {'groups': evidence, 'between_groups': {
        k: compare(result, between[k](y, pred, sensitive_features=sensitive, method='between_groups')
                   if result['value'] is not None else None)
        for k, result in aggregate['metrics'].items()
    }, 'absolute_tolerance': ATOL, 'status': 'all_defined_comparisons_matched'}


def pairwise_metrics(schemes):
    sex, race = (schemes[name]['groups'] for name in ('sex', 'race'))
    racial = {'Black'} | {g['group']['race'] for g in race if g['group']['race'] != 'White'}
    return {'sex': [directional(sex, 'sex', 'Male', 'Female')], 'race': [
        directional(race, 'race', 'White', group) | {'primary': group == 'Black'} for group in sorted(racial)
    ]}


def assess(actual, predicted, sensitive: pd.DataFrame):
    """Calculate, reconcile and cross-verify the full aggregate assessment."""
    overall, schemes = group_metrics(actual, predicted, sensitive)
    y, pred = np.asarray(actual), np.asarray(predicted)
    aggregates = {name: multigroup(section['groups']) for name, section in schemes.items()}
    cross = {name: verify_fairlearn(y, pred, sensitive.loc[:, list(columns)].reset_index(drop=True),
                                    schemes[name]['groups'], aggregates[name]) for name, columns in SCHEMES.items()}
    return {'overall': overall, 'group_metrics': schemes, 'pairwise_fairness': pairwise_metrics(schemes),
            'multigroup_fairness': aggregates, 'cross_verification': cross}
