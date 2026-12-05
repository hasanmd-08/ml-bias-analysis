"""Training-only Kamiran–Calders weights and weighted logistic regression."""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from . import baseline_model as model

GROUPS = ('Female', 'Male')
CLASSES = ('0', '1')
COUNT_ATOL = 1e-9
RATE_ATOL = 1e-12


def validate_weights(weights: np.ndarray, rows: int) -> None:
    """Reject malformed, nonpositive or nonfinite weights before fitting."""
    if (not isinstance(weights, np.ndarray) or weights.dtype != np.float64
            or not rows or weights.shape != (rows,)
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError('Expected aligned, finite, strictly positive float64 sample weights.')


def _close(actual, expected, tolerance, description):
    if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f'Reweighing {description} mismatch: {actual!r} != {expected!r}.')


def _marginals(joint):
    groups = {g: math.fsum(joint[g].values()) for g in GROUPS}
    classes = {y: math.fsum(joint[g][y] for g in GROUPS) for y in CLASSES}
    return groups, classes


def _expected(joint):
    if (set(joint) != set(GROUPS) or any(set(joint[g]) != set(CLASSES) for g in GROUPS)
            or any(type(n) is not int or n <= 0 for row in joint.values() for n in row.values())):
        raise ValueError('All four required sex/class joint counts must be positive integers.')
    groups = {g: sum(joint[g].values()) for g in GROUPS}
    classes = {y: sum(joint[g][y] for g in GROUPS) for y in CLASSES}
    total = sum(groups.values())
    expected = {g: {y: groups[g] * classes[y] / total for y in CLASSES} for g in GROUPS}
    weights = {g: {y: expected[g][y] / joint[g][y] for y in CLASSES} for g in GROUPS}
    return total, groups, classes, expected, weights


def _weight_summary(total, low, high, weight_sum, squared_sum, variance):
    ess = weight_sum ** 2 / squared_sum
    # Cauchy–Schwarz bounds ESS by N. Allow rounding of the float64 sums and quotient.
    ess_atol = 8 * math.ulp(float(total))
    if not math.isfinite(ess) or not 0 < ess <= total + ess_atol:
        raise ValueError('Invalid reweighing effective sample size.')
    return {'length': total, 'dtype': 'float64', 'minimum': low, 'maximum': high,
            'mean': weight_sum / total, 'population_std': math.sqrt(variance),
            'sum': weight_sum, 'effective_sample_size': ess, 'ess_upper_atol': ess_atol}


def validate_diagnostics(diagnostics: dict) -> None:
    """Reconcile published aggregates using only the four original joint counts."""
    joint = diagnostics['joint_counts']
    total, groups, classes, expected, weights = _expected(joint)
    if (diagnostics['observations'] != total or diagnostics['group_counts'] != groups
            or diagnostics['class_counts'] != classes or diagnostics['expected_joint_counts'] != expected
            or diagnostics['cell_weights'] != weights):
        raise ValueError('Invalid reweighing count or formula diagnostics.')
    weighted = diagnostics['weighted_joint_totals']
    weighted_groups, weighted_classes = _marginals(weighted)
    rate = classes['1'] / total
    _close(diagnostics['overall_positive_rate'], rate, RATE_ATOL, 'overall positive rate')
    for group in GROUPS:
        for label in CLASSES:
            _close(weighted[group][label], expected[group][label], COUNT_ATOL, 'weighted joint total')
        _close(weighted_groups[group], groups[group], COUNT_ATOL, 'weighted group total')
        _close(diagnostics['weighted_group_totals'][group], weighted_groups[group], COUNT_ATOL, 'reported group total')
        _close(diagnostics['original_positive_rates'][group], joint[group]['1'] / groups[group],
               RATE_ATOL, 'original positive rate')
        weighted_rate = weighted[group]['1'] / weighted_groups[group]
        _close(weighted_rate, rate, RATE_ATOL, 'weighted positive rate')
        _close(diagnostics['weighted_positive_rates'][group], weighted_rate, RATE_ATOL, 'reported weighted rate')
    for label in CLASSES:
        _close(weighted_classes[label], classes[label], COUNT_ATOL, 'weighted class total')
        _close(diagnostics['weighted_class_totals'][label], weighted_classes[label], COUNT_ATOL, 'reported class total')
    cells = [(joint[g][y], weights[g][y]) for g in GROUPS for y in CLASSES]
    weight_sum = math.fsum(n * w for n, w in cells)
    summary = _weight_summary(total, min(w for _, w in cells), max(w for _, w in cells),
                              weight_sum, math.fsum(n * (w * w) for n, w in cells),
                              math.fsum(n * (w - weight_sum / total) ** 2 for n, w in cells) / total)
    actual = diagnostics['weight_summary']
    if actual.keys() != summary.keys() or actual['length'] != total or actual['dtype'] != 'float64':
        raise ValueError('Invalid reweighing weight vector metadata.')
    _close(actual['sum'], total, COUNT_ATOL, 'actual vector total')
    _close(actual['mean'], 1, RATE_ATOL, 'actual vector mean')
    _close(actual['sum'], math.fsum(weighted_groups.values()), COUNT_ATOL, 'vector-to-cell total')
    for key in ('minimum', 'maximum', 'mean', 'population_std', 'sum', 'effective_sample_size', 'ess_upper_atol'):
        tolerance = (COUNT_ATOL if key == 'sum' else summary['ess_upper_atol'] if key == 'effective_sample_size'
                     else 0 if key == 'ess_upper_atol' else RATE_ATOL)
        _close(actual[key], summary[key], tolerance, key)
    if not 0 < actual['effective_sample_size'] <= total + summary['ess_upper_atol']:
        raise ValueError('Invalid reported reweighing effective sample size.')


def _labels_and_groups(sex, target):
    if (not isinstance(sex, pd.Series) or not isinstance(target, pd.Series)
            or not len(sex) or not sex.index.is_unique or not sex.index.equals(target.index)):
        raise ValueError('Expected nonempty one-dimensional sex and target Series with aligned unique indices.')
    if sex.isna().any() or not sex.isin(GROUPS).all():
        raise ValueError('Training sex must contain only Female and Male, with no missing values.')
    if target.isna().any() or not pd.api.types.is_integer_dtype(target.dtype):
        raise ValueError('Training target must contain integer binary labels with no missing values.')
    # Test membership before conversion, including for wide and nullable integer types.
    if not target.isin([0, 1]).all():
        raise ValueError('Training target must contain integer binary labels.')
    return sex.to_numpy(), target.to_numpy(dtype=np.int64)


def verify_weight_alignment(sex, target, weights, diagnostics):
    """Verify that each actual vector entry follows its row's sex and income."""
    groups, labels = _labels_and_groups(sex, target)
    validate_weights(weights, len(labels))
    lookup = diagnostics['cell_weights']
    expected = np.fromiter((lookup[g][str(y)] for g, y in zip(groups, labels)), dtype=np.float64, count=len(labels))
    if not np.array_equal(weights, expected):
        raise ValueError('Training sample-weight row alignment mismatch.')


def reweigh(sex: pd.Series, target: pd.Series) -> tuple[np.ndarray, dict]:
    """Return row-ordered weights and aggregate diagnostics from training labels."""
    group_values, labels = _labels_and_groups(sex, target)
    masks = {g: {y: (group_values == g) & (labels == int(y)) for y in CLASSES} for g in GROUPS}
    joint = {g: {y: int(np.count_nonzero(masks[g][y])) for y in CLASSES} for g in GROUPS}
    total, groups, classes, expected, lookup = _expected(joint)
    weights = np.zeros(total, dtype=np.float64)
    for group in GROUPS:
        for label in CLASSES:
            weights[masks[group][label]] = lookup[group][label]
    validate_weights(weights, total)
    weighted = {g: {y: math.fsum(weights[masks[g][y]]) for y in CLASSES} for g in GROUPS}
    weighted_groups, weighted_classes = _marginals(weighted)
    weight_sum = math.fsum(weights)
    mean = weight_sum / total
    diagnostics = {
        'observations': total, 'group_counts': groups, 'class_counts': classes, 'joint_counts': joint,
        'expected_joint_counts': expected, 'cell_weights': lookup, 'weighted_joint_totals': weighted,
        'weighted_group_totals': weighted_groups, 'weighted_class_totals': weighted_classes,
        'overall_positive_rate': classes['1'] / total,
        'original_positive_rates': {g: joint[g]['1'] / groups[g] for g in GROUPS},
        'weighted_positive_rates': {g: weighted[g]['1'] / weighted_groups[g] for g in GROUPS},
        'weight_summary': _weight_summary(total, float(weights.min()), float(weights.max()), weight_sum,
                                          math.fsum(weights * weights), math.fsum((weights - mean) ** 2) / total),
    }
    validate_diagnostics(diagnostics)
    return weights, diagnostics


def fit_weighted(matrix, target, weights: np.ndarray):
    """Fit exactly once using the frozen baseline estimator settings."""
    model.validate_matrix(matrix)
    labels = model._labels(target, matrix.shape[0], 'Training target')
    validate_weights(weights, matrix.shape[0])
    if np.unique(labels).size != 2:
        raise ValueError('Both classes must be present during weighted fitting.')
    fitted = model.build_model()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        start = time.perf_counter()
        fitted.fit(matrix, labels, sample_weight=weights)
        elapsed = time.perf_counter() - start
    convergence = [str(w.message) for w in captured if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise RuntimeError(f'Mitigation convergence failure: {"; ".join(convergence)}')
    model.validate_model(fitted, matrix.shape[1])
    return fitted, {'fit_count': 1, 'fit_seconds': elapsed, 'iterations': fitted.n_iter_.tolist(),
                    'convergence': 'no_convergence_warning',
                    'warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured]}
