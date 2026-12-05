"""Unweighted Logistic Regression and aggregate binary evaluation."""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import isspmatrix_csr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.utils.validation import check_is_fitted


THRESHOLD = 0.5
PROBABILITY_SUM_ATOL = 1e-12


def build_model() -> LogisticRegression:
    """Return an unfitted estimator using the approved configuration."""
    return LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4,
                              fit_intercept=True, class_weight=None, random_state=42, warm_start=False)


def validate_matrix(matrix, feature_count: int | None = None) -> None:
    """Require a nonempty, finite and structurally valid float64 CSR matrix."""
    if not isspmatrix_csr(matrix) or matrix.dtype != np.float64:
        raise ValueError('Expected a float64 CSR matrix.')
    rows, columns = matrix.shape
    if not rows or not columns or (feature_count is not None and columns != feature_count):
        raise ValueError('Unexpected baseline matrix dimensions.')
    pointers = matrix.indptr
    if (pointers.dtype.kind != 'i' or matrix.indices.dtype.kind != 'i'
            or pointers.shape != (rows + 1,) or matrix.indices.ndim != 1 or matrix.data.ndim != 1
            or len(matrix.indices) != len(matrix.data) or pointers[0] != 0
            or pointers[-1] != len(matrix.data) or np.any(pointers[1:] < pointers[:-1])
            or np.any(matrix.indices < 0) or np.any(matrix.indices >= columns)):
        raise ValueError('Malformed CSR matrix.')
    if not np.isfinite(matrix.data).all():
        raise ValueError('Nonfinite baseline matrix values.')


def _labels(values, rows: int, name: str) -> np.ndarray:
    labels = np.asarray(values)
    if (labels.shape != (rows,) or labels.dtype.kind not in 'iu'
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError(f'{name} must contain aligned one-dimensional integer binary labels.')
    return labels


def validate_model(model, feature_count: int) -> None:
    """Validate the fitted classifier contract without fitting."""
    if type(model) is not LogisticRegression or model.get_params() != build_model().get_params():
        raise ValueError('Incorrect baseline estimator type or parameters.')
    check_is_fitted(model, ['classes_', 'n_features_in_', 'coef_', 'intercept_', 'n_iter_'])
    if (not isinstance(model.classes_, np.ndarray) or model.classes_.dtype.kind not in 'iu'
            or not np.array_equal(model.classes_, [0, 1])
            or not isinstance(model.n_features_in_, (int, np.integer)) or model.n_features_in_ != feature_count
            or not isinstance(model.coef_, np.ndarray) or model.coef_.dtype != np.float64
            or not isinstance(model.intercept_, np.ndarray) or model.intercept_.dtype != np.float64
            or model.coef_.shape != (1, feature_count) or model.intercept_.shape != (1,)
            or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
        raise ValueError('Invalid learned baseline class, feature or coefficient state.')
    iterations = np.asarray(model.n_iter_)
    if (iterations.shape != (1,) or iterations.dtype.kind not in 'iu'
            or not 0 <= iterations[0] <= model.max_iter):
        raise ValueError('Invalid learned iteration count.')


def fit_model(matrix, target) -> tuple[LogisticRegression, dict]:
    """Fit exactly once without weights. Fail if the solver warns about convergence."""
    validate_matrix(matrix)
    labels = _labels(target, matrix.shape[0], 'Training target')
    if np.unique(labels).size != 2:
        raise ValueError('Both classes must be present during fitting.')
    model = build_model()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        start = time.perf_counter()
        model.fit(matrix, labels)
        elapsed = time.perf_counter() - start
    if any(issubclass(item.category, ConvergenceWarning) for item in captured):
        messages = '; '.join(str(item.message) for item in captured if issubclass(item.category, ConvergenceWarning))
        raise RuntimeError(f'Baseline convergence failure: {messages}')
    validate_model(model, matrix.shape[1])
    return model, {'fit_count': 1, 'fit_seconds': elapsed, 'iterations': model.n_iter_.tolist(),
                   'convergence': 'no_convergence_warning',
                   'warnings': [{'category': item.category.__name__, 'message': str(item.message)}
                                for item in captured]}


def _probabilities(values, shape: tuple) -> np.ndarray:
    scores = np.asarray(values)
    if (scores.shape != shape or scores.dtype.kind not in 'fiu'
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError('Invalid baseline probabilities.')
    return scores


def predict(model, matrix) -> tuple[np.ndarray, np.ndarray]:
    """Return positive probabilities and labels, using an absolute row-sum tolerance of 1e-12."""
    validate_matrix(matrix)
    validate_model(model, matrix.shape[1])
    probabilities = _probabilities(model.predict_proba(matrix), (matrix.shape[0], 2))
    if not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=PROBABILITY_SUM_ATOL):
        raise ValueError('Baseline probability rows must sum to one.')
    positive = probabilities[:, np.flatnonzero(model.classes_ == 1).item()]
    return positive, (positive >= THRESHOLD).astype(np.int8)


def _metric(value, undefined: str = 'defined') -> dict:
    return {'value': None if value is None else float(value), 'status': undefined if value is None else 'defined'}


def _ratio(numerator: int, denominator: int, reason: str) -> dict:
    return _metric(numerator / denominator if denominator else None, reason)


def evaluate(target, positive_probabilities, predictions) -> dict:
    """Evaluate fixed-threshold outputs with explicit undefined reasons.

    ROC-AUC and balanced accuracy require both classes. AP requires a positive
    observation and is defined for all-positive targets. Log loss uses both
    explicit class labels even for one-class evaluation. F1 requires a nonzero
    sum of actual and predicted positive counts.
    """
    actual = np.asarray(target)
    if actual.ndim != 1 or not actual.size:
        raise ValueError('Evaluation requires a nonempty one-dimensional target.')
    rows = actual.size
    actual = _labels(actual, rows, 'Evaluation target')
    predicted = _labels(predictions, rows, 'Predictions')
    scores = _probabilities(positive_probabilities, (rows,))
    if not np.array_equal(predicted, scores >= THRESHOLD):
        raise ValueError('Predictions disagree with the fixed probability threshold.')
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    negative, positive = tn + fp, fn + tp
    predicted_negative, predicted_positive = tn + fn, fp + tp
    if (negative + positive != rows or negative != np.count_nonzero(actual == 0)
            or positive != np.count_nonzero(actual == 1)
            or predicted_negative != np.count_nonzero(predicted == 0)
            or predicted_positive != np.count_nonzero(predicted == 1)):
        raise ValueError('Confusion matrix marginals do not reconcile.')
    both = negative > 0 and positive > 0
    metrics = {
        'accuracy': _metric((tn + tp) / rows),
        'balanced_accuracy': _metric((tp / positive + tn / negative) / 2 if both else None, 'requires_both_classes'),
        'precision': _ratio(tp, predicted_positive, 'no_predicted_positives'),
        'recall': _ratio(tp, positive, 'no_actual_positives'),
        'specificity': _ratio(tn, negative, 'no_actual_negatives'),
        'f1': _ratio(2 * tp, 2 * tp + fp + fn, 'no_actual_or_predicted_positives'),
        'roc_auc': _metric(roc_auc_score(actual, scores) if both else None, 'requires_both_classes'),
        'average_precision': _metric(average_precision_score(actual, scores) if positive else None,
                                     'no_actual_positives'),
        'log_loss': _metric(log_loss(actual, np.column_stack((1 - scores, scores)), labels=[0, 1])),
        'majority_class_accuracy': _metric(max(negative, positive) / rows),
    }
    for name, metric in metrics.items():
        value = metric['value']
        if value is not None and (not np.isfinite(value) or value < 0 or (name != 'log_loss' and value > 1)):
            raise ValueError(f'Invalid metric value: {name}.')
    return {'observations': int(rows), 'metrics': metrics, 'label_order': [0, 1],
            'confusion_matrix': [[tn, fp], [fn, tp]], 'actual_counts': {'0': negative, '1': positive},
            'predicted_counts': {'0': predicted_negative, '1': predicted_positive}}


def save_model(model, path: str | Path, feature_count: int) -> None:
    """Save a validated classifier to a new local file and remove partial writes."""
    validate_model(model, feature_count)
    path = Path(path)
    stream = path.open('xb')
    try:
        with stream:
            joblib.dump(model, stream)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_trusted_model(path: str | Path, feature_count: int) -> LogisticRegression:
    """Load a caller-trusted local Joblib file and validate the fitted contract."""
    with Path(path).open('rb') as stream:
        model = joblib.load(stream)
    validate_model(model, feature_count)
    return model
