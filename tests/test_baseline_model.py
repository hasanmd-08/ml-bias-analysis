"""Unit tests for fixed-threshold unweighted baseline operations."""
import warnings

import joblib
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LogisticRegression

from src import baseline_model as baseline


@pytest.fixture
def inputs():
    return csr_matrix([[0., 1.], [1., 0.], [3., 1.], [4., 0.]]), np.array([0, 0, 1, 1])


def test_exact_parameters_and_one_unweighted_fit(inputs, monkeypatch):
    fit = LogisticRegression.fit
    calls = []

    def observed(self, matrix, target, **kwargs):
        assert not kwargs
        calls.append(self)
        return fit(self, matrix, target)

    monkeypatch.setattr(LogisticRegression, 'fit', observed)
    fitted, evidence = baseline.fit_model(*inputs)
    assert calls == [fitted]
    assert {k: fitted.get_params()[k] for k in (
        'penalty', 'C', 'solver', 'max_iter', 'tol', 'fit_intercept', 'class_weight', 'random_state', 'warm_start',
    )} == dict(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4,
               fit_intercept=True, class_weight=None, random_state=42, warm_start=False)
    assert evidence['fit_count'] == 1 and evidence['fit_seconds'] >= 0
    assert evidence['iterations'] == fitted.n_iter_.tolist() and evidence['warnings'] == []


@pytest.mark.parametrize(('attribute', 'value'), [
    ('classes_', np.array([1, 0])), ('classes_', [0, 1]),
    ('coef_', np.array([[np.inf, 0.]])), ('coef_', np.array([[0.]])),
    ('intercept_', np.array([np.nan])), ('intercept_', np.array([0., 0.])), ('n_features_in_', 3),
    ('n_iter_', np.array([1001])), ('n_iter_', np.array([1.5])), ('C', 2.0),
])
def test_rejects_invalid_fitted_state(inputs, attribute, value):
    fitted, _ = baseline.fit_model(*inputs)
    setattr(fitted, attribute, value)
    with pytest.raises(ValueError):
        baseline.validate_model(fitted, 2)


def test_rejects_unfitted_and_wrong_estimator():
    with pytest.raises(NotFittedError):
        baseline.validate_model(baseline.build_model(), 2)
    with pytest.raises(ValueError, match='estimator type'):
        baseline.validate_model(object(), 2)


@pytest.mark.parametrize('case', ['dense', 'float32', 'empty', 'bad_index', 'bad_pointer', 'nonfinite'])
def test_invalid_matrix(inputs, case):
    matrix, labels = inputs
    if case == 'dense':
        matrix = matrix.toarray()
    elif case == 'float32':
        matrix = matrix.astype(np.float32)
    elif case == 'empty':
        matrix = matrix[:0]
    elif case == 'bad_index':
        matrix.indices[0] = 2
    elif case == 'bad_pointer':
        matrix.indptr[-1] += 1
    else:
        matrix.data[0] = np.inf
    with pytest.raises(ValueError):
        baseline.fit_model(matrix, labels)


@pytest.mark.parametrize('labels', [[0, 1], [[0], [0], [1], [1]], [0, 0, 1, 2],
                                    ['0', '0', '1', '1'], [0, 0, 0, 0], [False, False, True, True]])
def test_invalid_fit_labels(inputs, labels):
    with pytest.raises(ValueError):
        baseline.fit_model(inputs[0], labels)


@pytest.mark.parametrize('condition', ['warning', 'solver_error'])
def test_convergence_and_solver_failure_do_not_retry(inputs, monkeypatch, condition):
    fit = LogisticRegression.fit
    calls = []

    def failed(self, *args):
        calls.append(self)
        if condition == 'solver_error':
            raise RuntimeError('synthetic solver failure')
        warnings.warn('synthetic convergence warning', ConvergenceWarning)
        return fit(self, *args)

    monkeypatch.setattr(LogisticRegression, 'fit', failed)
    with pytest.raises(RuntimeError, match='convergence failure|solver failure'):
        baseline.fit_model(*inputs)
    assert len(calls) == 1


def test_probability_mapping_and_threshold_ties(inputs, monkeypatch):
    matrix, _ = inputs
    fitted, _ = baseline.fit_model(*inputs)
    positive = np.array([np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1), 0.2])
    monkeypatch.setattr(fitted, 'predict_proba', lambda _: np.column_stack((1 - positive, positive)))
    scores, labels = baseline.predict(fitted, matrix)
    np.testing.assert_array_equal(scores, positive)
    np.testing.assert_array_equal(labels, [0, 1, 1, 0])


@pytest.mark.parametrize('probabilities', [
    [[0.1, 0.9]], [[0.1, 0.9, 0.0]] * 4, [[0.3, 0.6]] * 4,
    [[np.nan, 0.5]] * 4, [[-0.1, 1.1]] * 4, [['0.1', '0.9']] * 4,
])
def test_invalid_probability_output(inputs, monkeypatch, probabilities):
    fitted, _ = baseline.fit_model(*inputs)
    monkeypatch.setattr(fitted, 'predict_proba', lambda _: probabilities)
    with pytest.raises(ValueError, match='probabilit'):
        baseline.predict(fitted, inputs[0])


def test_known_answer_metrics():
    score = np.array([0.1, 0.6, 0.4, 0.9, 0.8])
    result = baseline.evaluate([0, 0, 1, 1, 1], score, [0, 1, 0, 1, 1])
    assert result['confusion_matrix'] == [[1, 1], [1, 2]]
    assert result['actual_counts'] == result['predicted_counts'] == {'0': 2, '1': 3}
    expected = {'accuracy': 3 / 5, 'balanced_accuracy': (1 / 2 + 2 / 3) / 2, 'precision': 2 / 3,
                'recall': 2 / 3, 'specificity': 1 / 2, 'f1': 2 / 3, 'roc_auc': 5 / 6,
                'average_precision': (1 + 1 + 3 / 4) / 3, 'majority_class_accuracy': 3 / 5,
                'log_loss': -np.log([0.9, 0.4, 0.4, 0.9, 0.8]).mean()}
    for name, value in expected.items():
        assert result['metrics'][name] == {'value': pytest.approx(value), 'status': 'defined'}


def test_degenerate_metrics_and_invalid_evaluation():
    negative = baseline.evaluate([0, 0], [0.1, 0.2], [0, 0])['metrics']
    assert negative['precision'] == {'value': None, 'status': 'no_predicted_positives'}
    assert negative['recall'] == negative['average_precision'] == {'value': None, 'status': 'no_actual_positives'}
    assert negative['roc_auc'] == negative['balanced_accuracy'] == {'value': None, 'status': 'requires_both_classes'}
    assert negative['f1']['value'] is None and negative['log_loss']['value'] > 0
    positive = baseline.evaluate([1, 1], [0.1, 0.9], [0, 1])['metrics']
    assert positive['specificity'] == {'value': None, 'status': 'no_actual_negatives'}
    assert positive['average_precision']['value'] == 1
    assert baseline.evaluate([0, 1], [0.1, 0.2], [0, 0])['metrics']['f1']['value'] == 0
    with pytest.raises(ValueError, match='threshold'):
        baseline.evaluate([0, 1], [0.1, 0.2], [1, 0])
    with pytest.raises(ValueError, match='Predictions'):
        baseline.evaluate([0, 1], [0.1, 0.2], [0])


def test_trusted_persistence_rejects_corruption_and_wrong_contract(inputs, tmp_path):
    fitted, _ = baseline.fit_model(*inputs)
    path = tmp_path / 'model.joblib'
    baseline.save_model(fitted, path, 2)
    restored = baseline.load_trusted_model(path, 2)
    for actual, expected in zip(baseline.predict(restored, inputs[0]), baseline.predict(fitted, inputs[0])):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(FileExistsError):
        baseline.save_model(fitted, path, 2)
    with pytest.raises(ValueError, match='feature'):
        baseline.load_trusted_model(path, 3)
    path.write_bytes(b'')
    with pytest.raises(EOFError):
        baseline.load_trusted_model(path, 2)
    joblib.dump({'bad': 'model'}, path)
    with pytest.raises(ValueError, match='estimator type'):
        baseline.load_trusted_model(path, 2)
