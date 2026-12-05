import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src import baseline_model as model, mitigation


def population(counts):
    sex, target = [], []
    for group, row in zip(mitigation.GROUPS, counts):
        for label, count in enumerate(row):
            sex.extend([group] * count)
            target.extend([label] * count)
    return pd.DataFrame({'sex': sex, 'income': target})


@pytest.mark.parametrize('shuffled', [False, True])
def test_known_answer_reweighing(shuffled):
    data = population(((400, 100), (300, 200)))
    if shuffled:
        data = data.sample(frac=1, random_state=17)
    before = data.copy()
    weights, diagnostics = mitigation.reweigh(data.sex, data.income)
    expected = {(g, y): w for g, y, w in [('Female', 0, .875), ('Female', 1, 1.5),
                                         ('Male', 0, 7 / 6), ('Male', 1, .75)]}
    np.testing.assert_array_equal(weights, [expected[g, y] for g, y in zip(data.sex, data.income)])
    pd.testing.assert_frame_equal(data, before)
    assert diagnostics['original_positive_rates'] == {'Female': .2, 'Male': .4}
    assert diagnostics['weighted_positive_rates'] == {'Female': .3, 'Male': .3}
    assert diagnostics['weighted_joint_totals'] == {g: {'0': 350., '1': 150.} for g in mitigation.GROUPS}
    assert diagnostics['weighted_group_totals'] == {'Female': 500., 'Male': 500.}
    assert diagnostics['weighted_class_totals'] == {'0': 700., '1': 300.}
    summary = diagnostics['weight_summary']
    sum_squares = 400 * .875**2 + 100 * 1.5**2 + 300 * (7 / 6)**2 + 200 * .75**2
    assert summary['effective_sample_size'] == pytest.approx(1_000_000 / sum_squares)
    assert summary['population_std'] == pytest.approx(math.sqrt(sum_squares / 1000 - 1))
    assert (summary['length'], summary['dtype'], summary['sum'], summary['mean'],
            summary['minimum'], summary['maximum']) == (1000, 'float64', 1000., 1., .75, 1.5)
    mitigation.verify_weight_alignment(data.sex, data.income, weights, diagnostics)
    with pytest.raises(ValueError, match='alignment'):
        mitigation.verify_weight_alignment(data.sex, data.income, np.roll(weights, 1), diagnostics)


@pytest.mark.parametrize(('counts', 'unit'), [
    (((2, 4), (3, 6)), True), (((5, 2), (3, 1)), False), (((10_000, 1), (1, 500)), False),
])
def test_independent_unequal_and_imbalanced_populations(counts, unit):
    data = population(counts)
    weights, info = mitigation.reweigh(data.sex, data.income)
    assert (weights == 1).all() == unit
    assert weights.sum() == pytest.approx(len(data))
    for (group, label), rows in data.groupby(['sex', 'income']):
        expected = (data.sex == group).sum() * (data.income == label).sum() / len(data)
        assert weights[rows.index].sum() == pytest.approx(expected)
    assert info['weight_summary']['effective_sample_size'] == pytest.approx(weights.sum()**2 / np.dot(weights, weights))


@pytest.mark.parametrize(('sex', 'target', 'message'), [
    (pd.Series(['Female', 'Male']), pd.Series([0, 1]), 'joint counts'),
    (pd.Series(['Female', None]), pd.Series([0, 1]), 'only Female and Male'),
    (pd.Series(['Female', 'Other']), pd.Series([0, 1]), 'only Female and Male'),
    (pd.Series(['Female', 'Male']), pd.Series([0, 256]), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([0, -256]), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([0, 2**63], dtype='uint64'), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([0, pd.NA], dtype='Int64'), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([0., 1.]), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([False, True]), 'integer binary'),
    (pd.Series(['Female', 'Male']), pd.Series([1, 0], index=[1, 0]), 'aligned unique indices'),
    (pd.Series(['Female', 'Male'], index=[0, 0]), pd.Series([0, 1], index=[0, 0]), 'aligned unique indices'),
    (pd.Series(['Female', 'Male']), pd.DataFrame({'income': [0, 1]}), 'one-dimensional'),
    (pd.Series([], dtype=str), pd.Series([], dtype=int), 'nonempty'),
])
def test_invalid_reweighing_inputs(sex, target, message):
    with pytest.raises(ValueError, match=message):
        mitigation.reweigh(sex, target)


@pytest.fixture
def model_inputs():
    return csr_matrix([[0., 1.], [1., 0.], [2., 1.], [3., 0.]]), np.array([0, 1, 0, 1])


@pytest.mark.parametrize('weights', [
    [1., 1., 1., 1.], np.ones(4, dtype=np.float32), np.ones((4, 1)), np.ones(3),
    np.array([1., 1., 1., np.inf]), np.array([1., 1., 1., np.nan]),
    np.array([1., 1., 1., 0.]), np.array([1., 1., 1., -1.]),
])
def test_invalid_weights_fail_before_estimator_fit(model_inputs, weights, monkeypatch):
    monkeypatch.setattr(LogisticRegression, 'fit', lambda *a, **k: pytest.fail('unexpected fit'))
    with pytest.raises(ValueError, match='sample weights'):
        mitigation.fit_weighted(*model_inputs, weights)


def test_weighted_fit_and_exact_round_trip(model_inputs, monkeypatch, tmp_path):
    matrix, labels = model_inputs
    weights = np.array([.75, 1.5, .875, 7 / 6])
    original = LogisticRegression.fit
    calls = []

    def fit(self, x, y, *, sample_weight):
        assert x is matrix
        np.testing.assert_array_equal(y, labels)
        np.testing.assert_array_equal(sample_weight, weights)
        assert self.get_params() == model.build_model().get_params()
        calls.append(self)
        return original(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(LogisticRegression, 'fit', fit)
    classifier, info = mitigation.fit_weighted(matrix, labels, weights)
    assert calls == [classifier] and info['fit_count'] == 1
    assert info['fit_seconds'] >= 0 and info['iterations'] == classifier.n_iter_.tolist()
    path = tmp_path / 'model.joblib'
    model.save_model(classifier, path, 2)
    restored = model.load_trusted_model(path, 2)
    assert restored.get_params() == model.build_model().get_params()
    for field in ('classes_', 'coef_', 'intercept_', 'n_iter_'):
        np.testing.assert_array_equal(getattr(restored, field), getattr(classifier, field))
    probabilities, predictions = model.predict(restored, matrix)
    np.testing.assert_array_equal(predictions, probabilities >= .5)
    for actual, expected in zip((probabilities, predictions), model.predict(classifier, matrix)):
        np.testing.assert_array_equal(actual, expected)
    assert calls == [classifier]


def test_convergence_warning_rejected(model_inputs, monkeypatch):
    def fail(*args, **kwargs):
        warnings.warn('synthetic solver warning', ConvergenceWarning)

    monkeypatch.setattr(LogisticRegression, 'fit', fail)
    with pytest.raises(RuntimeError, match='synthetic solver warning'):
        mitigation.fit_weighted(*model_inputs, np.ones(4))
