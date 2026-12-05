"""Synthetic known answers and edge cases for fairness metrics."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import fairness as f


def population(specifications):
    rows = []
    for sex, race, counts in specifications:
        for (a, p), n in zip(itertools.product([0, 1], repeat=2), counts):
            rows.extend([(a, p, sex, race)] * n)
    frame = pd.DataFrame(rows, columns=['actual', 'predicted', 'sex', 'race'])
    return frame['actual'], frame['predicted'], frame[['sex', 'race']]


def values(metrics):
    return {k: v['value'] for k, v in metrics.items()}


def test_known_answer_directional_and_multigroup():
    actual, predicted, attributes = population([
        ('Male', 'White', [32, 8, 20, 40]), ('Female', 'Black', [54, 6, 20, 20]),
    ])
    result = f.assess(actual, predicted, attributes)
    female, male = result['group_metrics']['sex']['groups']
    assert female['confusion_matrix'] == [[54, 6], [20, 20]]
    assert male['confusion_matrix'] == [[32, 8], [20, 40]]
    for group, expected in [(male, [.60, .48, 40 / 60, .20]), (female, [.40, .26, .50, .10])]:
        assert [group['rates'][k]['value'] for k in ('actual_positive_rate', 'selection_rate', 'tpr', 'fpr')] == pytest.approx(expected)
        assert not group['support']['low_support']
    direct = result['pairwise_fairness']['sex'][0]
    assert values(direct['metrics']) == pytest.approx(dict(spd=-.22, dir=.26/.48, eoppd=.5-40/60,
                                                          fpr_difference=-.1, eoddsd=1/6))
    for scheme in f.SCHEMES:
        aggregate = result['multigroup_fairness'][scheme]
        assert values(aggregate['metrics']) == pytest.approx({
            'demographic_parity_difference': .22, 'demographic_parity_ratio': .26/.48,
            'tpr_difference': 1/6, 'fpr_difference': .1, 'equalized_odds_difference': 1/6,
            'equalized_odds_ratio': .5,
        })
        assert all(item['status'] == 'matched' for item in result['cross_verification'][scheme]['between_groups'].values())
    reverse = f.directional([male, female], 'sex', 'Female', 'Male')['metrics']
    assert reverse['spd']['value'] == pytest.approx(.22) and reverse['dir']['value'] == pytest.approx(.48/.26)


def test_defined_perfect_parity_and_unequal_sizes():
    result = f.assess(*population([
        ('Male', 'White', [4, 1, 1, 4]), ('Female', 'Black', [12, 3, 3, 12]),
    ]))
    groups = result['group_metrics']['sex']['groups']
    assert [g['rates']['population_share']['value'] for g in groups] == [.75, .25]
    between = result['multigroup_fairness']['sex']
    assert values(between['metrics']) == dict(demographic_parity_difference=0, demographic_parity_ratio=1,
                                             tpr_difference=0, fpr_difference=0,
                                             equalized_odds_difference=0, equalized_odds_ratio=1)
    assert between['low_support_groups'] == [{'sex': 'Male'}]


@pytest.mark.parametrize(('female_pred', 'male_pred'), [(0, 0), (1, 1), (1, 0)])
def test_complete_predictions(female_pred, male_pred):
    counts = lambda selected: [0, 5, 0, 5] if selected else [5, 0, 5, 0]
    result = f.assess(*population([
        ('Female', 'Other', counts(female_pred)), ('Male', 'White', counts(male_pred)),
    ]))
    direct = result['pairwise_fairness']['sex'][0]['metrics']
    assert direct['spd']['value'] == female_pred - male_pred
    assert direct['dir']['status'] == ('defined' if male_pred else 'zero_reference_selection_rate')
    aggregate = result['multigroup_fairness']['sex']['metrics']
    if not (female_pred or male_pred):
        assert aggregate['demographic_parity_ratio']['status'] == 'zero_maximum_rate'
        assert aggregate['equalized_odds_ratio']['value'] is None
        assert result['group_metrics']['sex']['groups'][0]['rates']['precision']['status'] == 'no_predicted_positives'


def test_undefined_full_scope_and_fairlearn_evidence():
    result = f.assess(*population([
        ('Female', 'Black', [8, 0, 0, 0]), ('Male', 'White', [0, 0, 2, 8]),
    ]))
    female, male = result['group_metrics']['sex']['groups']
    assert female['rates']['f1']['status'] == 'no_actual_or_predicted_positives'
    assert female['rates']['tpr']['status'] == 'no_actual_positives'
    assert male['rates']['fpr']['status'] == 'no_actual_negatives'
    assert female['rates']['balanced_accuracy']['value'] is None
    for k, group in [('tpr_difference', 'Female'), ('fpr_difference', 'Male')]:
        item = result['multigroup_fairness']['sex']['metrics'][k]
        assert item['value'] is None and item['affected_groups'][0]['group'] == {'sex': group}
        cross = result['cross_verification']['sex']['between_groups'][k]
        assert cross['status'] == 'not_applicable' and cross['fairlearn'] is None
    assert result['pairwise_fairness']['sex'][0]['metrics']['eoddsd']['value'] is None


@pytest.mark.parametrize(('sex', 'status'), [('Female', 'missing_reference_group'), ('Male', 'missing_comparison_group')])
def test_single_group_and_missing_pair(sex, status):
    result = f.assess(*population([(sex, 'White', [2, 1, 1, 2])]))
    assert all(v['status'] == status for v in result['pairwise_fairness']['sex'][0]['metrics'].values())
    assert all(v['status'] == 'insufficient_observed_groups'
               for v in result['multigroup_fairness']['sex']['metrics'].values())


@pytest.mark.parametrize(('counts', 'low'), [([10, 0, 0, 20], False), ([9, 0, 0, 21], True),
                                            ([21, 0, 0, 9], True), ([10, 0, 0, 19], True)])
def test_support_boundaries(counts, low):
    _, groups = f.group_metrics(*population([('Male', 'White', counts)]))
    assert groups['sex']['groups'][0]['support']['low_support'] is low


def test_races_intersections_and_deterministic_order():
    result = f.assess(*population([
        ('Male', 'White', [2, 1, 1, 2]), ('Female', 'Other', [2, 1, 1, 2]),
        ('Male', 'Black', [2, 1, 1, 2]), ('Female', 'Asian-Pac-Islander', [2, 1, 1, 2]),
    ]))
    keys = [g['group'] for g in result['group_metrics']['intersection']['groups']]
    assert keys == [{'sex': 'Female', 'race': 'Asian-Pac-Islander'}, {'sex': 'Female', 'race': 'Other'},
                    {'sex': 'Male', 'race': 'Black'}, {'sex': 'Male', 'race': 'White'}]
    assert result['pairwise_fairness']['race'][1]['primary'] is True
    assert all(all(scheme['reconciliation'].values()) for scheme in result['group_metrics'].values())


@pytest.mark.parametrize('change', ['empty', 'shape', 'length', 'label', 'missing', 'domain', 'index'])
def test_invalid_inputs(change):
    a, p, sensitive = population([('Male', 'White', [1, 1, 1, 1])])
    if change == 'empty':
        a, p, sensitive = a[:0], p[:0], sensitive[:0]
    elif change == 'shape':
        p = p.to_numpy()[:, None]
    elif change == 'length':
        sensitive = sensitive.iloc[:-1]
    elif change == 'label':
        a = np.array([0, 1, 2, 1])
    elif change == 'missing':
        sensitive = sensitive.assign(sex=None)
    elif change == 'domain':
        sensitive = sensitive.assign(race='invalid')
    else:
        p = p.iloc[::-1]
    with pytest.raises(ValueError):
        f.assess(a, p, sensitive)
