"""Synthetic regression tests for candidate V2.1 group-aware allocation."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_config, profile_keys, model_predictor_columns, assign_record_identifiers
from src.splitter_v21 import (
    PARTITIONS, OBJECTIVE_WEIGHTS, target_sizes, allocate_groups,
    split_dataset, validate_partition_integrity, _group_vectors, group_size_bands, size_quotas,
)


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def frame():
    # 160 distinct profiles, two rows per profile, with conflicting labels,
    # varying sensitive attributes and missing categorical values.
    rows = []
    for i in range(160):
        for j in range(2):
            rows.append({
                'age': 20 + i % 40, 'workclass': pd.NA if i % 7 == 0 else 'Private',
                'fnlwgt': 10000 + i * 2 + j, 'education': 'Bachelors',
                'education-num': 13, 'marital-status': 'Never-married',
                'occupation': 'Sales', 'relationship': 'Not-in-family',
                'race': ['White', 'Black', 'Other'][i % 3],
                'sex': ['Female', 'Male'][(i+j) % 2],
                'capital-gain': i * 100, 'capital-loss': 0,
                'hours-per-week': 40, 'native-country': 'United-States',
                'income': (i+j) % 2,
            })
    raw = pd.DataFrame(rows)
    return pd.concat([assign_record_identifiers(raw.iloc[:161], 'adult.data'),
                      assign_record_identifiers(raw.iloc[161:], 'adult.test')], ignore_index=True)


def test_approved_targets_and_weights():
    assert target_sizes(48842).tolist() == [31259, 7815, 9768]
    assert target_sizes(320).tolist() == [205, 51, 64]
    assert OBJECTIVE_WEIGHTS == {'size': .25, 'target': .10, 'sex': .075,
                                 'race': .075, 'sex_target': .15, 'race_target': .10,
                                 'profile_count': .15, 'group_size_band': .10}
    assert sum(OBJECTIVE_WEIGHTS.values()) == pytest.approx(1)


def test_all_records_and_columns_preserved(frame, config):
    splits = split_dataset(frame, config)
    assert set(splits) == set(PARTITIONS)
    assert sum(map(len, splits.values())) == len(frame)
    assert all(not part.empty for part in splits.values())
    validate_partition_integrity(frame, splits, config)
    assert all(list(part.columns) == list(frame.columns) for part in splits.values())


def test_group_isolation_including_missing_and_conflicting_labels(frame, config):
    keys = profile_keys(frame, model_predictor_columns(config))
    labels = allocate_groups(frame, config)
    audit = pd.DataFrame({'profile': keys, 'partition': labels, 'income': frame.income})
    assert audit.groupby('profile').partition.nunique().max() == 1
    assert audit.groupby('profile').income.nunique().max() == 2
    assert keys.nunique() == 160
    assert frame.workclass.isna().any()


def test_deterministic_after_shuffle(frame, config):
    def assignments(data):
        return pd.Series(allocate_groups(data, config).to_numpy(), index=data.record_id).sort_index()
    pd.testing.assert_series_equal(assignments(frame), assignments(frame))
    pd.testing.assert_series_equal(assignments(frame), assignments(frame.sample(frac=1, random_state=11)))


def test_input_is_not_modified(frame, config):
    before = frame.copy(deep=True)
    splits = split_dataset(frame, config)
    splits['train'].iloc[0, splits['train'].columns.get_loc('age')] = 99
    pd.testing.assert_frame_equal(frame, before)


def test_group_vectors_account_for_all_eight_families(frame, config):
    keys = profile_keys(frame, model_predictor_columns(config))
    codes, unique = pd.factorize(keys)
    vectors, families = _group_vectors(frame, codes, len(unique), 'income')
    assert set(families) == set(OBJECTIVE_WEIGHTS)
    for name, columns in families.items():
        expected = np.ones(len(unique), dtype=int) if name in {"profile_count", "group_size_band"} else vectors[:, 0]
        np.testing.assert_array_equal(vectors[:, columns].sum(axis=1), expected)
    assert vectors[:, families["group_size_band"]].shape[1] == 1
    assert vectors[:, families["profile_count"]].sum() == 160
    assert vectors[:, 0].sum() == len(frame)


@pytest.mark.parametrize('bad_seed', [7, 42.0, True])
def test_invalid_seed_rejected(frame, config, bad_seed):
    config = copy.deepcopy(config)
    config['random_seed'] = bad_seed
    with pytest.raises(ValueError, match='seed'):
        allocate_groups(frame, config)


def test_invalid_proportions_rejected(frame, config):
    config = copy.deepcopy(config)
    config['split']['proportions'] = {'train': .5, 'validation': .3, 'protected_test': .2}
    with pytest.raises(ValueError, match='proportions'):
        allocate_groups(frame, config)


def test_insufficient_groups_rejected(frame, config):
    with pytest.raises(ValueError, match='three distinct predictor groups'):
        allocate_groups(frame.iloc[:4], config)


def test_missing_sensitive_value_rejected(frame, config):
    frame.loc[0, 'sex'] = pd.NA
    with pytest.raises(ValueError, match='complete'):
        allocate_groups(frame, config)


def test_missing_record_detected(frame, config):
    splits = split_dataset(frame, config)
    splits['train'] = splits['train'].iloc[1:]
    with pytest.raises(ValueError, match='coverage'):
        validate_partition_integrity(frame, splits, config)


def test_duplicate_assignment_detected(frame, config):
    splits = split_dataset(frame, config)
    splits['validation'] = pd.concat([splits['validation'], splits['train'].iloc[:1]])
    with pytest.raises(ValueError, match='Record ID overlap'):
        validate_partition_integrity(frame, splits, config)


def test_cross_partition_profile_detected(frame, config):
    splits = split_dataset(frame, config)
    moved = splits['train'].iloc[:1]
    splits['train'] = splits['train'].iloc[1:]
    splits['validation'] = pd.concat([splits['validation'], moved])
    with pytest.raises(ValueError, match='Predictor-profile overlap'):
        validate_partition_integrity(frame, splits, config)


def test_changed_record_detected(frame, config):
    splits = split_dataset(frame, config)
    part = splits['train']
    part.loc[part.index[0], 'fnlwgt'] += 1
    with pytest.raises(AssertionError):
        validate_partition_integrity(frame, splits, config)


def test_band_boundaries():
    np.testing.assert_array_equal(group_size_bands(np.array([1, 2, 3, 5, 6, 10, 11, 36])),
                                  [0, 1, 2, 2, 3, 3, 4, 4])


@pytest.mark.parametrize("sizes", [[0, 1], [-1, 2], [1.5, 2]])
def test_invalid_group_sizes(sizes):
    with pytest.raises(ValueError, match="positive integers"):
        group_size_bands(np.array(sizes))


@pytest.fixture
def mixed_frame(frame):
    # Use all five bands, with a substantial singleton population.
    # Reassign synthetic identifiers only; never reassign real dataset IDs.
    sizes = [1] * 100 + [2] * 25 + [3, 5, 6, 10, 11, 36] * 5
    assert len(sizes) <= 160
    rows = []
    for i, size in enumerate(sizes):
        for j in range(size):
            rows.append(frame.iloc[2*i + j % 2].to_dict())
    raw = pd.DataFrame(rows).drop(columns=["record_id", "source_file", "source_row_number"])
    return assign_record_identifiers(raw, "adult.data").reset_index(drop=True), np.array(sizes)


def test_mixed_band_vectors(mixed_frame, config):
    data, sizes = mixed_frame
    codes, unique = pd.factorize(profile_keys(data, model_predictor_columns(config)))
    vectors, families = _group_vectors(data, codes, len(unique), "income")
    np.testing.assert_array_equal(vectors[:, 0], sizes)
    np.testing.assert_array_equal(vectors[:, families["profile_count"]].ravel(), np.ones(len(sizes)))
    bands = vectors[:, families["group_size_band"]]
    np.testing.assert_array_equal(bands.sum(axis=1), np.ones(len(sizes)))
    np.testing.assert_array_equal(bands.sum(axis=0), [100, 25, 10, 10, 10])
    np.testing.assert_array_equal(bands @ np.arange(5), group_size_bands(sizes))


def test_mixed_groups_preserved_and_repeatable(mixed_frame, config):
    data, sizes = mixed_frame
    splits = split_dataset(data, config)
    validate_partition_integrity(data, splits, config)
    counts = [profile_keys(part, model_predictor_columns(config)).nunique() for part in splits.values()]
    assert sum(counts) == len(sizes)
    def assignments(d):
        return pd.Series(allocate_groups(d, config).to_numpy(), index=d.record_id).sort_index()
    pd.testing.assert_series_equal(assignments(data), assignments(data.sample(frac=1, random_state=42)))


def test_exact_proportional_quotas():
    quotas = size_quotas(np.array([1]*100 + [2]*100))
    assert {k: v.tolist() for k,v in quotas.items()} == {1:[64,16,20],2:[64,16,20]}


def test_singletons_reconcile_row_targets():
    sizes = np.array([1]*100 + [2]*7 + [11]*3)
    quotas = size_quotas(sizes)
    for k, q in quotas.items():
        assert q.sum() == (sizes == k).sum()
        assert (q >= 0).all()
    np.testing.assert_array_equal(sum(k*q for k,q in quotas.items()), target_sizes(int(sizes.sum())))


def test_mixed_allocation_fulfils_exact_size_quotas(mixed_frame, config):
    data, sizes = mixed_frame
    expected = size_quotas(sizes)
    splits = split_dataset(data, config)
    for i, name in enumerate(PARTITIONS):
        actual = profile_keys(splits[name], model_predictor_columns(config)).value_counts().value_counts()
        for size, q in expected.items():
            assert int(actual.get(size, 0)) == q[i]
    np.testing.assert_array_equal([len(splits[p]) for p in PARTITIONS], target_sizes(len(data)))


def test_infeasible_nonempty_quotas_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        size_quotas(np.array([2,3,4]))


def test_quotas_without_singletons_preserve_groups():
    sizes = np.array([2]*7 + [3]*9)
    quotas = size_quotas(sizes)
    assert all(q.sum() == (sizes == k).sum() for k,q in quotas.items())
    assert all((q >= 0).all() for q in quotas.values())
