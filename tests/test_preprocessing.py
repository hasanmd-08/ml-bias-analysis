"""Known-answer tests for training-only preprocessing using synthetic observations."""
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder

from src import data_loader, preprocessing as pp


ORDER = [
    'age', 'capital-gain', 'capital-loss', 'hours-per-week', 'workclass',
    'education', 'marital-status', 'occupation', 'relationship', 'native-country',
]
NAMES = (
    'numerical__age', 'numerical__capital-gain', 'numerical__capital-loss',
    'numerical__hours-per-week', 'categorical__workclass_Missing',
    'categorical__workclass_Private', 'categorical__workclass_Self-emp-inc',
    'categorical__education_Bachelors', 'categorical__education_HS-grad',
    'categorical__marital-status_Never-married', 'categorical__occupation_Missing',
    'categorical__occupation_Sales', 'categorical__relationship_Not-in-family',
    'categorical__native-country_Canada', 'categorical__native-country_United-States',
)


@pytest.fixture
def training():
    return pd.DataFrame({
        'income': [0, 1, 0, 0, 1, 1],
        'education': pd.array(['HS-grad', 'Bachelors', 'HS-grad', 'HS-grad', 'HS-grad', 'HS-grad'], dtype='string'),
        'workclass': ['Private', None, pd.NA, np.nan, 'Self-emp-inc', 'Private'],
        'age': pd.array([20, 40, None, 60, 100, 20], dtype='Int64'),
        'capital-gain': [0, 0, pd.NA, 10000, 0, 0],
        'capital-loss': [0] * 6,
        'hours-per-week': [40, 20, np.nan, 60, 80, 40],
        'marital-status': ['Never-married'] * 6,
        'occupation': ['Sales', 'Sales', None, 'Sales', 'Sales', 'Sales'],
        'relationship': ['Not-in-family'] * 6,
        'native-country': ['United-States', 'Canada', 'United-States', 'United-States', 'United-States', 'United-States'],
        'race': ['White', 'Black', 'White', 'Black', 'Other', 'White'],
        'sex': ['Female', 'Male', 'Female', 'Female', 'Male', 'Male'],
        'fnlwgt': [100] * 6,
        'education-num': [9, 13, 9, 9, 9, 9],
        'record_id': [f'adult.data:{i:06d}' for i in range(6)],
        'source_file': ['adult.data'] * 6,
        'source_row_number': list(range(6)),
    }, index=[20, 3, 71, 9, 14, 5])


def numerical_steps(fitted):
    return fitted.named_transformers_['numerical'].named_steps


def encoder(fitted):
    return fitted.named_transformers_['categorical'].named_steps['encoder']


def fitted_state(fitted):
    steps = numerical_steps(fitted)
    return (
        steps['imputer'].statistics_.copy(), steps['scaler'].mean_.copy(),
        steps['scaler'].var_.copy(), steps['scaler'].scale_.copy(),
        *(levels.copy() for levels in encoder(fitted).categories_),
    )


def assert_same_state(left, right):
    assert len(left) == len(right)
    for first, second in zip(left, right):
        np.testing.assert_array_equal(first, second)


def test_predictor_selection_and_no_passthrough(training):
    frame = pp.extract_predictors(training)
    assert frame.shape == (6, 10)
    assert list(frame) == ORDER
    assert set(frame) == set(data_loader.APPROVED_PREDICTORS)
    pd.testing.assert_index_equal(frame.index, training.index)
    fitted = pp.fit_preprocessor(training)
    assert fitted.sparse_threshold == 1.0
    assert fitted.remainder == 'drop'
    assert fitted.feature_names_in_.tolist() == ORDER
    changed = training.assign(sex='changed', race='changed', income=-1, fnlwgt=-1,
                              **{'education-num': -1, 'record_id': 'changed',
                                 'source_file': 'changed', 'source_row_number': -1,
                                 'unrelated': 'changed'})
    expected = pp.transform_preprocessor(fitted, training)
    np.testing.assert_array_equal(pp.transform_preprocessor(fitted, changed).toarray(), expected.toarray())
    np.testing.assert_array_equal(
        pp.transform_preprocessor(fitted, training[ORDER[::-1]]).toarray(), expected.toarray(),
    )


def test_schema_validation(training):
    with pytest.raises(TypeError, match='DataFrame'):
        pp.fit_preprocessor(training.to_numpy())
    with pytest.raises(data_loader.SchemaError, match='Missing required predictors.*age'):
        pp.fit_preprocessor(training.drop(columns='age'))
    with pytest.raises(data_loader.SchemaError, match='duplicate column names'):
        pp.fit_preprocessor(pd.concat([training, training[['income']]], axis=1))
    with pytest.raises(data_loader.SchemaError, match='at least one observation'):
        pp.fit_preprocessor(training.iloc[:0])


@pytest.mark.parametrize('value', ['42', 'NaN', 'invalid', True, 2+1j, np.inf, -np.inf])
def test_invalid_numerical_values(training, value):
    with pytest.raises(ValueError, match='Numerical predictor.*age'):
        pp.fit_preprocessor(training.assign(age=value))


def test_all_missing_numerical_feature_fails_only_for_fitting(training):
    missing = training.assign(age=None)
    with pytest.raises(ValueError, match='All-missing numerical fitting predictors.*age'):
        pp.fit_preprocessor(missing)
    fitted = pp.fit_preprocessor(training)
    expected = (40 - numerical_steps(fitted)['scaler'].mean_[0]) / numerical_steps(fitted)['scaler'].scale_[0]
    np.testing.assert_allclose(pp.transform_preprocessor(fitted, missing)[:, 0].toarray(), expected)


def test_numerical_imputation_and_scaling(training):
    fitted = pp.fit_preprocessor(training)
    steps = numerical_steps(fitted)
    imputed = np.array([
        [20, 0, 0, 40], [40, 0, 0, 20], [40, 0, 0, 40],
        [60, 10000, 0, 60], [100, 0, 0, 80], [20, 0, 0, 40],
    ])
    np.testing.assert_array_equal(steps['imputer'].statistics_, [40, 0, 0, 40])
    np.testing.assert_array_equal(steps['imputer'].transform(pp.extract_predictors(training)[ORDER[:4]]), imputed)
    np.testing.assert_allclose(steps['scaler'].mean_, [140 / 3, 5000 / 3, 0, 140 / 3])
    np.testing.assert_allclose(steps['scaler'].var_, [6800 / 9, 125000000 / 9, 0, 3200 / 9])
    assert steps['scaler'].scale_[2] == 1
    numerical = pp.transform_preprocessor(fitted, training).toarray()[:, :4]
    np.testing.assert_allclose(numerical.mean(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(numerical.var(axis=0), [1, 1, 0, 1])
    np.testing.assert_allclose(numerical[3, 1], math.sqrt(5))


def test_missing_normalization_and_category_retention(training):
    normalized = pp.extract_predictors(training)
    assert normalized['workclass'].isna().tolist() == [False, True, True, True, False, False]
    assert all(isinstance(value, float) and math.isnan(value) for value in normalized['workclass'].iloc[1:4])
    assert normalized.loc[14, 'workclass'] == 'Self-emp-inc'
    fitted = pp.fit_preprocessor(training)
    one_hot = encoder(fitted)
    assert one_hot.drop is None and one_hot.min_frequency is None and one_hot.max_categories is None
    assert one_hot.categories_[0].tolist() == ['Missing', 'Private', 'Self-emp-inc']
    matrix = pp.transform_preprocessor(fitted, training).toarray()
    np.testing.assert_array_equal(matrix[:, 4:7], [
        [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0],
    ])
    np.testing.assert_array_equal(matrix[:, 4:].sum(axis=1), [6] * 6)
    literal = training.assign(workclass='?')
    assert pp.extract_predictors(literal)['workclass'].tolist() == ['?'] * 6
    assert encoder(pp.fit_preprocessor(literal)).categories_[0].tolist() == ['?']


@pytest.mark.parametrize(('value', 'message'), [('Missing', 'reserved token'), (7, 'requires strings')])
def test_invalid_categorical_values(training, value, message):
    invalid = training.assign(workclass=value)
    with pytest.raises(ValueError, match=message):
        pp.fit_preprocessor(invalid)
    with pytest.raises(ValueError, match=message):
        pp.transform_preprocessor(pp.fit_preprocessor(training), invalid)


def test_matrix_feature_names_and_dimensions(training):
    fitted = pp.fit_preprocessor(training)
    matrix = pp.transform_preprocessor(fitted, training)
    assert isspmatrix_csr(matrix)
    assert matrix.dtype == np.float64
    assert np.isfinite(matrix.data).all()
    expected_width = 4 + sum([3, 2, 1, 2, 1, 2])  # Fixture vocabulary sizes.
    assert matrix.shape == (len(training), expected_width)
    assert pp.feature_names(fitted) == NAMES
    assert len(set(NAMES)) == matrix.shape[1]
    np.testing.assert_array_equal(matrix[0].toarray(), matrix[-1].toarray())


def test_csr_even_when_column_transformer_returns_dense(training):
    singleton = training.iloc[[0]]
    fitted = pp.fit_preprocessor(singleton)
    assert fitted.sparse_output_ is False
    matrix = pp.transform_preprocessor(fitted, singleton)
    assert isspmatrix_csr(matrix) and matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix.toarray(), [[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])


def test_matrix_integrity_rejects_bad_transform_result(training, monkeypatch):
    fitted = pp.fit_preprocessor(training)
    monkeypatch.setattr(fitted, 'transform', lambda _: np.full((6, len(NAMES)), np.inf))
    with pytest.raises(ValueError, match='nonfinite'):
        pp.transform_preprocessor(fitted, training)
    monkeypatch.setattr(fitted, 'transform', lambda _: np.zeros((5, len(NAMES))))
    with pytest.raises(ValueError, match='dimensions'):
        pp.transform_preprocessor(fitted, training)


def test_alignment_and_input_immutability(training):
    ordered = training.iloc[[5, 4, 0, 2, 1, 3]]
    snapshot = ordered.copy(deep=True)
    fitted = pp.fit_preprocessor(ordered)
    matrix = pp.transform_preprocessor(fitted, ordered)
    pairs = []
    for i, row in enumerate(ordered.itertuples()):
        expected = pp.transform_preprocessor(fitted, ordered.iloc[[i]])
        np.testing.assert_array_equal(matrix[i].toarray(), expected.toarray())
        pairs.append((row.Index, row.record_id, row.income, row.sex, row.race))
    assert pairs == [
        (5, 'adult.data:000005', 1, 'Male', 'White'),
        (14, 'adult.data:000004', 1, 'Male', 'Other'),
        (20, 'adult.data:000000', 0, 'Female', 'White'),
        (71, 'adult.data:000002', 0, 'Female', 'White'),
        (3, 'adult.data:000001', 1, 'Male', 'Black'),
        (9, 'adult.data:000003', 0, 'Female', 'Black'),
    ]
    pd.testing.assert_frame_equal(ordered, snapshot, check_exact=True)


def test_leakage_and_unknown_category_behavior(training, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected data load or refit')

    for name in ('load_config', 'read_raw_file', 'prepare_dataset'):
        monkeypatch.setattr(data_loader, name, forbidden)
    monkeypatch.setattr(pd, 'read_csv', forbidden)
    fitted = pp.fit_preprocessor(training)
    state = fitted_state(fitted)
    assert state[0][0] == 40
    assert 'Federal-gov' not in encoder(fitted).categories_[0]
    monkeypatch.setattr(fitted, 'fit', forbidden)
    monkeypatch.setattr(fitted, 'fit_transform', forbidden)
    for pipeline in fitted.named_transformers_.values():
        for step in [pipeline, *pipeline.named_steps.values()]:
            monkeypatch.setattr(step, 'fit', forbidden)
            monkeypatch.setattr(step, 'fit_transform', forbidden)
    held_out = training.iloc[:2].assign(age=[110, 120], workclass='Federal-gov')
    snapshot = held_out.copy(deep=True)
    actual = pp.transform_preprocessor(fitted, held_out).toarray()
    assert actual.shape == (2, len(NAMES))
    np.testing.assert_array_equal(actual[:, 4:7], np.zeros((2, 3)))
    np.testing.assert_allclose(actual[:, 0], ([110, 120] - state[1][0]) / state[3][0])
    assert pp.feature_names(fitted) == NAMES
    assert_same_state(state, fitted_state(fitted))
    pd.testing.assert_frame_equal(held_out, snapshot, check_exact=True)


def test_transform_before_fit_fails(training):
    with pytest.raises(NotFittedError):
        pp.transform_preprocessor(pp.build_preprocessor(), training)


def test_deterministic_fit_and_joblib_roundtrip(training, tmp_path):
    fitted = pp.fit_preprocessor(training)
    second = pp.fit_preprocessor(training.copy(deep=True))
    path = tmp_path / 'preprocessor.joblib'
    pp.save_preprocessor(fitted, path)
    reloaded = pp.load_trusted_preprocessor(path)
    for other in (second, reloaded):
        assert pp.feature_names(other) == pp.feature_names(fitted)
        assert_same_state(fitted_state(other), fitted_state(fitted))
        for frame in (training, training.iloc[[4, 0]].assign(workclass='Federal-gov')):
            expected = pp.transform_preprocessor(fitted, frame)
            actual = pp.transform_preprocessor(other, frame)
            assert isspmatrix_csr(actual) and actual.dtype == np.float64
            for attribute in ('data', 'indices', 'indptr'):
                np.testing.assert_array_equal(getattr(actual, attribute), getattr(expected, attribute))


def test_persistence_paths_and_existing_file_protection(training, tmp_path):
    fitted = pp.fit_preprocessor(training)
    missing = tmp_path / 'absent-parent' / 'preprocessor.joblib'
    with pytest.raises(FileNotFoundError):
        pp.save_preprocessor(fitted, missing)
    with pytest.raises(FileNotFoundError):
        pp.load_trusted_preprocessor(missing)
    path = tmp_path / 'existing.joblib'
    joblib.dump({'not': 'a preprocessor'}, path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        pp.save_preprocessor(fitted, path)
    assert path.read_bytes() == before
    with pytest.raises(TypeError, match='ColumnTransformer'):
        pp.load_trusted_preprocessor(path)


def test_failed_serialization_removes_partial_file(training, tmp_path, monkeypatch):
    def fail(_, stream):
        stream.write(b'partial')
        raise OSError('synthetic serialization failure')

    path = tmp_path / 'partial.joblib'
    monkeypatch.setattr(joblib, 'dump', fail)
    with pytest.raises(OSError, match='synthetic serialization failure'):
        pp.save_preprocessor(pp.fit_preprocessor(training), path)
    assert not path.exists()


def test_passthrough_transformer_rejected_by_all_public_consumers(training, tmp_path):
    invalid = ColumnTransformer([
        ('numerical', 'passthrough', ORDER[:4]),
        ('categorical', OneHotEncoder(handle_unknown='ignore'), ORDER[4:]),
    ], sparse_threshold=1.0).fit(pp.extract_predictors(training.iloc[[0, 4]]))
    with pytest.raises(ValueError, match='numerical preprocessing pipeline structure'):
        pp.feature_names(invalid)
    with pytest.raises(ValueError, match='numerical preprocessing pipeline structure'):
        pp.transform_preprocessor(invalid, training)
    destination = tmp_path / 'should-not-exist.joblib'
    with pytest.raises(ValueError, match='numerical preprocessing pipeline structure'):
        pp.save_preprocessor(invalid, destination)
    assert not destination.exists()
    artefact = tmp_path / 'invalid.joblib'
    joblib.dump(invalid, artefact)
    with pytest.raises(ValueError, match='numerical preprocessing pipeline structure'):
        pp.load_trusted_preprocessor(artefact)


@pytest.mark.parametrize('parameters', [
    {'numerical__imputer__strategy': 'mean'},
    {'numerical__scaler__with_mean': False},
    {'numerical__scaler__with_std': False},
    {'categorical__imputer__fill_value': 'Other'},
    {'categorical__imputer__keep_empty_features': False},
    {'categorical__encoder__handle_unknown': 'error'},
    {'categorical__encoder__drop': 'first'},
    {'categorical__encoder__sparse_output': False},
    {'categorical__encoder__min_frequency': 2},
    {'categorical__encoder__max_categories': 2},
    {'sparse_threshold': 0.3},
    {'remainder': 'passthrough'},
    {'verbose_feature_names_out': False},
])
def test_incorrect_configured_transformer_rejected(training, parameters):
    invalid = pp.build_preprocessor().set_params(**parameters).fit(pp.extract_predictors(training))
    with pytest.raises(ValueError, match='Invalid .*configuration'):
        pp.feature_names(invalid)


@pytest.mark.parametrize('change', ['columns', 'name', 'extra_pipeline_step'])
def test_incorrect_transformer_structure_rejected(training, change):
    invalid = pp.build_preprocessor()
    name, pipeline, columns = invalid.transformers[0]
    if change == 'columns':
        columns = columns[::-1]
    elif change == 'name':
        name = 'numeric'
    else:
        pipeline.steps.append(('extra', 'passthrough'))
    invalid.transformers[0] = (name, pipeline, columns)
    invalid.fit(pp.extract_predictors(training))
    with pytest.raises(ValueError, match='predictor assignments|pipeline structure'):
        pp.feature_names(invalid)


def test_incorrect_fitted_pipeline_configuration_rejected(training):
    fitted = pp.fit_preprocessor(training)
    numerical_steps(fitted)['scaler'].set_params(with_std=False)
    with pytest.raises(ValueError, match="configuration for 'scaler'"):
        pp.feature_names(fitted)


def test_inconsistent_fitted_output_dimensions_rejected(training):
    fitted = pp.fit_preprocessor(training)
    fitted.output_indices_['categorical'] = slice(4, len(NAMES) - 1)
    with pytest.raises(ValueError, match='feature names or output dimensions'):
        pp.feature_names(fitted)


def test_entirely_missing_categorical_feature_keeps_one_output(training, tmp_path):
    frame = training.assign(workclass=[None, pd.NA, np.nan, None, pd.NA, np.nan])
    fitted = pp.fit_preprocessor(frame)
    path = tmp_path / 'all-missing-category.joblib'
    pp.save_preprocessor(fitted, path)
    restored = pp.load_trusted_preprocessor(path)
    names = (*NAMES[:5], *NAMES[7:])
    for preprocessor in (fitted, restored):
        assert pp.feature_names(preprocessor) == names
        assert encoder(preprocessor).categories_[0].tolist() == ['Missing']
        matrix = pp.transform_preprocessor(preprocessor, frame)
        assert matrix.shape == (6, 13)
        np.testing.assert_array_equal(matrix[:, 4].toarray(), np.ones((6, 1)))
        with_unknown = frame.assign(workclass='Private')
        unknown_matrix = pp.transform_preprocessor(preprocessor, with_unknown)
        assert unknown_matrix.shape == matrix.shape
        np.testing.assert_array_equal(unknown_matrix[:, 4].toarray(), np.zeros((6, 1)))
        np.testing.assert_array_equal(unknown_matrix[:, 5:].toarray(), matrix[:, 5:].toarray())
