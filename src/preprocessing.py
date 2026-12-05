"""Fit and reuse the approved Adult feature transformation on supplied DataFrames.

The caller owns partition selection and record access. The matrix keeps positional
alignment with the input frame, which retains its labels and audit columns.
"""
from __future__ import annotations

from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .data_loader import APPROVED_PREDICTORS, SchemaError


NUMERICAL_PREDICTORS = ('age', 'capital-gain', 'capital-loss', 'hours-per-week')
CATEGORICAL_PREDICTORS = tuple(name for name in APPROVED_PREDICTORS if name not in NUMERICAL_PREDICTORS)
_PREDICTORS = NUMERICAL_PREDICTORS + CATEGORICAL_PREDICTORS
_MISSING_TOKEN = 'Missing'


def extract_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a new ordered predictor frame, preserving the original index.

    Accept real numeric scalars and string categories, including pandas missing
    values. Reject invalid schemas, nonfinite numbers and the reserved category.
    Extra columns, including audit fields and labels, stay with the caller.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Preprocessing input must be a pandas DataFrame.')
    if not frame.columns.is_unique:
        raise SchemaError('Preprocessing input contains duplicate column names.')
    missing = [name for name in _PREDICTORS if name not in frame.columns]
    if missing:
        raise SchemaError(f'Missing required predictors: {missing}.')
    if frame.empty:
        raise SchemaError('Preprocessing requires at least one observation.')

    normalized = {}
    for name in NUMERICAL_PREDICTORS:
        values = frame[name].to_numpy(dtype=object, copy=True, na_value=np.nan)
        if any(not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) for value in values):
            raise ValueError(f'Numerical predictor {name!r} requires real numbers or missing values.')
        try:
            numbers = values.astype(np.float64)
        except (ValueError, OverflowError) as error:
            raise ValueError(f'Numerical predictor {name!r} cannot be represented as float64.') from error
        if np.isinf(numbers).any():
            raise ValueError(f'Numerical predictor {name!r} contains infinite values.')
        normalized[name] = numbers

    for name in CATEGORICAL_PREDICTORS:
        values = frame[name].to_numpy(dtype=object, copy=True, na_value=np.nan)
        observed = values[pd.notna(values)]
        if any(not isinstance(value, str) for value in observed):
            raise ValueError(f'Categorical predictor {name!r} requires strings or missing values.')
        if _MISSING_TOKEN in observed:
            raise ValueError(f'Categorical predictor {name!r} contains reserved token {_MISSING_TOKEN!r}.')
        normalized[name] = values

    return pd.DataFrame(normalized, index=frame.index.copy())


def build_preprocessor() -> ColumnTransformer:
    """Construct an unfitted transformer for the normalized predictor frame."""
    numerical = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=_MISSING_TOKEN, keep_empty_features=True)),
        ('encoder', OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=True)),
    ])
    return ColumnTransformer([
        ('numerical', numerical, list(NUMERICAL_PREDICTORS)),
        ('categorical', categorical, list(CATEGORICAL_PREDICTORS)),
    ], remainder='drop', sparse_threshold=1.0, verbose_feature_names_out=True)


def fit_preprocessor(training: pd.DataFrame) -> ColumnTransformer:
    """Fit a new transformer exclusively on the supplied training frame.

    Raise a validation error if any numerical predictor has no observed values.
    The caller must supply the authorized fitting rows.
    """
    predictors = extract_predictors(training)
    empty = predictors[list(NUMERICAL_PREDICTORS)].isna().all()
    if empty.any():
        raise ValueError(f'All-missing numerical fitting predictors: {empty.index[empty].tolist()}.')
    return build_preprocessor().fit(predictors)


def _check_pipeline(actual: Pipeline, expected: Pipeline, name: str, *, fitted: bool) -> None:
    if type(actual) is not Pipeline or list(actual.named_steps) != list(expected.named_steps):
        raise ValueError(f'Invalid {name} preprocessing pipeline structure.')
    for step_name, reference in expected.steps:
        step = actual.named_steps[step_name]
        if type(step) is not type(reference):
            raise ValueError(f'Invalid {name} preprocessing step {step_name!r}.')
        parameters = step.get_params(deep=False)
        if isinstance(step, SimpleImputer):
            missing = parameters.pop('missing_values')
            if not isinstance(missing, (float, np.floating)) or not np.isnan(missing):
                raise ValueError(f'Invalid {name} preprocessing missing-value configuration.')
        approved = reference.get_params(deep=False)
        approved.pop('missing_values', None)
        if parameters != approved:
            raise ValueError(f'Invalid {name} preprocessing configuration for {step_name!r}.')
        if fitted:
            check_is_fitted(step)


def _validate_fitted_preprocessor(preprocessor: ColumnTransformer) -> tuple[str, ...]:
    if not isinstance(preprocessor, ColumnTransformer):
        raise TypeError('Expected a fitted preprocessing ColumnTransformer.')
    check_is_fitted(preprocessor)
    if tuple(getattr(preprocessor, 'feature_names_in_', ())) != _PREDICTORS:
        raise ValueError('Fitted transformer does not have the approved ordered predictors.')
    if (preprocessor.remainder != 'drop' or preprocessor.sparse_threshold != 1.0
            or preprocessor.verbose_feature_names_out is not True or preprocessor.transformer_weights is not None):
        raise ValueError('Invalid preprocessing ColumnTransformer configuration.')

    approved = build_preprocessor().transformers
    for entries, fitted in ((preprocessor.transformers, False), (preprocessor.transformers_, True)):
        if len(entries) != len(approved):
            raise ValueError('Invalid preprocessing transformer structure.')
        for (name, pipeline, columns), (expected_name, reference, ordered) in zip(entries, approved):
            if name != expected_name or not isinstance(columns, (list, tuple)) or list(columns) != ordered:
                raise ValueError('Invalid preprocessing transformer names or predictor assignments.')
            _check_pipeline(pipeline, reference, name, fitted=fitted)

    fitted = preprocessor.named_transformers_
    numerical = fitted['numerical'].named_steps
    categorical = fitted['categorical'].named_steps
    num_width = len(NUMERICAL_PREDICTORS)
    cat_width = len(CATEGORICAL_PREDICTORS)
    vocabularies = categorical['encoder'].categories_
    if (any(np.shape(numerical['scaler'].__dict__.get(field)) != (num_width,)
            for field in ('mean_', 'var_', 'scale_'))
            or np.shape(numerical['imputer'].statistics_) != (num_width,)
            or np.shape(categorical['imputer'].statistics_) != (cat_width,)
            or len(vocabularies) != cat_width or any(len(levels) == 0 for levels in vocabularies)):
        raise ValueError('Inconsistent learned preprocessing feature dimensions.')

    expected_names = tuple(f'numerical__{name}' for name in NUMERICAL_PREDICTORS) + tuple(
        f'categorical__{name}_{level}'
        for name, levels in zip(CATEGORICAL_PREDICTORS, vocabularies)
        for level in levels
    )
    names = tuple(preprocessor.get_feature_names_out())
    widths = preprocessor.output_indices_
    if (names != expected_names or len(set(names)) != len(names)
            or widths.get('numerical') != slice(0, num_width)
            or widths.get('categorical') != slice(num_width, len(names))):
        raise ValueError('Inconsistent preprocessing feature names or output dimensions.')
    return names


def feature_names(preprocessor: ColumnTransformer) -> tuple[str, ...]:
    """Return unique prefixed names after validating the fitted preprocessing contract."""
    return _validate_fitted_preprocessor(preprocessor)


def transform_preprocessor(preprocessor: ColumnTransformer, frame: pd.DataFrame) -> csr_matrix:
    """Transform supplied rows without refitting and return finite float64 CSR.

    Matrix row i corresponds to input iloc[i]. Reject unfitted transformers,
    invalid inputs, and output that disagrees with the row or feature counts.
    """
    names = feature_names(preprocessor)
    predictors = extract_predictors(frame)
    matrix = csr_matrix(preprocessor.transform(predictors), dtype=np.float64)
    if matrix.shape != (len(frame), len(names)) or not np.isfinite(matrix.data).all():
        raise ValueError('Transformed matrix has inconsistent dimensions or nonfinite values.')
    return matrix


def save_preprocessor(preprocessor: ColumnTransformer, path: str | Path) -> None:
    """Write a fitted Joblib transformer to a new local file with an existing parent.

    Raise on invalid estimators or paths. Preserve existing files and remove a
    partial file if serialization fails. The artefact contains no feature matrix.
    """
    feature_names(preprocessor)
    path = Path(path)
    stream = path.open('xb')
    try:
        with stream:
            joblib.dump(preprocessor, stream)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_trusted_preprocessor(path: str | Path) -> ColumnTransformer:
    """Read a trusted local Joblib artefact and check its fitted preprocessing contract.

    The caller must establish trust before calling. Joblib can execute code during
    deserialization. File, deserialization, and validation errors propagate.
    """
    with Path(path).open('rb') as stream:
        preprocessor = joblib.load(stream)
    feature_names(preprocessor)
    return preprocessor
