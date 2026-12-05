"""Permanent training-only EDA tests (MIN-TASK-004-E03)."""

import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from PIL import Image

from src import data_loader, eda, split_persistence, split_persistence_v21


ROOT = Path(__file__).resolve().parents[1]
PREDICTORS = [
    'age', 'workclass', 'education', 'marital-status', 'occupation',
    'relationship', 'capital-gain', 'capital-loss', 'hours-per-week', 'native-country',
]


def fingerprint(data):
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def write_bytes(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_json(path, payload):
    path.write_bytes(json.dumps(payload, allow_nan=False).encode('utf-8'))


def renew_training_fingerprint(root, monkeypatch):
    summary_path = root / eda.SUMMARY
    summary = json.loads(summary_path.read_bytes())
    summary['artefacts'][eda.TRAIN] = fingerprint((root / eda.TRAIN).read_bytes())
    write_json(summary_path, summary)
    monkeypatch.setattr(eda, 'APPROVED_SUMMARY_SHA256', fingerprint(summary_path.read_bytes())['sha256'])


@pytest.fixture
def frozen_root(tmp_path, monkeypatch):
    # Rows 0/1 share a profile (including missing categories) and disagree on income.
    # Rows 4/5 share a profile and agree on income, despite differing audit fields.
    train = (
        'record_id,source_file,source_row_number,age,workclass,fnlwgt,education,education-num,'
        'marital-status,occupation,relationship,race,sex,capital-gain,capital-loss,'
        'hours-per-week,native-country,income\n'
        'adult.data:000000,adult.data,0,20,,100,HS-grad,9,Never-married,,Own-child,White,Male,0,0,40,United-States,0\n'
        'adult.data:000001,adult.data,1,20,,200,HS-grad,9,Never-married,,Own-child,Black,Male,0,0,40,United-States,1\n'
        'adult.data:000002,adult.data,2,30,,300,HS-grad,9,Never-married,Sales,Own-child,White,Female,0,0,40,United-States,0\n'
        'adult.test:000000,adult.test,0,40,Private,400,HS-grad,9,Never-married,Sales,Own-child,White,Male,100,0,40,United-States,1\n'
        'adult.test:000001,adult.test,1,50,Private,500,HS-grad,9,Never-married,Sales,Own-child,Other,Female,0,0,40,United-States,0\n'
        'adult.test:000002,adult.test,2,50,Private,600,HS-grad,9,Never-married,Sales,Own-child,Black,Female,0,0,40,United-States,0\n'
    ).encode('ascii')
    config_bytes = (ROOT / eda.CONFIG).read_bytes()
    inputs = {}
    for relative in eda.FROZEN_INPUTS:
        content = config_bytes if relative == eda.CONFIG else f'Synthetic {relative}\n'.encode()
        write_bytes(tmp_path, relative, content)
        inputs[relative] = fingerprint(content)
    write_bytes(tmp_path, 'src/eda.py', b'Synthetic EDA source fingerprint input\n')
    write_bytes(tmp_path, eda.TRAIN, train)
    assignment_hash = fingerprint(b'Synthetic partition assignment')['sha256']
    summary = {
        'algorithm_version': '2.1', 'status': 'frozen', 'assignment_sha256': assignment_hash,
        'integrity': dict.fromkeys(('record_coverage', 'profile_isolation', 'csv_roundtrip',
                                   'repeatability_after_shuffle'), True),
        'balance': {'passed': True, 'partitions': {'train': {'distinct_profiles': 4}}},
        'inputs': inputs, 'target_sizes': {'train': 6},
        'artefacts': {
            eda.TRAIN: fingerprint(train),
            'data/processed/validation.csv': fingerprint(b'absent validation'),
            'data/processed/protected_test.csv': fingerprint(b'absent protected test'),
        },
    }
    write_json(tmp_path / eda.SUMMARY, summary)
    monkeypatch.setattr(eda, 'APPROVED_SUMMARY_SHA256', fingerprint((tmp_path / eda.SUMMARY).read_bytes())['sha256'])
    monkeypatch.setattr(eda, 'APPROVED_ASSIGNMENT_SHA256', assignment_hash)
    monkeypatch.setattr(eda, 'EXPECTED_ROWS', 6)
    monkeypatch.setattr(eda, 'EXPECTED_PROFILES', 4)
    return tmp_path


@pytest.fixture
def analysis(frozen_root):
    frame, config, _ = eda.load_training(frozen_root)
    return eda.analyze_frame(frame, config)


def test_load_training(frozen_root):
    frame, config, inputs = eda.load_training(frozen_root)
    assert frame.shape == (6, 18)
    assert list(frame.columns) == [*data_loader.METADATA_COLUMNS, *config['schema']['columns']]
    assert data_loader.model_predictor_columns(config) == PREDICTORS
    assert frame['record_id'].tolist() == [f'adult.{source}:{i:06d}' for source in ('data', 'test') for i in range(3)]
    assert frame['source_row_number'].tolist() == [0, 1, 2, 0, 1, 2]
    assert frame['age'].dtype == 'int64'
    assert frame['workclass'].dtype == 'string'
    assert frame['income'].dtype == 'int8'
    assert frame['income'].tolist() == [0, 1, 0, 1, 0, 0]
    assert frame['workclass'].isna().tolist() == [True, True, True, False, False, False]
    assert inputs == {rel: fingerprint((frozen_root / rel).read_bytes())
                      for rel in (*eda.FROZEN_INPUTS, eda.TRAIN, eda.SUMMARY, 'src/eda.py')}


def test_modified_training_rejected_before_parsing(frozen_root, monkeypatch):
    path = frozen_root / eda.TRAIN
    path.write_bytes(path.read_bytes().replace(b',20,', b',21,', 1))
    monkeypatch.setattr(pd, 'read_csv', lambda *args, **kwargs: pytest.fail('CSV parsed before fingerprint check'))
    with pytest.raises(ValueError, match='Training CSV fingerprint mismatch'):
        eda.load_training(frozen_root)


@pytest.mark.parametrize(('old', 'new', 'message'), [
    (b',workclass,', b',invalid_field,', 'Training schema mismatch'),
    (b'United-States,1\n', b'United-States,2\n', 'Invalid binary target'),
    (b',Private,', b',Invented-domain,', 'workclass'),
    (b',20,', b',121,', 'age'),
    (b'adult.data:000000,', b'adult.data:000009,', 'record_id'),
])
def test_invalid_training_schema_with_matching_fingerprint(frozen_root, monkeypatch, old, new, message):
    path = frozen_root / eda.TRAIN
    path.write_bytes(path.read_bytes().replace(old, new, 1))
    renew_training_fingerprint(frozen_root, monkeypatch)
    with pytest.raises(ValueError, match=message):
        eda.load_training(frozen_root)


def test_missing_values(analysis):
    missing = analysis['missing_values']
    assert missing['records_with_missing'] == 3
    assert missing['records_with_missing_pct'] == 50
    assert missing['columns']['workclass'] == {'count': 3, 'pct': 50}
    assert missing['columns']['occupation'] == {'count': 2, 'pct': pytest.approx(100 / 3)}
    assert missing['columns']['age'] == {'count': 0, 'pct': 0}
    assert missing['patterns'] == {'<Complete>': 3, 'workclass': 1, 'workclass|occupation': 2}
    assert set(missing['by_sensitive_group']) == {'workclass', 'occupation'}
    workclass = missing['by_sensitive_group']['workclass']
    assert workclass['sex']['Male'] == {'records': 3, 'missing': 2, 'missing_pct': pytest.approx(200 / 3)}
    assert workclass['race']['Other'] == {'records': 1, 'missing': 0, 'missing_pct': 0}


def test_target_distribution(analysis):
    assert analysis['target_distribution'] == {
        'records': 6, 'negative': 4, 'positive': 2, 'positive_rate': pytest.approx(1 / 3),
        'low_support': True, 'negative_pct': pytest.approx(200 / 3),
        'positive_pct': pytest.approx(100 / 3), 'imbalance_ratio': 2,
    }


def test_demographic_subgroups(analysis):
    groups = analysis['sensitive_distributions']
    assert {attr: set(values) for attr, values in groups.items()} == {
        'sex': {'Female', 'Male'}, 'race': {'White', 'Black', 'Other'},
    }
    expected = {'Male': (3, 2), 'Female': (3, 0), 'White': (3, 1), 'Black': (2, 1), 'Other': (1, 0)}
    for values in groups.values():
        for name, stats in values.items():
            records, positive = expected[name]
            assert stats == {'records': records, 'positive': positive, 'negative': records - positive,
                             'representation_pct': pytest.approx(records * 100 / 6),
                             'positive_rate': pytest.approx(positive / records), 'low_support': True}


def test_signed_label_disparities(analysis):
    gaps = analysis['observed_label_disparities']
    assert gaps['sex'] == {
        'reference': 'Male', 'comparison': 'Female', 'reference_rate': pytest.approx(2 / 3),
        'comparison_rate': 0, 'signed_difference': pytest.approx(-2 / 3), 'ratio': 0,
        'ratio_status': 'defined', 'low_support': True,
    }
    assert gaps['race'] == {
        'reference': 'White', 'comparison': 'Black', 'reference_rate': pytest.approx(1 / 3),
        'comparison_rate': 0.5, 'signed_difference': pytest.approx(1 / 6), 'ratio': 1.5,
        'ratio_status': 'defined', 'low_support': True,
    }


@pytest.mark.parametrize(('positive', 'negative', 'low'), [(10, 20, False), (20, 10, False),
    (10, 19, True), (9, 21, True), (21, 9, True)])
def test_low_support_boundaries(positive, negative, low):
    assert eda.label_stats(pd.Series([1] * positive + [0] * negative))['low_support'] is low


def test_undefined_statistics_and_warnings(frozen_root, analysis):
    assert eda.label_stats(pd.Series([], dtype='int8'))['positive_rate'] is None
    assert {'type': 'low_support', 'attribute': 'race', 'group': 'Other'} in analysis['warnings']
    frame, config, _ = eda.load_training(frozen_root)
    frame = frame.loc[frame['race'].ne('Black')].copy()
    frame['income'] = 0
    report = eda.analyze_frame(frame, config)
    assert report['target_distribution']['imbalance_ratio'] is None
    gaps = report['observed_label_disparities']
    assert gaps['sex']['signed_difference'] == 0
    assert gaps['sex']['ratio'] is None
    assert gaps['sex']['ratio_status'] == 'zero_reference_rate'
    assert gaps['race']['signed_difference'] is None
    assert gaps['race']['ratio'] is None
    assert gaps['race']['ratio_status'] == 'absent_group'


def test_numerical_descriptions(analysis):
    stats = eda.numerical_stats(pd.Series([0, 2, 4, 6, 8, None]))
    assert stats == pytest.approx({
        'records': 6, 'valid': 5, 'missing': 1, 'zero_count': 1, 'zero_pct': 20,
        'mean': 4, 'median': 4, 'std': math.sqrt(10), 'min': 0, 'max': 8,
        'p01': 0.08, 'q1': 2, 'q3': 6, 'p99': 7.92, 'iqr': 4, 'skewness': 0,
        'lower_fence': -4, 'upper_fence': 12, 'outlier_count': 0, 'outlier_pct': 0,
        'iqr_status': 'defined',
    })
    assert eda.numerical_stats(pd.Series([0, 0, 0, 0, 20]))['outlier_count'] == 1
    assert eda.numerical_stats(pd.Series([0, 2, 3, 4, 7]))['outlier_count'] == 0  # 7 equals the upper fence.
    absent = eda.numerical_stats(pd.Series([float('nan')]))
    assert absent['iqr_status'] == 'no_values'
    assert absent['mean'] is None and absent['outlier_count'] is None
    gain = analysis['numerical_distributions']['capital-gain']
    assert gain['zero_count'] == 5 and gain['outlier_count'] == 1
    nonzero = gain['nonzero_summary']
    assert nonzero['mean'] == 100 and nonzero['std'] is None
    assert nonzero['iqr_status'] == 'degenerate_zero_iqr'


def test_categorical_descriptions(analysis):
    workclass = analysis['categorical_distributions']['workclass']
    assert workclass['observed_nonmissing_cardinality'] == 1
    assert workclass['missing_count'] == 3
    expected = {'records': 3, 'negative': 2, 'positive': 1, 'positive_rate': pytest.approx(1 / 3),
                'representation_pct': 50, 'low_support': True}
    assert workclass['categories'] == {'<Missing>': expected, 'Private': expected}
    assert {'type': 'low_category_support', 'feature': 'workclass', 'category': '<Missing>'} in analysis['warnings']


def test_point_biserial(analysis):
    result = eda.point_biserial(pd.Series([3, 2, 1, 0, None]), pd.Series([0, 0, 1, 1, 1]))
    assert result == {'method': 'point_biserial', 'effective_n': 4,
                      'value': pytest.approx(-2 / math.sqrt(5)), 'status': 'defined'}
    constant = eda.point_biserial(pd.Series([1, 1]), pd.Series([0, 1]))
    assert constant['value'] is None and constant['status'] == 'insufficient_variation'
    conditional = analysis['feature_target_associations']['age']['class_conditional']
    assert conditional['0']['mean'] == 37.5 and conditional['1']['mean'] == 30


def test_bias_corrected_cramers_v():
    # Table [[4, 1], [1, 4]] up to row order, Pearson chi-square 3.6.
    x = pd.Series(['Private'] * 5 + [None] * 5)
    y = pd.Series([0] * 4 + [1, 0] + [1] * 4)
    assert eda.cramers_v(x, y) == {
        'method': 'bias_corrected_cramers_v', 'effective_n': 10, 'value': pytest.approx(math.sqrt(0.28)),
        'status': 'defined', 'table_shape': [2, 2], 'expected_below_5': 4, 'cells': 4,
    }
    independent = eda.cramers_v(pd.Series(['Private'] * 2 + ['Federal-gov'] * 2), pd.Series([0, 1, 0, 1]))
    assert independent['value'] == 0 and independent['status'] == 'defined'
    degenerate = eda.cramers_v(pd.Series(['Private', 'Federal-gov']), pd.Series([0, 1]))
    assert degenerate['value'] is None and degenerate['status'] == 'degenerate_corrected_dimension'
    constant = eda.cramers_v(pd.Series(['Private'] * 2), pd.Series([0, 1]))
    assert constant['value'] is None and constant['status'] == 'insufficient_variation'


def test_correlation_ratio():
    # Complete observations have total sum of squares 20 and between-group sum 16.
    result = eda.correlation_ratio(pd.Series([0, 2, 4, 6, None]), pd.Series(['Male'] * 2 + ['Female'] * 3))
    assert result == {'method': 'correlation_ratio_eta', 'effective_n': 4,
                      'value': pytest.approx(math.sqrt(0.8)), 'status': 'defined'}
    constant = eda.correlation_ratio(pd.Series([1, 1]), pd.Series(['Male', 'Female']))
    assert constant['value'] is None and constant['status'] == 'insufficient_variation'


def test_predictor_profile_repetition(analysis):
    profiles = analysis['profile_repetition']
    assert {key: profiles[key] for key in (
        'records', 'distinct_profiles', 'singleton_profiles', 'repeated_profiles', 'excess_repetitions',
        'records_in_repeated_profiles', 'max_group_size', 'conflicting_label_groups',
        'records_in_conflicting_groups',
    )} == dict(zip(('records', 'distinct_profiles', 'singleton_profiles', 'repeated_profiles',
                   'excess_repetitions', 'records_in_repeated_profiles', 'max_group_size',
                   'conflicting_label_groups', 'records_in_conflicting_groups'), (6, 4, 2, 2, 2, 4, 2, 1, 2)))
    assert profiles['profile_diversity_pct'] == pytest.approx(200 / 3)
    assert profiles['bands']['2'] == {'groups': 2, 'records': 4, 'group_pct': 50, 'record_pct': pytest.approx(200 / 3)}


def test_profile_band_boundaries():
    sizes = [1, 2, 3, 5, 6, 10, 11]
    frame = pd.DataFrame([(20 + i, 0) for i, count in enumerate(sizes) for _ in range(count)],
                         columns=['age', 'income'])
    bands = eda.profile_report(frame, ['age'])['bands']
    assert {name: (band['groups'], band['records']) for name, band in bands.items()} == {
        '1': (1, 1), '2': (1, 2), '3-5': (2, 8), '6-10': (2, 16), '11+': (1, 11),
    }


def test_analysis_preserves_input_frame(frozen_root):
    frame, config, _ = eda.load_training(frozen_root)
    frame.index = pd.Index([11, 8, 20, 1, 7, 3], name='original_order')
    before = frame.copy(deep=True)
    first = eda.analyze_frame(frame, config)
    assert eda.analyze_frame(frame, config) == first
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


@pytest.mark.parametrize('nonfinite', [float('nan'), float('inf'), -float('inf')])
def test_report_writer_rejects_nonfinite(tmp_path, nonfinite):
    with pytest.raises(ValueError, match='Out of range float'):
        eda.write_report(tmp_path / 'invalid.json', {'statistic': nonfinite})


def test_report_count_reconciliation(analysis):
    analysis['profile_repetition']['bands']['2']['records'] += 1
    with pytest.raises(ValueError, match='Profile bands do not reconcile'):
        eda.validate_report_counts(analysis)


@pytest.mark.parametrize(('path', 'message'), [
    (('target_distribution', 'positive'), 'Target counts do not reconcile'),
    (('missing_values', 'patterns', '<Complete>'), 'Missing pattern counts do not reconcile'),
    (('profile_repetition', 'excess_repetitions'), 'Profile counts do not reconcile'),
    (('profile_repetition', 'singleton_profiles'), 'Profile counts do not reconcile'),
    (('categorical_distributions', 'workclass', 'categories', 'Private', 'positive'),
     'Category counts do not reconcile'),
], ids=['target', 'missing-patterns', 'profile-total', 'profile-breakdown', 'category'])
def test_corrupted_report_counts_rejected(analysis, path, message):
    section = analysis
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] += 1
    with pytest.raises(ValueError, match=message):
        eda.validate_report_counts(analysis)


def test_report_serialization_utf8_and_lf(tmp_path):
    path = tmp_path / 'encoded.json'
    payload = {'label': 'Cramér’s V', 'statistic': None}
    eda.write_report(path, payload)
    data = path.read_bytes()
    assert payload['label'].encode('utf-8') in data
    assert data.endswith(b'\n') and data.count(b'\n') > 1
    assert b'\r' not in data
    assert json.loads(data.decode('utf-8'), parse_constant=reject_json_constant) == payload


def forbidden_loader(*args, **kwargs):
    pytest.fail('EDA called a prohibited loader')


def reject_json_constant(value):
    pytest.fail(f'Nonstandard JSON constant: {value}')


def test_training_only_end_to_end(frozen_root, monkeypatch):
    train_path = frozen_root / eda.TRAIN
    train_bytes = train_path.read_bytes()
    assert not (frozen_root / 'data/raw').exists()
    assert list(train_path.parent.iterdir()) == [train_path]
    opens = []
    original_open = Path.open
    original_read_csv = pd.read_csv
    original_generate_figures = eda.generate_figures
    rendered_frames = []

    def check_rendering_preserves_frame(frame, report, storage):
        before = frame.copy(deep=True)
        original_generate_figures(frame, report, storage)
        pd.testing.assert_frame_equal(frame, before, check_exact=True, check_dtype=True, check_like=False)
        rendered_frames.append(frame.shape)

    def tracked_open(path, mode='r', *args, **kwargs):
        if 'data' in path.parts and ('raw' in path.parts or 'processed' in path.parts):
            assert path == train_path and mode == 'rb', f'Unexpected dataset access: {path}'
            opens.append(path)
        return original_open(path, mode, *args, **kwargs)

    def tracked_read_csv(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO) and source.getvalue() == train_bytes
        return original_read_csv(source, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', tracked_open)
    monkeypatch.setattr(pd, 'read_csv', tracked_read_csv)
    monkeypatch.setattr(eda, 'generate_figures', check_rendering_preserves_frame)
    for function in ('prepare_dataset', 'read_raw_file', 'verify_raw_integrity'):
        monkeypatch.setattr(data_loader, function, forbidden_loader)
    monkeypatch.setattr(split_persistence, 'read_partition', forbidden_loader)
    monkeypatch.setattr(split_persistence, 'verify', forbidden_loader)
    monkeypatch.setattr(split_persistence_v21, 'verify', forbidden_loader)

    existing = plt.figure()
    before = set(plt.get_fignums())
    try:
        published = eda.run_analysis(frozen_root)
        assert set(plt.get_fignums()) == before
        assert plt.figure(existing.number) is existing
    finally:
        plt.close(existing)

    assert eda.verify_outputs(frozen_root) == published
    assert rendered_frames == [(6, 18)]
    assert opens == [train_path] * 4
    assert not list(frozen_root.glob('eda_stage_*'))
    report_path = frozen_root / eda.REPORT
    original = report_path.read_bytes()
    decoded = json.loads(original, parse_constant=reject_json_constant)
    assert decoded == published
    assert decoded['metadata']['partition'] == 'train'
    assert decoded['metadata']['algorithm_version'] == '2.1'
    assert decoded['dataset_structure']['records'] == 6
    assert decoded['dataset_structure']['columns'] == 18
    assert decoded['feature_target_associations']['capital-loss']['value'] is None

    sizes = [(1350, 750), (900, 600), (1800, 750), (1800, 750), (1500, 1050),
             (1950, 1800), (1500, 1050), (1200, 750), (1050, 1050), (1200, 750)]
    assert len(decoded['figure_manifest']) == len(eda.FIGURES) == len(sizes) == 10
    for relative, size in zip(eda.FIGURES, sizes):
        path = frozen_root / relative
        with Image.open(path) as image:
            assert image.format == 'PNG' and image.size == size
            image.load()
        assert decoded['figure_manifest'][relative] == fingerprint(path.read_bytes())

    # Reuse a single genuine publication for standalone output modifications.
    relative = eda.FIGURES[0]
    figure = frozen_root / relative
    png = figure.read_bytes()
    try:
        figure.unlink()
        with pytest.raises(FileNotFoundError) as failure:
            eda.verify_outputs(frozen_root)
        assert Path(failure.value.filename) == figure
        figure.write_bytes(png + b'changed')
        with pytest.raises(ValueError, match='EDA figure fingerprint mismatch'):
            eda.verify_outputs(frozen_root)
    finally:
        figure.write_bytes(png)

    try:
        for change, message in [('hash', 'figure fingerprint'), ('size', 'figure fingerprint'),
                                ('path', 'figure fingerprint'), ('statistics', 'report statistics')]:
            tampered = json.loads(original)
            manifest = tampered['figure_manifest']
            if change == 'hash':
                manifest[relative]['sha256'] = '0' * 64
            elif change == 'size':
                manifest[relative]['bytes'] += 1
            elif change == 'path':
                manifest['outputs/figures/renamed.png'] = manifest.pop(relative)
            else:
                tampered['target_distribution']['positive_rate'] = 0.5
            write_json(report_path, tampered)
            with pytest.raises(ValueError, match=message):
                eda.verify_outputs(frozen_root)
    finally:
        report_path.write_bytes(original)

    # Match the manifest to the invalid bytes so the verifier reaches the signature check.
    invalid_png = b'not a PNG image'
    tampered = json.loads(original)
    tampered['figure_manifest'][relative] = fingerprint(invalid_png)
    try:
        figure.write_bytes(invalid_png)
        write_json(report_path, tampered)
        with pytest.raises(ValueError, match='Invalid PNG header') as failure:
            eda.verify_outputs(frozen_root)
        assert str(failure.value) == f'Invalid PNG header: {relative}'
    finally:
        figure.write_bytes(png)
        report_path.write_bytes(original)
    assert eda.verify_outputs(frozen_root) == published


@pytest.mark.parametrize('failure_site', ['plotting', 'savefig'])
def test_figures_closed_after_failure(frozen_root, monkeypatch, failure_site):
    frame, config, inputs = eda.load_training(frozen_root)
    report = eda.build_report(frame, config, inputs)

    def fail(*args, **kwargs):
        assert set(plt.get_fignums()) - before
        raise RuntimeError('injected rendering failure')

    if failure_site == 'plotting':
        monkeypatch.setattr(eda, '_bars', fail)
    else:
        monkeypatch.setattr(Figure, 'savefig', fail)
    existing = plt.figure()
    before = set(plt.get_fignums())
    try:
        with pytest.raises(RuntimeError, match='injected rendering failure'):
            eda.generate_figures(frame, report, frozen_root / 'stage')
        assert set(plt.get_fignums()) == before
        assert plt.figure(existing.number) is existing
    finally:
        plt.close(existing)


@pytest.mark.parametrize('relative', [eda.REPORT, eda.FIGURES[-1]])
def test_existing_output_rejected(frozen_root, relative):
    write_bytes(frozen_root, relative, b'pre-existing output')
    with pytest.raises(FileExistsError, match='EDA output already exists'):
        eda.run_analysis(frozen_root)
    assert [rel for rel in eda.OUTPUTS if (frozen_root / rel).exists()] == [relative]
    assert (frozen_root / relative).read_bytes() == b'pre-existing output'
    assert not list(frozen_root.glob('eda_stage_*'))


def test_report_exclusive_creation(tmp_path):
    path = tmp_path / 'report.json'
    eda.write_report(path, {'statistic': None})
    original = path.read_bytes()
    assert json.loads(original) == {'statistic': None}
    with pytest.raises(FileExistsError):
        eda.write_report(path, {'statistic': 1})
    assert path.read_bytes() == original


def test_exclusive_publication_rolls_back_on_copy_failure(frozen_root, monkeypatch):
    original_open = Path.open
    original_copy = eda.shutil.copyfileobj
    modes = []
    sentinel = frozen_root / 'outputs/figures/keep.txt'
    write_bytes(frozen_root, 'outputs/figures/keep.txt', b'preserve this file')

    def record_mode(path, mode='r', *args, **kwargs):
        if path in (frozen_root / relative for relative in eda.OUTPUTS) and mode[0] in 'xwa':
            modes.append((path, mode))
        return original_open(path, mode, *args, **kwargs)

    def fail_second_copy(source, destination, *args, **kwargs):
        if Path(destination.name) == frozen_root / eda.FIGURES[1]:
            assert (frozen_root / eda.FIGURES[0]).stat().st_size > 0
            destination.write(b'partial output')
            raise OSError('injected copy failure')
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', record_mode)
    monkeypatch.setattr(eda.shutil, 'copyfileobj', fail_second_copy)
    with pytest.raises(OSError, match='injected copy failure'):
        eda.run_analysis(frozen_root)
    assert modes == [(frozen_root / rel, 'xb') for rel in eda.FIGURES[:2]]
    assert not any((frozen_root / rel).exists() for rel in eda.OUTPUTS)
    assert sentinel.read_bytes() == b'preserve this file'
    assert not list(frozen_root.glob('eda_stage_*'))


@pytest.mark.parametrize('failure_site', ['destination_conflict', 'final_verification'])
def test_publication_rolls_back_after_staging(frozen_root, monkeypatch, failure_site):
    verify = eda.verify_outputs
    original_open = Path.open
    conflict = frozen_root / eda.FIGURES[1]
    first_figure = frozen_root / eda.FIGURES[0]
    preserved = {
        frozen_root / 'outputs/figures/existing.txt': b'pre-existing evidence',
    }
    for path, data in preserved.items():
        write_bytes(frozen_root, path.relative_to(frozen_root), data)
    verification_calls = []

    def observe_publication(path, mode='r', *args, **kwargs):
        if path == conflict and mode == 'xb' and conflict.exists():
            assert first_figure.stat().st_size > 0
        return original_open(path, mode, *args, **kwargs)

    def verify_with_injection(root, storage=None):
        if storage is not None:
            report = verify(root, storage)
            assert not any((root / relative).exists() for relative in eda.OUTPUTS)
            verification_calls.append('staged')
            if failure_site == 'destination_conflict':
                with conflict.open('xb') as output:
                    output.write(b'output created after preflight')
                preserved[conflict] = b'output created after preflight'
            return report

        assert all((root / relative).is_file() for relative in eda.OUTPUTS)
        verification_calls.append('published')
        first_figure.write_bytes(first_figure.read_bytes() + b'changed before final verification')
        return verify(root)

    monkeypatch.setattr(eda, 'verify_outputs', verify_with_injection)
    monkeypatch.setattr(Path, 'open', observe_publication)
    if failure_site == 'destination_conflict':
        with pytest.raises(FileExistsError) as failure:
            eda.run_analysis(frozen_root)
        assert Path(failure.value.filename) == conflict
        assert verification_calls == ['staged']
    else:
        with pytest.raises(ValueError, match='EDA figure fingerprint mismatch'):
            eda.run_analysis(frozen_root)
        assert verification_calls == ['staged', 'published']

    remaining_outputs = {root_path for rel in eda.OUTPUTS
                         if (root_path := frozen_root / rel).exists()}
    assert remaining_outputs == ({conflict} if failure_site == 'destination_conflict' else set())
    assert {path: path.read_bytes() for path in preserved} == preserved
    assert not list(frozen_root.glob('eda_stage_*'))
