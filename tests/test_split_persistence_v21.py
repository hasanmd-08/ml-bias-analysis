"""Regression tests for V2.1 persistence; all writes are confined to tmp_path."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import assign_record_identifiers, load_config
from src import split_persistence_v21 as p


@pytest.fixture
def inputs(tmp_path):
    config = load_config()
    root = tmp_path / 'repository'
    # Synthetic input fingerprints only; no real project files are modified.
    for rel in (config['paths']['config'], config['paths']['data_manifest'],
                'src/data_loader.py', 'src/splitter.py', 'src/split_persistence.py',
                'src/splitter_v21.py', 'src/split_persistence_v21.py'):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic fingerprint fixture\n', encoding='utf-8')
    rows = []
    for i in range(600):
        for y in (0, 1):
            rows.append({'age': 20+i%40, 'workclass': None if i%7==0 else 'Private',
                         'fnlwgt': 10000+2*i+y, 'education': 'Bachelors',
                         'education-num': 13, 'marital-status': 'Never-married',
                         'occupation': 'Sales', 'relationship': 'Not-in-family',
                         'race': ['White','Black','Other'][i%3],
                         'sex': ['Female','Male'][i%2], 'capital-gain': i*100,
                         'capital-loss': 0, 'hours-per-week': 40,
                         'native-country': 'United-States', 'income': y})
    raw = pd.DataFrame(rows)
    frame = pd.concat([assign_record_identifiers(raw.iloc[:800], 'adult.data'),
                       assign_record_identifiers(raw.iloc[800:], 'adult.test')], ignore_index=True)
    frame['workclass'] = frame['workclass'].astype('string')
    return root, tmp_path/'candidate', frame, config


@pytest.fixture
def frozen(inputs):
    p.persist(*inputs)
    return inputs


def test_roundtrip_and_eight_criteria(frozen):
    root, storage, frame, config = frozen
    summary = p.verify(*frozen)
    assert summary['algorithm_version'] == '2.1'
    assert summary['balance']['passed']
    assert set(summary['balance']['tolerances_pp']) == set(p.TOLERANCES)
    assert sum(v['distinct_profiles'] for v in summary['balance']['partitions'].values()) == 600
    assert summary['integrity']['repeatability_after_shuffle'] is True
    assert all(summary['integrity'].values())
    for name, rel in p.CSV_PATHS.items():
        restored = p.base.read_partition(storage/rel, frame)
        assert len(restored) == summary['target_sizes'][name]
        assert restored.workclass.isna().any()
    assert not (root/p.SUMMARY).exists()


def test_existing_candidate_is_not_overwritten(frozen):
    _, storage, _, _ = frozen
    before = {x: (storage/x).read_bytes() for x in (*p.PATHS, p.SUMMARY)}
    with pytest.raises(FileExistsError):
        p.persist(*frozen)
    assert before == {x: (storage/x).read_bytes() for x in before}


@pytest.mark.parametrize('rel', [*p.CSV_PATHS.values(), p.INDICES])
def test_modified_artefact_rejected(frozen, rel):
    path = frozen[1]/rel
    with path.open('ab') as f:
        f.write(b'\n')
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        p.verify(*frozen)


def test_changed_input_rejected(frozen):
    (frozen[0]/'src/splitter_v21.py').write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='inputs changed'):
        p.verify(*frozen)


def test_assignment_fingerprint_rejected(frozen):
    path = frozen[1]/p.SUMMARY
    summary = json.loads(path.read_text(encoding='utf-8'))
    summary['assignment_sha256'] = '0'*64
    p.base.dump(path, summary)
    with pytest.raises(ValueError, match='assignment mismatch'):
        p.verify(*frozen)


def test_changed_balance_metadata_rejected(frozen):
    path = frozen[1]/p.SUMMARY
    summary = json.loads(path.read_text(encoding='utf-8'))
    summary['balance']['partitions']['train']['distinct_profiles'] += 1
    p.base.dump(path, summary)
    with pytest.raises(ValueError, match='balance mismatch'):
        p.verify(*frozen)


def test_failed_balance_does_not_publish(inputs, monkeypatch):
    original = p.balance_report
    def reject(*args):
        result = original(*args)
        result['passed'] = False
        result['failures'].append('synthetic rejection')
        return result
    monkeypatch.setattr(p, 'balance_report', reject)
    with pytest.raises(ValueError, match='Balance acceptance failed'):
        p.persist(*inputs)
    assert not inputs[1].exists()


def test_failed_staging_verification_does_not_publish(inputs, monkeypatch):
    def reject(*args):
        raise RuntimeError('synthetic staging failure')
    monkeypatch.setattr(p, 'verify', reject)
    with pytest.raises(RuntimeError, match='synthetic staging failure'):
        p.persist(*inputs)
    assert not inputs[1].exists()
    assert not list(inputs[1].parent.glob('v21_staging_*'))
