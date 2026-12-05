"""Synthetic validation-only inference, reporting and publication tests."""
import copy
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import baseline_model as model, baseline_runner as baseline, data_loader, eda, fairness
from src import fairness_runner as runner, preprocessing as pp, preprocessing_runner as prep
from test_baseline_runner import root, synthetic_root, fingerprint, write


def forbidden(*args, **kwargs):
    pytest.fail('Unexpected fitting, data access or publication')


@pytest.fixture
def prepared(root, monkeypatch):
    baseline.run_baseline(root, synthetic=True)
    monkeypatch.setattr(runner, 'SUMMARY_ID', fingerprint((root / eda.SUMMARY).read_bytes()))
    monkeypatch.setattr(runner, 'VALIDATION_ID', fingerprint((root / baseline.VALIDATION).read_bytes()))
    monkeypatch.setattr(runner, 'BASELINE_IDS', {
        path: fingerprint((root / path).read_bytes()) for path in runner.BASELINE_IDS
    })
    return root


def clean(root):
    assert not any((root / p).exists() for p in runner.OUTPUTS)
    assert not list(root.glob('fairness_stage_*'))


def test_end_to_end_validation_only_no_fit(prepared, monkeypatch):
    path = prepared / baseline.VALIDATION
    expected = path.read_bytes()
    reads = []
    original_open, parse = Path.open, pd.read_csv
    (prepared / eda.TRAIN).unlink()
    assert list(path.parent.iterdir()) == [path]
    assert not (prepared / 'data/raw').exists()

    def guarded_open(target, mode='r', *args, **kwargs):
        if 'data' in target.parts and {'processed', 'raw'}.intersection(target.parts):
            assert target == path and mode == 'rb'
            reads.append(target)
        return original_open(target, mode, *args, **kwargs)

    def guarded_parse(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO) and source.getvalue() == expected
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(pd, 'read_csv', guarded_parse)
    for module, names in ((LogisticRegression, ('fit',)), (ColumnTransformer, ('fit', 'fit_transform')),
                          (Pipeline, ('fit', 'fit_transform')), (pp, ('fit_preprocessor',)),
                          (eda, ('load_training',)), (baseline, ('load_validation',)),
                          (data_loader, ('prepare_dataset', 'read_raw_file', 'verify_raw_integrity'))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)

    result = runner.run_fairness(prepared, synthetic=True)
    report = result['report']
    assert reads == [path]
    assert report['metadata']['execution_phase'] == 'F01'
    assert report['metadata']['execution_mode'] == 'synthetic'
    assert report['prediction_contract']['feature_count'] == 13
    rec = report['baseline_reconciliation']
    assert rec['observed']['observations'] == 2 and rec['observed']['actual_counts'] == {'0': 1, '1': 1}
    assert rec['inherited_disjointness'] == {'newly_measured': False, 'record_id_overlap': 0,
                                             'profile_overlap': 0, 'source': baseline.REPORT}
    assert report['input_fingerprints']['record_access_scope'] == [baseline.VALIDATION]
    for scheme in report['group_metrics'].values():
        assert sum(g['counts']['total'] for g in scheme['groups']) == 2
        assert all(scheme['reconciliation'].values())
    assert set(result['published']) == set(runner.OUTPUTS)
    for p in runner.OUTPUTS:
        assert result['published'][p] == fingerprint((prepared / p).read_bytes())
    for path in runner.FIGURES:
        with Image.open(prepared / path) as image:
            assert image.format == 'PNG' and min(image.size) > 0
            image.load()
        entry = report['figures'][path]
        assert {k: entry[k] for k in ('bytes', 'sha256')} == result['published'][path]
    raw = (prepared / runner.REPORT).read_bytes()
    assert b'\r' not in raw and raw.endswith(b'\n') and runner._strict_json(raw) == report
    assert report['verification']['runtime_warnings'] == []
    assert not list(prepared.glob('fairness_stage_*'))
    assert not runner.plt.get_fignums()


@pytest.mark.parametrize('relative', [eda.SUMMARY, baseline.REPORT, prep.REPORT, baseline.VALIDATION,
                                      baseline.ARTEFACT, prep.ARTEFACT])
def test_tampering_rejected_before_parse_or_deserialization(prepared, monkeypatch, relative):
    path = prepared / relative
    path.write_bytes(path.read_bytes() + b'\n')
    monkeypatch.setattr(model, 'load_trusted_model', forbidden)
    monkeypatch.setattr(pp, 'load_trusted_preprocessor', forbidden)
    if relative not in (baseline.ARTEFACT, prep.ARTEFACT):
        monkeypatch.setattr(pd, 'read_csv', forbidden)
    with pytest.raises(ValueError, match='Fingerprint mismatch'):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


def rewrite_reference(root, monkeypatch, data):
    split_path = root / eda.SUMMARY
    split = runner._strict_json(split_path.read_bytes())
    split['artefacts'][baseline.VALIDATION] = fingerprint(data)
    write(root, baseline.VALIDATION, data)
    write(root, eda.SUMMARY, json.dumps(split).encode())
    summary = fingerprint(split_path.read_bytes())
    monkeypatch.setattr(runner, 'SUMMARY_ID', summary)
    monkeypatch.setattr(runner, 'VALIDATION_ID', fingerprint(data))
    br = runner._strict_json((root / baseline.REPORT).read_bytes())
    pr = runner._strict_json((root / prep.REPORT).read_bytes())
    br['input_fingerprints']['files'].update({eda.SUMMARY: summary, baseline.VALIDATION: fingerprint(data)})
    br['input_fingerprints']['declared_references'].update(split_summary_sha256=summary['sha256'],
                                                         validation=fingerprint(data))
    pr['input_fingerprints'][eda.SUMMARY] = summary
    for path, report in ((prep.REPORT, pr), (baseline.REPORT, br)):
        encoded = json.dumps(report).encode()
        write(root, path, encoded)
        monkeypatch.setitem(runner.BASELINE_IDS, path, fingerprint(encoded))


@pytest.mark.parametrize(('kind', 'reason'), [
    ('schema', 'schema mismatch'), ('target', 'binary target'), ('record_id', 'record_id'),
    ('profiles', 'profile reconciliation'),
])
def test_verified_but_invalid_validation_rejected(prepared, monkeypatch, kind, reason):
    validation = (prepared / baseline.VALIDATION).read_bytes()
    if kind == 'schema':
        validation = validation.replace(b',fnlwgt,', b',weight,', 1)
    elif kind == 'target':
        validation = validation.replace(b'United-States,0\n', b'United-States,256\n', 1)
    elif kind == 'record_id':
        validation = validation.replace(b'adult.test:000001', b'adult.test:000000', 1)
    else:
        validation = validation.replace(b',75,State-gov,', b',70,State-gov,', 1)
    rewrite_reference(prepared, monkeypatch, validation)
    with pytest.raises(ValueError, match=reason):
        runner.load_validation(prepared, synthetic=True)
    clean(prepared)


def test_declaration_disagreement_rejected_before_records(prepared, monkeypatch):
    monkeypatch.setattr(runner, 'VALIDATION_ID', {'bytes': 1, 'sha256': '0' * 64})
    monkeypatch.setattr(pd, 'read_csv', forbidden)
    with pytest.raises(ValueError, match='validation declaration'):
        runner.load_validation(prepared, synthetic=True)


@pytest.mark.parametrize('head', [None, '0' * 40])
def test_production_checkout_rejected_before_record_access(prepared, monkeypatch, head):
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': head, 'head_verified': True})
    monkeypatch.setattr(runner, 'load_validation', forbidden)
    with pytest.raises(ValueError, match='checkout mismatch'):
        runner.run_fairness(prepared)
    clean(prepared)


@pytest.mark.parametrize(('head', 'inherited', 'expected'), [
    (runner.CHECKPOINT, False, True), ('1' * 40, True, False),
])
def test_stage_specific_checkpoint_truthful(head, inherited, expected, monkeypatch):
    monkeypatch.setattr(prep, '_git_identity', lambda: {'source_checkout_head': head, 'head_verified': inherited})
    assert runner._checkout() == {'accepted_checkpoint': runner.CHECKPOINT,
                                   'source_checkout_head': head, 'head_verified': expected}


@pytest.mark.parametrize(('kind', 'reason'), [('counts', 'counts'), ('metric', 'accuracy')])
def test_predictive_gate_precedes_fairness(prepared, monkeypatch, kind, reason):
    evaluate = model.evaluate

    def altered(*args):
        result = evaluate(*args)
        if kind == 'counts':
            result['predicted_counts']['1'] += 1
        else:
            result['metrics']['accuracy']['value'] += 0.01
        return result

    monkeypatch.setattr(model, 'evaluate', altered)
    monkeypatch.setattr(fairness, 'assess', forbidden)
    with pytest.raises(ValueError, match=f'Predictive baseline reproduction failed.*{reason}'):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


def test_defined_fairlearn_disagreement_blocks_publication(prepared, monkeypatch):
    monkeypatch.setattr(fairness.fl, 'demographic_parity_difference', lambda *a, **kw: 2.0)
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises(ValueError, match='Fairlearn defined-metric mismatch'):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


@pytest.mark.parametrize(('mutation', 'message'), [
    ('rows', 'row alignment'), ('target', 'income'), ('sensitive', 'sex'), ('provenance', 'source_file'),
])
def test_reordered_rows_or_mutated_audit_fields_block_publication(prepared, monkeypatch, mutation, message):
    transform = pp.transform_preprocessor

    def altered(fitted, frame):
        matrix = transform(fitted, frame)
        if mutation == 'rows':
            return matrix[::-1]
        field = {'target': 'income', 'sensitive': 'sex', 'provenance': 'source_file'}[mutation]
        frame[field] = 0 if mutation == 'target' else 'mutated'
        return matrix

    monkeypatch.setattr(pp, 'transform_preprocessor', altered)
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises((ValueError, AssertionError), match=message):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


@pytest.mark.parametrize(('which', 'message'), [('classifier', 'Classifier learned-state mismatch'),
                                               ('preprocessor', 'Preprocessor feature or learned-state mismatch'),
                                               ('during_prediction', 'Fitted state changed')])
def test_fitted_state_identity_and_immutability(prepared, monkeypatch, which, message):
    if which == 'classifier':
        load = model.load_trusted_model

        def altered(*args):
            fitted = load(*args)
            fitted.coef_[0, 0] += 1
            return fitted

        monkeypatch.setattr(model, 'load_trusted_model', altered)
    elif which == 'preprocessor':
        load = pp.load_trusted_preprocessor

        def altered(*args):
            fitted = load(*args)
            fitted.named_transformers_['numerical']['scaler'].mean_[0] += 1
            return fitted

        monkeypatch.setattr(pp, 'load_trusted_preprocessor', altered)
    else:
        predict = model.predict

        def altered(fitted, matrix):
            result = predict(fitted, matrix)
            fitted.coef_[0, 0] += 1
            return result

        monkeypatch.setattr(model, 'predict', altered)
    with pytest.raises(ValueError, match=message):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


def test_semantic_report_rejects_finite_arithmetic_and_false_evidence(prepared):
    valid = runner.run_fairness(prepared, synthetic=True)['report']
    paths = [
        (('group_metrics', 'sex', 'groups', 0, 'counts', 'total'), 999, 'group support'),
        (('group_metrics', 'sex', 'groups', 0, 'support', 'low_support'), False, 'group support'),
        (('group_metrics', 'sex', 'groups', 0, 'rates', 'fpr', 'status'), 'defined', 'undefined semantics'),
        (('pairwise_fairness', 'sex', 0, 'metrics', 'spd', 'value'), .123, 'directional fairness'),
        (('multigroup_fairness', 'race', 'metrics', 'demographic_parity_difference', 'value'), .123, 'multigroup fairness'),
        (('verification', 'no_refit'), False, 'verification flag'),
        (('figures', runner.FIGURES[0], 'bytes'), 1, 'fingerprint mismatch'),
        (('baseline_reconciliation', 'reference', 'metrics', 'accuracy', 'value'), .123,
         'baseline or prediction contract mismatch'),
    ]
    for keys, value, reason in paths:
        invalid = copy.deepcopy(valid)
        section = invalid
        for key in keys[:-1]:
            section = section[key]
        section[keys[-1]] = value
        with pytest.raises(ValueError, match=reason):
            runner._validate_report(prepared, invalid)


@pytest.mark.parametrize(('payload', 'reason'), [
    (b'{"a":{"b":1,"b":2}}', 'Duplicate JSON key'),
    (b'{"a":NaN}', 'Invalid JSON constant'), (b'{"a":Infinity}', 'Invalid JSON constant'),
    (b'{"a":1e999}', 'Invalid JSON constant'),
])
def test_strict_json(payload, reason):
    with pytest.raises(ValueError, match=reason):
        runner._strict_json(payload)


def test_existing_destination_preserved_before_load(prepared, monkeypatch):
    write(prepared, runner.FIGURES[-1], b'owner output')
    monkeypatch.setattr(runner, 'load_validation', forbidden)
    with pytest.raises(FileExistsError):
        runner.run_fairness(prepared, synthetic=True)
    assert (prepared / runner.FIGURES[-1]).read_bytes() == b'owner output'


@pytest.mark.parametrize('case', ['collision', 'partial_write', 'fingerprint'])
def test_publication_rolls_back_only_owned_files(tmp_path, monkeypatch, case):
    stage, root = tmp_path / 'stage', tmp_path / 'final'
    payload = b'Verified synthetic staged bytes'
    for path in runner.OUTPUTS:
        write(stage, path, payload)
    write(root, 'outputs/metrics/keep.txt', b'owner file')
    copier = runner.shutil.copyfileobj
    report = root / runner.REPORT

    def altered(source, destination):
        if Path(destination.name) == root / runner.FIGURES[0] and case == 'collision':
            copier(source, destination)
            write(root, runner.REPORT, b'colliding owner file')
        elif Path(destination.name) == report:
            destination.write(b'partial bytes')
            if case == 'partial_write':
                raise OSError('injected write failure')
        else:
            copier(source, destination)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', altered)
    error = {'collision': FileExistsError, 'partial_write': OSError, 'fingerprint': ValueError}[case]
    with pytest.raises(error):
        runner._publish(root, stage, dict.fromkeys(runner.OUTPUTS, fingerprint(payload)))
    assert not any((root / p).exists() for p in runner.FIGURES)
    assert (root / 'outputs/metrics/keep.txt').read_bytes() == b'owner file'
    if case == 'collision':
        assert report.read_bytes() == b'colliding owner file'
    else:
        assert not report.exists()


def test_caught_publication_failure_cleans_real_staging(prepared, monkeypatch):
    copier = runner.shutil.copyfileobj

    def fail_report(source, destination):
        if Path(destination.name) == prepared / runner.REPORT:
            destination.write(b'partial bytes')
            raise OSError('injected write failure')
        return copier(source, destination)

    monkeypatch.setattr(runner.shutil, 'copyfileobj', fail_report)
    with pytest.raises(OSError, match='injected write failure'):
        runner.run_fairness(prepared, synthetic=True)
    clean(prepared)


def test_rendering_failure_closes_figure_and_cleans_stage(prepared, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError('injected rendering failure')

    monkeypatch.setattr(runner.plt.Figure, 'savefig', fail)
    monkeypatch.setattr(runner, '_publish', forbidden)
    with pytest.raises(OSError, match='injected rendering failure'):
        runner.run_fairness(prepared, synthetic=True)
    assert not runner.plt.get_fignums()
    clean(prepared)
