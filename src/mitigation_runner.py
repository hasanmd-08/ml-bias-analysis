"""Fit and publish a training-reweighed baseline configuration on frozen partitions."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from . import baseline_model as model, baseline_runner as baseline, eda, mitigation
from . import fairness_runner as fairness, preprocessing_runner as prep
from .data_loader import resolve_root

CHECKPOINT = '9ad57807d2355fb29c167b8c36418113d326f927'
ARTEFACT = 'artifacts/models/mitigated_logistic_regression.joblib'
REPORT = 'outputs/metrics/mitigation_summary.json'
OUTPUTS = (ARTEFACT, REPORT)
FAIRNESS_ID = {'bytes': 109979, 'sha256': '4ea5546b5b0e085b8e2ae35f5b63a6fa842a8331c435bf7ab4414614c41beb60'}
CONFIG_ID = {'bytes': 7145, 'sha256': 'fdd02a2c6d7fee92b51e192cc78bbd14847746341b2cc0ec97d8be4fd9f99e86'}
WEIGHTING = {
    'method': 'Kamiran–Calders reweighing', 'formula': 'N_a * N_y / (N * N_ay)',
    'sensitive_attribute': 'sex', 'groups': list(mitigation.GROUPS), 'target': 'income',
    'positive_class': 1, 'negative_class': 0, 'fit_partition': 'train',
    'weighted_count_atol': mitigation.COUNT_ATOL, 'rate_atol': mitigation.RATE_ATOL, 'relative_tolerance': 0,
}
FLAGS = ('input_integrity', 'weight_arithmetic', 'weight_alignment', 'preprocessing_reused',
         'preprocessor_state_preserved', 'no_preprocessor_refit', 'partition_disjoint',
         'validation_loaded_after_fit', 'fitted_contract', 'unweighted_evaluation', 'aggregate_only')
RELOAD_FLAGS = ('fitted_state_exact', 'training_predictions_exact', 'validation_predictions_exact')


def _authenticate(root, synthetic):
    reference, preprocessing, config, config_id, _ = fairness._authenticate(root, synthetic)
    training_inputs = preprocessing['input_fingerprints']
    validation = baseline._validation_contract(root, training_inputs)
    if not synthetic:
        eda.require(config_id == CONFIG_ID and training_inputs[eda.TRAIN] == {
            'bytes': 4335954, 'sha256': prep.TRAIN_SHA256
        } and validation == baseline.VALIDATION_ID, 'Mitigation frozen partition declaration mismatch.')
    identities = dict(fairness.BASELINE_IDS) | {fairness.REPORT: FAIRNESS_ID}
    # Read model bytes for authentication only. Neither frozen classifier nor
    # any production prediction is needed to train the weighted classifier.
    fairness._checked_bytes(root, baseline.ARTEFACT, identities[baseline.ARTEFACT])
    report = fairness._strict_json(fairness._checked_bytes(root, fairness.REPORT, FAIRNESS_ID))
    eda.require(report['metadata']['execution_mode'] == ('synthetic' if synthetic else 'production')
                and report['input_fingerprints']['files'][baseline.REPORT] == identities[baseline.REPORT]
                and report['input_fingerprints']['validation_declaration'] == validation
                and report['input_fingerprints']['assignment_declaration'] == prep.ASSIGNMENT_SHA256,
                'Mitigation fairness comparison reference mismatch.')
    return reference, config, training_inputs, validation, identities


def _learned_state(classifier, names):
    model.validate_model(classifier, len(names))
    return {'coefficients': dict(zip(names, classifier.coef_[0].tolist())),
            'intercept': classifier.intercept_.tolist(), 'classes': classifier.classes_.tolist(),
            'feature_count': len(names), 'iterations': classifier.n_iter_.tolist()}


def _validate_evaluation(result, population, partition):
    try:
        (tn, fp), (fn, tp) = result['confusion_matrix']
    except (TypeError, ValueError) as error:
        raise ValueError(f'Invalid mitigation confusion matrix: {partition}.') from error
    eda.require(all(type(n) is int and n >= 0 for n in (tn, fp, fn, tp))
                and result['label_order'] == [0, 1]
                and result['observations'] == sum((tn, fp, fn, tp)) == population['rows'] > 0
                and result['actual_counts'] == {'0': tn + fp, '1': fn + tp}
                == population['targets' if partition == 'train' else 'actual_counts']
                and result['predicted_counts'] == {'0': tn + fn, '1': fp + tp},
                f'Mitigation evaluation count mismatch: {partition}.')
    baseline._validate_metric_report(result['metrics'], tn, fp, fn, tp, partition)


def _validate_report(report, staged_model, expected):
    """Reconcile the staged report against authenticated inputs and fitted-state evidence."""
    eda.require(report.keys() == expected.keys(), 'Invalid mitigation report sections.')
    metadata = report['metadata']
    mode = metadata['execution_mode']
    timestamp = datetime.fromisoformat(metadata['execution_started_utc'])
    eda.require((metadata['schema_version'], metadata['task'], metadata['stage']) == (1, 'MIN-TASK-008', 'S08')
                and (mode, metadata['phase']) in {('synthetic', 'M01'), ('production', 'M02')}
                and timestamp.utcoffset() == timezone.utc.utcoffset(timestamp), 'Invalid mitigation metadata.')
    provenance = report['provenance']
    eda.require(provenance['accepted_checkpoint'] == CHECKPOINT
                and provenance['head_verified'] is (provenance['source_checkout_head'] == CHECKPOINT)
                and (mode == 'synthetic' or provenance['head_verified']), 'Invalid mitigation checkout evidence.')
    for section in ('metadata', 'provenance', 'environment', 'input_fingerprints', 'preprocessing',
                    'learned_parameters', 'training', 'validation', 'matrices', 'limitations'):
        eda.require(report[section] == expected[section], f'Mitigation {section} evidence mismatch.')
    learned = report['learned_parameters']
    names = report['preprocessing']['ordered_features']
    eda.require(len(set(names)) == len(names) == learned['feature_count']
                and (mode == 'synthetic' or len(names) == 99)
                and list(learned['coefficients']) == names and learned['classes'] == [0, 1]
                and report['prediction_contract'] == fairness._prediction_contract(len(names)),
                'Invalid mitigation feature or prediction contract.')
    eda.require(report['model_contract'] == {'parameters': model.build_model().get_params(),
                                             'sample_weight': 'training_reweighing'}
                and report['weighting_contract'] == WEIGHTING, 'Invalid mitigation fitting contract.')
    training = report['training']
    validation = report['validation']
    eda.require(type(training['fit_count']) is int and training['fit_count'] == 1
                and baseline._number(training['fit_seconds']) and training['fit_seconds'] >= 0
                and training['iterations'] == learned['iterations']
                and training['convergence'] == 'no_convergence_warning'
                and validation['newly_measured'] is True
                and validation['observed']['record_id_overlap'] == validation['observed']['profile_overlap'] == 0,
                'Invalid mitigation fit or isolation evidence.')
    diagnostics = report['reweighing_diagnostics']
    mitigation.validate_diagnostics(diagnostics)
    eda.require(diagnostics['observations'] == training['observed']['rows']
                and diagnostics['class_counts'] == training['observed']['targets']
                and diagnostics == expected['reweighing_diagnostics'], 'Reweighing population or diagnostic mismatch.')
    for partition, population in (('train', training['observed']), ('validation', validation['observed'])):
        result = report['evaluation'][partition]
        _validate_evaluation(result, population, partition)
    eda.require(report['evaluation'] == expected['evaluation'], 'Mitigation predictive evaluation evidence mismatch.')
    eda.require(report['persistence'] == {'path': ARTEFACT, **eda.fingerprint(staged_model),
                                         'reload': dict.fromkeys(RELOAD_FLAGS, True)},
                'Mitigation staged classifier fingerprint or reload mismatch.')
    verification = report['verification']
    eda.require(all(verification.get(key) is True for key in FLAGS)
                and verification['publication'] == 'exclusive; staged-to-published fingerprints required'
                and verification == expected['verification'], 'Invalid mitigation verification evidence.')


def _write_report(path, report, staged_model):
    data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    with path.open('xb') as output:
        output.write(data)
    staged = path.read_bytes()
    eda.require(staged == data, 'Staged mitigation report bytes changed.')
    _validate_report(fairness._strict_json(staged), staged_model, report)
    return eda.fingerprint_bytes(staged)


def _publish(root, stage, identities):
    """Publish exclusively and roll back only files created by this invocation."""
    created = []
    try:
        for relative in OUTPUTS:
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as output:
                created.append(destination)
                with (stage / relative).open('rb') as source:
                    shutil.copyfileobj(source, output)
        for relative in OUTPUTS:
            eda.require(eda.fingerprint(root / relative) == identities[relative],
                        f'Published mitigation fingerprint mismatch: {relative}.')
    except BaseException:
        for destination in reversed(created):
            destination.unlink(missing_ok=True)
        raise


def run_mitigation(root: str | Path | None = None, *, synthetic: bool = False) -> dict:
    """Fit on authenticated training only, then open validation and publish two outputs."""
    started = datetime.now(timezone.utc).isoformat()
    root = resolve_root(root)
    repository = resolve_root().resolve()
    eda.require(root != repository if synthetic else root == repository,
                'Synthetic mitigation requires a separate fixture root; production requires the execution repository.')
    head = prep._git_identity()['source_checkout_head']
    eda.require(synthetic or head == CHECKPOINT, 'Mitigation execution checkout mismatch.')
    inputs = (*eda.FROZEN_INPUTS, eda.SUMMARY, eda.TRAIN, baseline.VALIDATION, 'src/eda.py',
              *fairness.BASELINE_IDS, fairness.REPORT, prep.DEPENDENCY_LOCK)
    for relative in (*inputs, *OUTPUTS):
        path = root / relative
        # Reject redirects from fixture paths into real inputs/outputs and production path aliases.
        # Resolve the parent of a destination so dangling link collisions are handled below.
        resolved = path.parent.resolve() if relative in OUTPUTS else path.resolve()
        eda.require(resolved == (path.parent if relative in OUTPUTS else path),
                    f'Mitigation path redirects outside its declared location: {relative}.')
    environment = prep._verified_environment(root)
    lock = environment['dependency_lock']
    eda.require((lock['bytes'], lock['sha256']) == (383, baseline.LOCK_SHA256),
                'Mitigation dependency lock fingerprint mismatch.')
    reference, config, declared_training, declared_validation, references = _authenticate(root, synthetic)
    for relative in OUTPUTS:
        if os.path.lexists(root / relative):
            raise FileExistsError(f'Mitigation output already exists: {relative}.')

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        training, observed_config, fingerprints = prep._load_verified_training(root)
        eda.require(fingerprints == declared_training and observed_config == config,
                    'Mitigation training input provenance mismatch.')
        train_observed = prep._reconcile_input(training, config)
        processor, names, learned, preprocessor_ids = baseline._load_preprocessor(
            root, fingerprints, train_observed, synthetic=synthetic)
        eda.require(preprocessor_ids == {p: references[p] for p in (prep.ARTEFACT, prep.REPORT)}
                    and list(names) == reference['preprocessing']['ordered_features']
                    and learned == reference['preprocessing']['learned']
                    and (synthetic or len(names) == 99), 'Mitigation preprocessor reference mismatch.')
        audit = training[['sex', 'income', 'record_id', 'race', 'source_file', 'source_row_number']].copy()
        weights, diagnostics = mitigation.reweigh(audit['sex'], audit['income'])
        train_matrix, _, train_alignment = baseline._transform(processor, training, names, learned, training=True)
        eda.require(training[audit.columns].equals(audit), 'Mitigation training audit alignment mismatch.')
        mitigation.verify_weight_alignment(training['sex'], training['income'], weights, diagnostics)
        classifier, fit = mitigation.fit_weighted(train_matrix, training['income'], weights)
        mitigation.verify_weight_alignment(training['sex'], training['income'], weights, diagnostics)
        eda.require(training[audit.columns].equals(audit), 'Mitigation weighted fit changed training audit fields.')
        fitted_state = _learned_state(classifier, names)

        validation, validation_id = baseline.load_validation(root, training, config, fingerprints)
        valid_observed = baseline._validation_observed(training, validation)
        eda.require(validation_id == declared_validation and valid_observed == reference['validation']['observed']
                    and valid_observed['record_id_overlap'] == valid_observed['profile_overlap'] == 0,
                    'Mitigation validation population or partition overlap mismatch.')
        valid_matrix, unknown, valid_alignment = baseline._transform(processor, validation, names, learned, training=False)
        matrices = {'train': train_matrix, 'validation': valid_matrix}
        frames = {'train': training, 'validation': validation}
        predictions = {key: model.predict(classifier, matrix) for key, matrix in matrices.items()}
        evaluation = {key: model.evaluate(frames[key]['income'], *prediction)
                      for key, prediction in predictions.items()}
        evaluation['interpretation'] = {'train': 'in-sample diagnostics', 'validation': 'primary development evaluation'}

        with TemporaryDirectory(prefix='mitigation_stage_', dir=root) as directory:
            stage = Path(directory)
            staged_model, staged_report = (stage / path for path in OUTPUTS)
            staged_model.parent.mkdir(parents=True)
            staged_report.parent.mkdir(parents=True)
            reload_checks = baseline._verify_reload(classifier, staged_model, matrices, predictions, len(names))
            eda.require(_learned_state(classifier, names) == fitted_state, 'Mitigation classifier state changed.')
            artefact_id = eda.fingerprint(staged_model)
            sources = {f'src/{Path(path).name}': eda.fingerprint(path) for path in
                       (__file__, mitigation.__file__, *[m.__file__ for m in (baseline, model, fairness, prep, eda)])}
            sources |= {p: fingerprints[p] for p in ('src/data_loader.py',)} if not synthetic else {
                'src/data_loader.py': eda.fingerprint(repository / 'src/data_loader.py')}
            sources['src/preprocessing.py'] = eda.fingerprint(repository / 'src/preprocessing.py')
            report = {
                'metadata': {'schema_version': 1, 'task': 'MIN-TASK-008', 'stage': 'S08',
                             'phase': 'M01' if synthetic else 'M02',
                             'execution_mode': 'synthetic' if synthetic else 'production',
                             'execution_started_utc': started},
                'provenance': {'accepted_checkpoint': CHECKPOINT, 'source_checkout_head': head,
                               'head_verified': head == CHECKPOINT, 'source_fingerprints': sources},
                'environment': environment,
                'input_fingerprints': {'files': fingerprints | references | {baseline.VALIDATION: validation_id},
                                       'assignment_declaration': prep.ASSIGNMENT_SHA256,
                                       'assignment_file_rehashed': False,
                                       'record_access_scope': [eda.TRAIN, baseline.VALIDATION]},
                'weighting_contract': WEIGHTING,
                'reweighing_diagnostics': diagnostics,
                'preprocessing': {'artefacts': preprocessor_ids, 'ordered_features': list(names),
                                  'learned': learned, 'transform_only': True, 'fitted_state_unchanged': True,
                                  'validation_unknown_counts': unknown,
                                  'alignment': {'train': train_alignment, 'validation': valid_alignment}},
                'model_contract': {'parameters': classifier.get_params(), 'sample_weight': 'training_reweighing'},
                'training': {'observed': train_observed, **fit},
                'validation': {'observed': valid_observed, 'newly_measured': True},
                'matrices': {name: baseline._matrix_summary(matrix) for name, matrix in matrices.items()},
                'prediction_contract': fairness._prediction_contract(len(names)),
                'evaluation': evaluation, 'learned_parameters': fitted_state,
                'persistence': {'path': ARTEFACT, **artefact_id, 'reload': reload_checks},
                'verification': dict.fromkeys(FLAGS, True) | {
                    'publication': 'exclusive; staged-to-published fingerprints required',
                    'warning_scope': 'Training load through staged reload; solver fit warnings are recorded separately.',
                    'runtime_warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured],
                },
                'limitations': [
                    'Weighted training-label independence does not guarantee prediction parity.',
                    'Historical labels may encode bias. Results are descriptive and validation is for development.',
                    'Trusted local Joblib files and stable filesystem paths are required.',
                    'Multi-file publication is not crash-atomic and rollback cleanup can fail.',
                ],
            }
            report_id = _write_report(staged_report, report, staged_model)
            identities = {ARTEFACT: artefact_id, REPORT: report_id}
            _publish(root, stage, identities)
    return {'report': report, 'published': identities}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    result = run_mitigation()
    print(json.dumps(result['published'], sort_keys=True))


if __name__ == '__main__':
    main()
