"""Compare frozen classifiers on authenticated validation records."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from . import baseline_model as model, baseline_runner as baseline, eda, fairness
from . import fairness_runner as accepted, mitigation_runner as mitigation
from . import preprocessing as pp, preprocessing_runner as prep
from .data_loader import resolve_root

CHECKPOINT = '08c6bbb154e79d2a4181375350871b3f9577a02d'
MITIGATION_IDS = {
    mitigation.ARTEFACT: {'bytes': 1647, 'sha256': '3bc427bc00699e9cf4d86754a6c3940ba902fd7af9212985bb0c534ea8493532'},
    mitigation.REPORT: {'bytes': 30522, 'sha256': 'aa3b145017d6feb1b6f5948e9accfd19c291c5d3fd86f92078f4f6adc1bd0651'},
}
REPORT = 'outputs/metrics/comparison_summary.json'
FIGURES = tuple(f'outputs/figures/comparison_{name}.png' for name in
                ('predictive_performance', 'sex_fairness', 'race_fairness', 'intersectional_fairness'))
OUTPUTS = (*FIGURES, REPORT)
ATOL = fairness.ATOL
MODELS = ('baseline', 'mitigated')
ASSESSMENT_SECTIONS = ('group_metrics', 'pairwise_fairness', 'multigroup_fairness', 'cross_verification')
RATIOS = {'dir', 'demographic_parity_ratio', 'equalized_odds_ratio'}
SOURCE_NAMES = ('__init__', 'baseline_model', 'baseline_runner', 'data_loader', 'eda', 'fairness',
                'fairness_runner', 'mitigation', 'mitigation_runner', 'preprocessing', 'preprocessing_runner')


def _source_identities(repository, synthetic):
    paths = [f'src/{name}.py' for name in SOURCE_NAMES]
    if not synthetic:
        tree = subprocess.check_output(
            ['git', '--no-replace-objects', 'ls-tree', '-r', CHECKPOINT, '--', *paths],
            cwd=repository, text=True, timeout=10,
        )
        blobs = {path: entry.split()[2] for entry, path in (line.split('\t') for line in tree.splitlines())}
    identities = {}
    for relative in paths:
        path = repository / relative
        eda.require(path.resolve() == path, f'Comparison source redirects: {relative}.')
        data = path.read_bytes()
        if not synthetic:
            blob = hashlib.sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()
            eda.require(blob == blobs.get(relative), f'Comparison source mismatch: {relative}.')
        identities[relative] = eda.fingerprint_bytes(data)
    identities['src/comparison_runner.py'] = eda.fingerprint(Path(__file__))
    return identities


def _authenticate(root, synthetic):
    # Verify all binary bytes before any binary is deserialized. Keep the checked
    # buffers so Joblib never reopens a path after its fingerprint was checked.
    identities = accepted.BASELINE_IDS | MITIGATION_IDS | {accepted.REPORT: mitigation.FAIRNESS_ID}
    binaries = {p: accepted._checked_bytes(root, p, identities[p])
                for p in (prep.ARTEFACT, baseline.ARTEFACT, mitigation.ARTEFACT)}
    fa, ma = (accepted._strict_json(accepted._checked_bytes(root, p, identities[p]))
              for p in (accepted.REPORT, mitigation.REPORT))
    mode = 'synthetic' if synthetic else 'production'
    eda.require(fa['metadata']['execution_mode'] == ma['metadata']['execution_mode'] == mode
                and ma['metadata']['phase'] == ('M01' if synthetic else 'M02')
                and fa['metadata']['execution_phase'] == ('F01' if synthetic else 'F02'),
                'Comparison upstream execution identity mismatch.')
    entry = ma['persistence']
    eda.require(entry['path'] == mitigation.ARTEFACT
                and {k: entry[k] for k in ('bytes', 'sha256')} == identities[mitigation.ARTEFACT]
                and entry['reload'] == dict.fromkeys(mitigation.RELOAD_FLAGS, True),
                'Mitigated artefact declaration mismatch.')
    return identities, binaries, fa, ma


def _estimators(binaries, identities, br, pr, ma, synthetic):
    preprocessor_ids = {p: identities[p] for p in (prep.ARTEFACT, prep.REPORT)}
    for path, report in ((prep.ARTEFACT, pr), (baseline.ARTEFACT, br)):
        entry = report['artefact']
        eda.require(entry['path'] == path and {k: entry[k] for k in ('bytes', 'sha256')} == identities[path],
                    f'Comparison artefact declaration mismatch: {path}.')
    eda.require(br['preprocessing']['artefacts'] == ma['preprocessing']['artefacts'] == preprocessor_ids,
                'Comparison preprocessor identities differ.')
    processor = joblib.load(io.BytesIO(binaries[prep.ARTEFACT]))
    names, learned = pp.feature_names(processor), prep._fitted_parameters(processor)
    eda.require(list(names) == pr['features']['ordered_names'] == br['preprocessing']['ordered_features']
                == ma['preprocessing']['ordered_features']
                and learned == pr['learned'] == br['preprocessing']['learned'] == ma['preprocessing']['learned']
                and pr['features']['observed_widths'] == br['preprocessing']['feature_widths'] == prep.EXPECTED_WIDTHS
                and (synthetic or len(names) == 99), 'Comparison preprocessor feature or state mismatch.')
    first, second = (joblib.load(io.BytesIO(binaries[p])) for p in (baseline.ARTEFACT, mitigation.ARTEFACT))
    eda.require(accepted._classifier_state(first, names) ==
                (br['learned_parameters'], br['model_contract']['parameters'], br['training']['iterations'])
                and mitigation._learned_state(second, names) == ma['learned_parameters']
                and second.get_params() == ma['model_contract']['parameters']
                and ma['model_contract']['sample_weight'] == 'training_reweighing',
                'Comparison classifier learned-state or parameter mismatch.')
    return processor, (first, second), names, learned


def _match(reference, observed, path):
    """Compare aggregate evidence with exact structure and absolute-only float tolerance."""
    if type(reference) is dict and type(observed) is dict and reference.keys() == observed.keys():
        for key in reference:
            _match(reference[key], observed[key], f'{path}.{key}')
        return
    if type(reference) is list and type(observed) is list and len(reference) == len(observed):
        for index, (first, second) in enumerate(zip(reference, observed)):
            _match(first, second, f'{path}[{index}]')
        return
    equal = type(reference) is type(observed) and (
        math.isclose(reference, observed, rel_tol=0, abs_tol=ATOL)
        if type(reference) is float else reference == observed
    )
    eda.require(equal, f'Comparison reproduction failed at {path}.')


def metric_change(first, second, *, ideal=None):
    """Retain source statuses and compare metric values and optional parity distances."""
    baseline_value, mitigated_value = first['value'], second['value']
    defined = baseline_value is not None and mitigated_value is not None
    result = {'baseline': first, 'mitigated': second,
              'delta': mitigated_value - baseline_value if defined else None,
              'status': 'evaluated' if defined else 'not_evaluable'}
    if ideal is None:
        return result
    left, right = (None if value is None else abs(value - ideal)
                   for value in (baseline_value, mitigated_value))
    improvement = left - right if defined else None
    classification = 'not_evaluable'
    percent_status = 'not_evaluable'
    percent = None
    if defined:
        classification = ('unchanged' if abs(improvement) <= ATOL else
                          'improved' if improvement > 0 else 'deteriorated')
        if left <= ATOL:
            percent_status = 'baseline_distance_within_tolerance'
        else:
            percent = 100 * (improvement / left)
            percent_status = 'defined'
    return result | {'ideal': ideal, 'baseline_parity_distance': left, 'mitigated_parity_distance': right,
                     'parity_improvement': improvement, 'classification': classification,
                     'percent_parity_distance_reduction': percent, 'percent_status': percent_status}


def _changes(first, second, *, parity=False):
    eda.require(first.keys() == second.keys(), 'Comparison metric coverage differs.')
    return {name: metric_change(value, second[name], ideal=int(name in RATIOS) if parity else None)
            for name, value in first.items()}


def _marginals(assessment, predictive):
    groups = assessment['group_metrics']
    overall = assessment['overall']
    eda.require(overall['confusion_matrix'] == predictive['confusion_matrix']
                and overall['counts']['total'] == predictive['observations'], 'Fairness population mismatch.')
    checks = {}
    for scheme in ('sex', 'race'):
        for group in groups[scheme]['groups']:
            matching = [item for item in groups['intersection']['groups']
                        if item['group'][scheme] == group['group'][scheme]]
            eda.require(all(sum(item['counts'][key] for item in matching) == value
                            for key, value in group['counts'].items())
                        and all(sum(item['confusion_matrix'][i][j] for item in matching)
                                == group['confusion_matrix'][i][j] for i in range(2) for j in range(2)),
                        f'Intersectional {scheme} marginal mismatch.')
        checks[scheme] = True
    return checks


def _fairness_changes(first, second):
    group_changes = {}
    for scheme in fairness.SCHEMES:
        left, right = (assessment['group_metrics'][scheme]['groups'] for assessment in (first, second))
        eda.require([g['group'] for g in left] == [g['group'] for g in right], 'Comparison group coverage differs.')
        for a, b in zip(left, right):
            eda.require(a['support'] == b['support'] and all(a['counts'][k] == b['counts'][k]
                        for k in ('total', 'actual_positive', 'actual_negative')), 'Comparison group support differs.')
        group_changes[scheme] = [
            {'group': a['group'], 'support': a['support'], 'rates': _changes(a['rates'], b['rates']),
             'counts': {k: {'baseline': v, 'mitigated': b['counts'][k], 'delta': b['counts'][k] - v}
                        for k, v in a['counts'].items()}}
            for a, b in zip(left, right)
        ]
    pairwise = {}
    for scheme, contrasts in first['pairwise_fairness'].items():
        other = second['pairwise_fairness'][scheme]
        descriptors = [{k: v for k, v in pair.items() if k != 'metrics'} for pair in contrasts]
        eda.require(descriptors == [{k: v for k, v in pair.items() if k != 'metrics'} for pair in other],
                    'Comparison directional contrast coverage differs.')
        pairwise[scheme] = [context | {'metrics': _changes(a['metrics'], b['metrics'], parity=True)}
                            for context, a, b in zip(descriptors, contrasts, other)]
    multigroup = {scheme: {'low_support_groups': section['low_support_groups'],
                          'metrics': _changes(section['metrics'],
                                              second['multigroup_fairness'][scheme]['metrics'], parity=True)}
                  for scheme, section in first['multigroup_fairness'].items()}
    return {'group_outcomes': group_changes, 'directional': pairwise, 'multigroup': multigroup}


def _bars(ax, labels, values, *, percent=True):
    y = np.arange(len(labels))
    for name, offset, metrics in zip(MODELS, (-.19, .19), values):
        defined = [i for i, item in enumerate(metrics) if item['value'] is not None]
        factor = 100 if percent else 1
        ax.barh(y[defined] + offset, [factor * metrics[i]['value'] for i in defined],
                height=.34, label=name.title())
        for i, item in enumerate(metrics):
            if item['value'] is None:
                ax.annotate('Undefined', (0, y[i] + offset), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    if percent:
        ax.set(xlim=(0, 100), xlabel='Rate or score (%)')
    ax.legend()


def _save_figure(stage, relative, fig):
    fig.tight_layout()
    path = stage / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    return accepted._figure_identity(path) | {'format': 'PNG'}


def _plots(stage, evaluation, assessments):
    plt = accepted.plt
    manifest = {}
    fig, (scores, loss) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [2, 1]})
    try:
        metrics = [evaluation[name]['metrics'] for name in MODELS]
        names = [key for key in metrics[0] if key != 'log_loss']
        _bars(scores, [key.replace('_', ' ').title() for key in names], [[m[k] for k in names] for m in metrics])
        scores.set_title('Validation performance · higher is better')
        _bars(loss, ['Log loss'], [[m['log_loss']] for m in metrics], percent=False)
        loss.set_title('Log loss · lower is better')
        manifest[FIGURES[0]] = _save_figure(stage, FIGURES[0], fig)
    finally:
        plt.close(fig)
    for scheme, relative in zip(fairness.SCHEMES, FIGURES[1:]):
        groups = [assessments[name]['group_metrics'][scheme]['groups'] for name in MODELS]
        labels = [' / '.join(g['group'].values()) + (' *' if g['support']['low_support'] else '')
                  for g in groups[0]]
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(15, max(4, len(labels) * .53)))
        try:
            for ax, rate, title in zip(axes, ('selection_rate', 'tpr', 'fpr'),
                                       ('Selection rate', 'True positive rate', 'False positive rate')):
                _bars(ax, labels, [[g['rates'][rate] for g in model_groups] for model_groups in groups])
                ax.set_title(title)
            # Shared y axes need a single explicit direction after all panels are drawn.
            axes[0].set_ylim(len(labels) - .5, -.5)
            title = {'sex': 'Sex', 'race': 'Race', 'intersection': 'Sex × Race'}[scheme]
            fig.suptitle(f'Validation outcomes by {title} · * low support')
            manifest[relative] = _save_figure(stage, relative, fig)
        finally:
            plt.close(fig)
    return manifest


def _write_report(stage, report):
    eda.require(set(report['figures']) == set(FIGURES), 'Invalid comparison figure coverage.')
    for path, entry in report['figures'].items():
        eda.require(accepted._figure_identity(stage / path) | {'format': 'PNG'} == entry,
                    f'Staged comparison figure mismatch: {path}.')
    data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    path = stage / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)
    staged = path.read_bytes()
    eda.require(staged == data and b'\r' not in staged and staged.endswith(b'\n')
                and accepted._strict_json(staged) == report, 'Staged comparison JSON mismatch.')
    return eda.fingerprint_bytes(staged)


def _publish(root, stage, identities):
    """Copy exclusively and attempt rollback of every created destination on failure."""
    created = []
    try:
        for relative in OUTPUTS:
            target = root / relative
            eda.require(target.parent.resolve() == target.parent, f'Comparison output parent redirects: {relative}.')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as output:
                created.append(target)
                with (stage / relative).open('rb') as source:
                    shutil.copyfileobj(source, output)
        for relative in OUTPUTS:
            eda.require(eda.fingerprint(root / relative) == identities[relative],
                        f'Published comparison fingerprint mismatch: {relative}.')
    except BaseException as error:
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup:
                error.add_note(f'Comparison rollback failed for {path}: {cleanup}')
        raise


def _evaluate(frame, processor, classifiers, names, learned, br, fa, ma, overlap, counts, synthetic):
    before = frame.copy(deep=True)
    state = [joblib.hash(estimator) for estimator in (processor, *classifiers)]
    matrix, unknown, alignment = baseline._transform(processor, frame, names, learned, training=False)
    eda.require(all(alignment.values()) and matrix.shape == (len(frame), len(names)),
                'Comparison validation alignment mismatch.')
    matrix_state = joblib.hash(matrix)
    evaluations, reproduction, assessments = {}, {}, {}
    for name, classifier, reference in zip(MODELS, classifiers, (br, ma)):
        probabilities, predictions = model.predict(classifier, matrix)
        eda.require(joblib.hash(matrix) == matrix_state, 'Shared validation matrix changed during inference.')
        evaluations[name] = model.evaluate(frame['income'], probabilities, predictions)
        reproduction[name] = accepted._reconciliation(
            reference['evaluation']['validation'], evaluations[name], overlap, counts)
        assessments[name] = fairness.assess(frame['income'], predictions, frame[['sex', 'race']])
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    eda.require([joblib.hash(estimator) for estimator in (processor, *classifiers)] == state,
                'Comparison fitted state changed.')
    for key in ('reference', 'observed'):
        _match(fa['baseline_reconciliation'][key], evaluations['baseline'], f'FA-01 predictive {key}')
    for section in ASSESSMENT_SECTIONS:
        _match(fa[section], assessments['baseline'][section], f'FA-01 {section}')
    marginals = {name: _marginals(assessments[name], evaluations[name]) for name in MODELS}
    if not synthetic:
        eda.require(evaluations['baseline']['confusion_matrix'] == [[5529, 414], [786, 1086]]
                    and evaluations['mitigated']['confusion_matrix'] == [[5517, 426], [838, 1034]]
                    and all(tuple(len(a['group_metrics'][k]['groups']) for k in fairness.SCHEMES) == (2, 5, 10)
                            for a in assessments.values()), 'Production confusion or coverage mismatch.')
    return evaluations, reproduction, assessments, marginals, unknown, alignment, baseline._matrix_summary(matrix)


def run_comparison(root: str | Path | None = None, *, synthetic: bool = False) -> dict:
    """Run exactly one validation transformation and publish five aggregate outputs."""
    started = datetime.now(timezone.utc).isoformat()
    root, repository = resolve_root(root).resolve(), resolve_root().resolve()
    eda.require((not root.is_relative_to(repository) and not repository.is_relative_to(root))
                if synthetic else root == repository,
                'Synthetic comparison requires a separate fixture root; production requires the execution repository.')
    head = prep._git_identity()['source_checkout_head']
    eda.require(synthetic or head == CHECKPOINT, 'Comparison execution checkout mismatch.')
    inputs = (eda.CONFIG, eda.SUMMARY, baseline.VALIDATION, prep.DEPENDENCY_LOCK, *accepted.BASELINE_IDS,
              accepted.REPORT, *MITIGATION_IDS)
    for relative in inputs:
        path = root / relative
        eda.require(path.resolve() == path, f'Comparison input redirects: {relative}.')
    for relative in OUTPUTS:
        target = root / relative
        eda.require(target.parent.resolve() == target.parent, f'Comparison output parent redirects: {relative}.')
        if os.path.lexists(target):
            raise FileExistsError(f'Comparison output already exists: {relative}.')
    sources = _source_identities(repository, synthetic)
    environment = prep._verified_environment(root) | {'fairlearn': version('fairlearn')}
    lock = environment['dependency_lock']
    eda.require((lock['bytes'], lock['sha256']) == (383, baseline.LOCK_SHA256),
                'Comparison dependency lock mismatch.')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        identities, binaries, fa, ma = _authenticate(root, synthetic)
        frame, br, pr, overlap, counts, inputs = accepted.load_validation(root, synthetic=synthetic)
        eda.require(fa['input_fingerprints']['files'] == inputs['files']
                    and ma['input_fingerprints']['record_access_scope'] == [eda.TRAIN, baseline.VALIDATION]
                    and all(ma['input_fingerprints']['files'][p] == identity for p, identity in inputs['files'].items())
                    and ma['input_fingerprints']['files'][accepted.REPORT] == identities[accepted.REPORT]
                    and ma['input_fingerprints']['assignment_declaration'] == prep.ASSIGNMENT_SHA256
                    and ma['validation']['observed'] == br['validation']['observed']
                    and (synthetic or inputs['files'][eda.CONFIG] == mitigation.CONFIG_ID),
                    'Comparison upstream input or population declarations differ.')
        processor, classifiers, names, learned = _estimators(binaries, identities, br, pr, ma, synthetic)
        contract = accepted._prediction_contract(len(names))
        baseline_contract_fields = ('positive_class', 'threshold', 'tie_class', 'probability_sum_atol')
        eda.require(fa['prediction_contract'] == ma['prediction_contract'] == contract
                    and br['prediction_contract'] == {key: contract[key] for key in baseline_contract_fields}
                    and br['model_contract']['sample_weight'] is None,
                    'Comparison upstream prediction contracts differ.')
        evaluations, reproduction, assessments, marginals, unknown, alignment, matrix = _evaluate(
            frame, processor, classifiers, names, learned, br, fa, ma, overlap, counts, synthetic)
        with TemporaryDirectory(prefix='comparison_stage_', dir=root) as directory:
            stage = Path(directory)
            figures = _plots(stage, evaluations, assessments)
            report = {
                'metadata': {'schema_version': 1, 'task': 'MIN-TASK-009', 'stage': 'S09',
                             'phase': 'C01' if synthetic else 'C02',
                             'execution_mode': 'synthetic' if synthetic else 'production',
                             'execution_started_utc': started},
                'provenance': {'accepted_checkpoint': CHECKPOINT, 'source_checkout_head': head,
                               'head_verified': head == CHECKPOINT, 'source_fingerprints': sources},
                'environment': environment,
                'input_fingerprints': inputs | {'files': inputs['files'] | identities},
                'evaluation_contract': {'partition': 'validation', 'population': counts,
                                        'transformation_count': 1, 'fit_count': 0, 'shared_matrix': matrix,
                                        'ordered_features': list(names), 'unknown_category_counts': unknown,
                                        'alignment': alignment},
                'prediction_contract': contract,
                'predictive_reproduction': reproduction,
                'baseline_fairness_reproduction': {'source': accepted.REPORT, 'status': 'matched',
                                                   'sections': list(ASSESSMENT_SECTIONS), 'absolute_tolerance': ATOL,
                                                   'relative_tolerance': 0},
                'fairness': assessments,
                'support_policy': accepted.SUPPORT_POLICY,
                'predictive_changes': _changes(*(evaluations[name]['metrics'] for name in MODELS)),
                'fairness_changes': _fairness_changes(*(assessments[name] for name in MODELS)),
                'comparison_policy': {'delta': 'mitigated minus baseline',
                                      'parity_improvement': 'baseline distance minus mitigated distance',
                                      'absolute_tolerance': ATOL, 'relative_tolerance': 0},
                'figures': figures,
                'verification': {'input_integrity': True, 'fitted_state_preserved': True, 'frame_preserved': True,
                                 'shared_matrix_preserved': True, 'intersectional_marginals': marginals,
                                 'warning_scope': 'Input authentication through figure generation.',
                                 'runtime_warnings': [{'category': w.category.__name__, 'message': str(w.message)}
                                                      for w in captured],
                                 'publication': 'exclusive with staged-to-published fingerprint verification'},
                'limitations': [
                    'Validation is a development partition and historical income labels may encode bias.',
                    'Support thresholds are descriptive heuristics. Results do not establish causal effects, '
                    'statistical significance, legal compliance or deployment readiness.',
                    'Publication requires stable filesystem paths. Interrupted publication may leave partial outputs, '
                    'and rollback cleanup can fail.',
                ],
            }
            published = {p: {k: entry[k] for k in ('bytes', 'sha256')} for p, entry in figures.items()}
            published[REPORT] = _write_report(stage, report)
            _publish(root, stage, published)
    return {'report': report, 'published': published}


def main():
    """Expose the comparison CLI for separately authorized production execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    print(json.dumps(run_comparison()['published'], sort_keys=True))


if __name__ == '__main__':
    main()
