"""Evaluate frozen classifiers on the authenticated protected-test partition."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from . import comparison_runner as cmp, monitoring_runner as mon
from . import baseline_model as model, baseline_runner as baseline, eda, fairness
from . import fairness_runner as accepted, preprocessing_runner as prep
from .data_loader import (
    METADATA_COLUMNS, profile_keys, validate_categorical_domains, validate_numerical_fields,
    validate_record_identifiers, validate_schema, validate_sensitive_attributes,
)

CHECKPOINT = '5d76cc77fb8327f08e0c5be84c5111f178cffb3e'
TEST = 'data/processed/test.csv'
TEST_ID = {'bytes': 1354379, 'sha256': 'feb247b9f64c436d662c991de6c1828e3b7a7c497858689754d221fd3c116a70'}
MON_ID = {'bytes': 160905, 'sha256': 'f62ec13e95631d48cc118048bdef64eda59bdd2aca84a8558e2b000020b81959'}
REPORT = 'outputs/metrics/final_validation_summary.json'
FIGURES = tuple(f'outputs/figures/final_{name}.png' for name in
                ('predictive_comparison', 'fairness_comparison', 'generalization_summary'))
OUTPUTS = (*FIGURES, REPORT)
DPI = 220
MODELS = cmp.MODELS
STATES = ('improved', 'deteriorated', 'unchanged', 'not_evaluable')
TRANSITIONS = ('improvement_reproduced', 'improvement_reversed', 'deterioration_persisted',
               'deterioration_reversed', 'effect_not_reproduced', 'new_observed_movement',
               'unchanged_both', 'not_evaluable')


def _authenticate(root, synthetic, fixture_ids):
    """Authenticate all approved scientific and model inputs before accessing the CSV."""
    environment = prep._verified_environment(root)
    eda.require(environment['dependency_lock']['sha256'] == baseline.LOCK_SHA256,
                'Final validation dependency lock mismatch.')
    br, pr, config, config_id, overlap = accepted._authenticate(root, synthetic)
    ids, buffers, fa, ma = cmp._authenticate(root, synthetic)
    split = accepted._strict_json(accepted._checked_bytes(root, eda.SUMMARY, accepted.SUMMARY_ID))
    ca_id, mon_id, test_id = ((fixture_ids[path] for path in (mon.CA01, mon.REPORT, TEST)) if synthetic
                              else (mon.CA01_ID, MON_ID, TEST_ID))
    ca = mon._strict_json(accepted._checked_bytes(root, mon.CA01, ca_id))
    monitoring = mon._strict_json(accepted._checked_bytes(root, mon.REPORT, mon_id))
    declaration = split['balance']['partitions']['protected_test']
    population = (declaration['records'], declaration['distinct_profiles'])
    eda.require(split['artefacts'][TEST] == test_id and split['target_sizes']['protected_test'] == population[0]
                and all(split['integrity'].get(key) is True for key in ('record_coverage', 'profile_isolation'))
                and (synthetic or (population == (9768, 7798) and config_id == cmp.mitigation.CONFIG_ID)),
                'Protected-test declaration or frozen integrity evidence mismatch.')
    prior_prediction, prior_fairness, prior_groups = mon._aggregate(ca, synthetic)
    stage_head = monitoring['provenance']
    eda.require(monitoring['metadata']['task'] == 'MIN-TASK-010'
                and monitoring['metadata']['phase'] == ('N01' if synthetic else 'N02')
                and monitoring['metadata']['execution_mode'] == ca['metadata']['execution_mode']
                and monitoring['input_fingerprint'] == {'path': mon.CA01, **ca_id}
                and monitoring['evaluation_scope']['record_access_scope'] == []
                and stage_head['accepted_checkpoint'] == mon.CHECKPOINT
                and stage_head['upstream_checkpoint'] == cmp.CHECKPOINT
                and stage_head['upstream_execution'] == ca['metadata']
                and (synthetic or (stage_head['head_verified'] is True
                                   and stage_head['source_checkout_head'] == mon.CHECKPOINT))
                and mon._same(monitoring['predictive_diagnostics'], prior_prediction)
                and mon._same(monitoring['fairness_diagnostics'], prior_fairness)
                and mon._same(monitoring['group_outcomes'], prior_groups),
                'Monitoring validation reference or provenance mismatch.')
    ca_files = ca['input_fingerprints']['files']
    eda.require(all(ca_files[path] == identity for path, identity in ids.items())
                and ca_files[eda.SUMMARY] == accepted.SUMMARY_ID and ca_files[eda.CONFIG] == config_id
                and ca_files[baseline.VALIDATION] == accepted.VALIDATION_ID
                and ca['prediction_contract'] == fa['prediction_contract'] == ma['prediction_contract']
                and ca['predictive_reproduction']['baseline']['reference'] == br['evaluation']['validation']
                and ca['predictive_reproduction']['mitigated']['reference'] == ma['evaluation']['validation'],
                'Development comparison references disagree with frozen model evidence.')
    fingerprints = ids | {eda.SUMMARY: accepted.SUMMARY_ID, eda.CONFIG: config_id,
                         mon.CA01: ca_id, mon.REPORT: mon_id, TEST: test_id}
    inherited = {'source': eda.SUMMARY, 'profile_isolation': True, 'record_coverage': True,
                 'newly_measured': False, 'development_overlap_evidence': overlap,
                 'assignment_sha256_declaration': split['assignment_sha256'], 'assignment_file_read': False}
    return (environment, fingerprints, buffers, config, br, pr, ma, ca,
            (prior_prediction, prior_fairness, prior_groups), population, inherited)


def _load_test(root, config, identity, population):
    data = accepted._checked_bytes(root, TEST, identity)
    numeric = config['schema']['numerical_columns']
    dtypes = {key: 'string' for key in config['schema']['columns'] if key not in numeric}
    dtypes.update(dict.fromkeys([*numeric, 'income', 'source_row_number'], 'int64'))
    dtypes.update({'record_id': 'object', 'source_file': 'object'})
    frame = pd.read_csv(io.BytesIO(data), dtype=dtypes, keep_default_na=False, na_values=[''], encoding='utf-8')
    eda.require(list(frame) == [*METADATA_COLUMNS, *config['schema']['columns']]
                and frame['income'].isin([0, 1]).all(), 'Protected-test schema or binary target mismatch.')
    frame['income'] = frame['income'].astype('int8')
    validate_schema(frame, config)
    validate_numerical_fields(frame, config)
    validate_categorical_domains(frame, config)
    validate_sensitive_attributes(frame, config)
    validate_record_identifiers(frame, allowed_sources=('adult.data', 'adult.test'))
    rows, profiles = len(frame), int(profile_keys(frame, prep.PREDICTORS).nunique())
    eda.require((rows, profiles) == population, 'Protected-test row or predictor-profile count mismatch.')
    return frame, {'rows': rows, 'unique_record_ids': int(frame['record_id'].nunique()),
                   'distinct_profiles': profiles,
                   'actual_counts': {str(k): int(frame['income'].eq(k).sum()) for k in (0, 1)}}


def _evaluate(frame, processor, classifiers, names, learned, population):
    before = frame.copy(deep=True)
    estimators = (processor, *classifiers)
    state = [joblib.hash(estimator) for estimator in estimators]
    matrix, unknown, alignment = baseline._transform(processor, frame, names, learned, training=False)
    eda.require(matrix.shape == (len(frame), len(names)) and all(alignment.values()), 'Test alignment failed.')
    matrix_state = joblib.hash(matrix)
    predictive, assessments, indices, marginals = {}, {}, [], {}
    for name, classifier in zip(MODELS, classifiers, strict=True):
        scores, predictions = model.predict(classifier, matrix)
        eda.require(joblib.hash(matrix) == matrix_state, 'Shared test matrix changed during inference.')
        result = predictive[name] = model.evaluate(frame['income'], scores, predictions)
        assessment = assessments[name] = fairness.assess(frame['income'], predictions, frame[['sex', 'race']])
        indices.append(mon._group_index(assessment, result, population))
        marginals[name] = cmp._marginals(assessment, result)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    eda.require([joblib.hash(estimator) for estimator in estimators] == state, 'Frozen estimator state changed.')
    evidence = {'transformations': 1, 'fits': 0, 'shared_matrix': baseline._matrix_summary(matrix),
                'ordered_features': list(names), 'unknown_categories': unknown, 'alignment': alignment,
                'frame_preserved': True, 'matrix_preserved': True, 'estimator_states_preserved': True,
                'marginals': marginals}
    return predictive, assessments, indices, evidence


def _change(first, second, key, ideal=None):
    change = mon._change(first, second)
    if ideal is not None:
        return mon._parity(change, ideal)
    delta = change['delta']
    favorable = -delta if key == 'log_loss' and delta is not None else delta
    return change | {'favorable_change': favorable, 'classification': mon._classify(favorable)}


def generalization_status(validation, test):
    """Classify descriptive changes in the direction of the mitigation effect."""
    if 'not_evaluable' in (validation, test):
        return 'not_evaluable'
    if validation == test:
        return {'improved': 'improvement_reproduced', 'deteriorated': 'deterioration_persisted',
                'unchanged': 'unchanged_both'}[test]
    if test == 'unchanged':
        return 'effect_not_reproduced'
    if validation == 'unchanged':
        return 'new_observed_movement'
    return 'improvement_reversed' if validation == 'improved' else 'deterioration_reversed'


def _effect_difference(first, second):
    return None if first is None or second is None else second - first


def _generalize(validation, test):
    before = {row['id']: row for row in validation}
    eda.require(before.keys() == {row['id'] for row in test}, 'Generalization metric identities differ.')
    transfers = {name: [] for name in MODELS}
    effects = []
    for new in test:
        old = before[new['id']]
        key = new['metric']
        context = {k: new[k] for k in ('id', 'category', 'metric', 'scheme', 'reference', 'comparison') if k in new}
        ideal = new.get('ideal')
        for name in MODELS:
            transfer = _change(old[name], new[name], key, ideal)
            transfer['validation'], transfer['test'] = transfer.pop('baseline'), transfer.pop('mitigated')
            if ideal is not None:
                for source, destination in (('baseline', 'validation'), ('mitigated', 'test')):
                    transfer[f'{destination}_parity_distance'] = transfer.pop(f'{source}_parity_distance')
            transfers[name].append(context | transfer)
        old = old if ideal is not None else old | _change(old['baseline'], old['mitigated'], key)
        direction = 'favorable_change' if ideal is None else 'parity_improvement'
        effects.append(context | {'validation': old, 'test': new,
                                  'test_minus_validation_signed_effect': _effect_difference(old['delta'], new['delta']),
                                  f'test_minus_validation_{direction}': _effect_difference(old[direction], new[direction]),
                                  'classification': generalization_status(old['classification'], new['classification'])})
    return transfers, effects


def _test_comparisons(predictive, assessments, indices):
    first, second = (predictive[name]['metrics'] for name in MODELS)
    predictions = [{'id': f'predictive.{k}', 'category': 'predictive', 'metric': k,
                    **_change(first[k], second[k], k)} for k in mon.PREDICTIVE]
    model_fairness = [assessments[name] for name in MODELS]
    changes = cmp._fairness_changes(*model_fairness)
    fair = mon._fairness_records({'fairness_changes': changes}, model_fairness, indices)
    groups = mon._group_records(changes['group_outcomes'], indices)
    return predictions, fair, groups


def _key_diagnostics(effects, indicators):
    primary = {'directional.sex.Female.Male.spd', 'directional.sex.Female.Male.eoppd',
               'directional.sex.Female.Male.eoddsd', 'directional.race.Other.White.fpr_difference'}
    result = {row['id']: {'baseline': row['test']['baseline'], 'mitigated': row['test']['mitigated'],
                         'signed_change': row['test']['delta'], 'test_classification': row['test']['classification'],
                         'generalization_classification': row['classification']}
              for row in effects if row['id'] in primary
              or row['category'] == 'predictive' and row['validation']['classification'] == 'deteriorated'
              or row.get('scheme') == 'intersection'}
    sex_tpr = next(row for row in effects if row['id'] == 'directional.sex.Female.Male.eoppd')
    def crossed(partition):
        row = sex_tpr[partition]
        a, b = (row[name]['value'] for name in MODELS)
        return None if None in (a, b) else a * b < 0 and min(abs(a), abs(b)) > fairness.ATOL
    return {'protected_test_outcomes': result,
            'sex_tpr_reversed_direction': {p: crossed(p) for p in ('validation', 'test')},
            'indicator_counts': dict(sorted(Counter(row['category'] for row in indicators).items()))}


SLATE = '#20344A'
GRID = '#DFE7EF'
PREDICTIVE_COLORS = ('#6366F1', '#14B8A6')
FAIRNESS_COLORS = ('#8B5CF6', '#0EA5E9')
ROSE = '#E11D48'
AMBER = '#F59E0B'
LABELS = {'f1': 'F1', 'roc_auc': 'ROC AUC', 'tpr_difference': 'TPR difference',
          'fpr_difference': 'FPR difference', 'eoppd': 'TPR gap', 'eoddsd': 'Equalized odds',
          'spd': 'Selection gap', 'dir': 'Selection-rate ratio'}


def _label(key):
    return LABELS.get(key, key.replace('_', ' ').capitalize())


def _paired(ax, rows, labels, partition, colors, limits, xlabel, *, scale=1, ideal=None, screening=False,
            majority=False):
    """Draw consistent model offsets and value labels, with a visible undefined marker."""
    ax.set(xlim=limits, ylim=(len(rows) - .48, -.55), yticks=range(len(rows)), yticklabels=labels, xlabel=xlabel)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', colors=SLATE, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if ideal is not None:
        ax.axvline(ideal, color=SLATE, linewidth=.9, linestyle='--')
    if screening:
        ax.axvline(.8, color='#A75D06', linewidth=1.15, linestyle=':')
    if majority:
        value = rows[-1][partition]['baseline']['value']
        if value is not None:
            ax.axvline(scale * value, color=AMBER, linewidth=1.4, linestyle=':')
    left, right = limits
    for i, row in enumerate(rows):
        effect = row[partition]
        if effect.get('classification') == 'deteriorated' and ideal is not None:
            ax.axhspan(i - .42, i + .42, color=ROSE, alpha=.085, linewidth=0)
            ax.text(1.018, i, '!', transform=ax.get_yaxis_transform(), va='center', color=ROSE, fontweight='bold')
        for name, off, color, marker in zip(MODELS, (-.18, .18), colors, ('o', 'D')):
            value = effect[name]['value']
            y = i + off
            if value is None:
                ax.annotate('Undefined', (left, y), xytext=(5, 0), textcoords='offset points',
                            color=SLATE, fontsize=8, va='center')
                continue
            value *= scale
            ax.plot(value, y, marker=marker, linestyle='none', markersize=6, markeredgecolor=SLATE,
                    markeredgewidth=.55, color=color, zorder=3, clip_on=False)
            to_left = value > left + .83 * (right - left)
            text = f'{value:.3f}' if scale != 100 else f'{value:.1f}'
            if value and float(text) == 0:
                text = f'{value:.2g}'
            ax.annotate(text, (value, y), xytext=(-6 if to_left else 6, 0), textcoords='offset points',
                        ha='right' if to_left else 'left', va='center', color=SLATE, fontsize=8)


def _heading(fig, title, detail, colors=None):
    fig.text(.04, .966, title, fontsize=23, fontweight='bold', color=SLATE, va='top')
    fig.text(.04, .92, detail, fontsize=10, color=SLATE, va='top')
    if colors:
        for x, color, marker, label in zip((.045, .165), colors, ('●', '◆'), ('Baseline', 'Mitigated')):
            fig.text(x, .877, marker, color=color, fontsize=12, va='center')
            fig.text(x + .016, .877, label, color=SLATE, fontsize=10, va='center')


def _predictive_plot(fig, effects):
    rows = [r for r in effects if r['category'] == 'predictive']
    scores = [r for r in rows if r['metric'] != 'log_loss']
    loss = [r for r in rows if r['metric'] == 'log_loss']
    bound = max([.2, *[row[partition][name]['value'] or 0 for row in loss
                       for partition in ('validation', 'test') for name in MODELS]]) * 1.13
    _heading(fig, 'Predictive performance', 'Frozen classifiers · development validation and protected test',
             PREDICTIVE_COLORS)
    fig.text(.29, .877, '⋯', color=AMBER, fontsize=14, va='center')
    fig.text(.306, .877, 'Majority-class reference', color=SLATE, fontsize=10, va='center')
    grid = fig.add_gridspec(2, 2, height_ratios=(5, 1), left=.21, right=.96, top=.82, bottom=.10, hspace=.45, wspace=.26)
    for j, (partition, title) in enumerate((('validation', 'A  Development validation'), ('test', 'B  Protected test'))):
        ax = fig.add_subplot(grid[0, j])
        ax.set_title(title, loc='left', color=SLATE, fontweight='bold')
        _paired(ax, scores, [_label(r['metric']) for r in scores] if j == 0 else [''] * len(scores),
                partition, PREDICTIVE_COLORS, (0, 100), 'Score (%) · higher is better', scale=100, majority=True)
        ax = fig.add_subplot(grid[1, j])
        _paired(ax, loss, ['Log loss' if j == 0 else ''], partition, PREDICTIVE_COLORS, (0, bound),
                'Log loss · lower is better')


def _fairness_plot(fig, effects, assessments, development_groups):
    rows = {r['id']: r for r in effects}
    directional = [(f'directional.{scheme}.{pair}.{metric}', f'{short} · {_label(metric)}', scheme)
                   for scheme, pair, short in (('sex', 'Female.Male', 'Female–Male'), ('race', 'Black.White', 'Black–White'))
                   for metric in ('spd', 'eoppd', 'fpr_difference')]
    names = {'sex': 'Sex', 'race': 'Race', 'intersection': 'Sex × Race'}
    distances = [(f'multigroup.{s}.{key}', f'{title} · {label}', s) for s, title in names.items()
                 for key, label in (('demographic_parity_difference', 'Selection'), ('equalized_odds_difference', 'Odds'))]
    ratios = [('directional.sex.Female.Male.dir', 'Female–Male', 'sex'),
              ('directional.race.Black.White.dir', 'Black–White', 'race')]
    ratios.extend((f'multigroup.{s}.demographic_parity_ratio', f'{label} · between-group', s)
                  for s, label in names.items())
    low = {p: {s: {tuple(sorted(g['group'].items())) for g in groups if g['support']['low_support']}
              for s, groups in sections.items()} for p, sections in (
                  ('validation', {s: [g for g in development_groups if g['scheme'] == s] for s in names}),
                  ('test', {s: assessments['baseline']['group_metrics'][s]['groups'] for s in names}))}
    _heading(fig, 'Fairness comparisons', 'Representative metrics · all 43 comparisons are available in the summary',
             FAIRNESS_COLORS)
    fig.text(.31, .877, '! Deterioration  ·  * Low support  ·  Distance from the dashed line shows residual disparity',
             color=SLATE, fontsize=9, va='center')
    grid = fig.add_gridspec(3, 2, left=.245, right=.958, top=.825, bottom=.075, hspace=.67, wspace=.25)
    for i, (entries, title, limits, scale, ideal) in enumerate((
        (directional, 'Signed directional gaps', (-100, 100), 100, 0),
        (distances, 'Between-group parity distances', (0, 100), 100, 0),
        (ratios, 'Selection-rate ratios', (0, max(1.2, max(
            [1.0, *[rows[key][p][n]['value'] or 0 for key, _, _ in ratios
                    for p in ('validation', 'test') for n in MODELS]]) * 1.12)), 1, 1),
    )):
        for j, (p, label) in enumerate((('validation', 'Validation'), ('test', 'Protected test'))):
            ax = fig.add_subplot(grid[i, j])
            ax.set_title(f'{label} · {title}', loc='left', color=SLATE, fontweight='bold', fontsize=11)
            labels = []
            for key, text, scheme in entries:
                if rows[key]['category'] == 'directional':
                    groups = {((scheme, rows[key][role]),) for role in ('reference', 'comparison')}
                    flagged = bool(groups & low[p][scheme])
                else:
                    flagged = bool(low[p][scheme])
                labels.append(text + (' *' if flagged else ''))
            if j == 1:
                labels = [text if text.endswith(' *') else '' for text in labels]
                ax.tick_params(axis='y', pad=3, labelsize=8)
                # Keep only the support marker on the right panels. Row labels are shared on the left.
                labels = ['*' if text else '' for text in labels]
            _paired(ax, [rows[key] for key, _, _ in entries], labels, p, FAIRNESS_COLORS, limits,
                    'Percentage points' if scale == 100 else 'Ratio · dotted 0.80 is a descriptive screen',
                    scale=scale, ideal=ideal, screening=i == 2)


def _generalization_plot(fig, effects):
    from matplotlib.patches import Rectangle

    colors = ('#059669', ROSE, '#94A3B8', '#D97706')
    labels = ('Improved', 'Deteriorated', 'Unchanged', 'Not evaluable')
    _heading(fig, 'Validation-to-test generalization',
             'Descriptive mitigation-effect transitions · counts of comparisons, with overlapping fairness metrics')
    grid = fig.add_gridspec(2, 2, height_ratios=(2.1, 1), left=.13, right=.96, top=.81, bottom=.08, wspace=.45, hspace=.6)
    for j, (title, predictive) in enumerate((('A  Predictive metrics', True), ('B  Fairness comparisons', False))):
        subset = [r for r in effects if (r['category'] == 'predictive') == predictive]
        counts = Counter((r['validation']['classification'], r['test']['classification']) for r in subset)
        ax = fig.add_subplot(grid[0, j])
        ax.set_title(title, loc='left', color=SLATE, fontweight='bold')
        for i, old in enumerate(STATES):
            for k, new in enumerate(STATES):
                n = counts[old, new]
                ax.add_patch(Rectangle((k - .49, i - .49), .98, .98, facecolor=colors[k] if n else '#F0F4F7',
                                       alpha=.30 if n else 1))
                ax.text(k, i, str(n), ha='center', va='center', color=SLATE,
                        fontweight='bold' if n else 'normal', fontsize=13)
        ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), xticks=range(4), yticks=range(4),
               xticklabels=labels, yticklabels=labels, xlabel='Protected-test effect', ylabel='Validation effect')
        ax.tick_params(length=0, labelsize=8, colors=SLATE)
        for spine in ax.spines.values():
            spine.set_visible(False)
        counts = Counter(r['classification'] for r in subset)
        panel = fig.add_subplot(grid[1, j])
        panel.axis('off')
        for i, status in enumerate(TRANSITIONS):
            x, y = (.0 if i < 4 else .54), 1 - (i % 4) * .23
            panel.text(x, y, f'{counts[status]:>2}  {_label(status)}', fontsize=10, color=SLATE,
                       va='top', transform=panel.transAxes)
    fig.text(.04, .043, 'Annotations show counts. Column colors encode the protected-test result.',
             color=SLATE, fontsize=9)


def _figure_manifest(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as png:
        eda.require(png.format == 'PNG' and min(png.size) >= 1000 and min(png.info.get('dpi', (0,))) >= 200,
                    'Invalid staged final-validation PNG dimensions or resolution.')
        png.load()
        return eda.fingerprint_bytes(data) | {'format': 'PNG', 'dimensions_px': list(png.size),
                                              'dpi': round(min(png.info['dpi']))}


def _plots(stage, effects, assessments, development_groups, *, synthetic):
    plt = accepted.plt
    specs = ((15, 10, _predictive_plot, (effects,)), (16, 13, _fairness_plot, (effects, assessments, development_groups)),
             (15, 9, _generalization_plot, (effects,)))
    results = {}
    for relative, (width, height, draw, args) in zip(FIGURES, specs, strict=True):
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({'font.family': 'DejaVu Sans', 'text.color': SLATE, 'axes.labelcolor': SLATE}):
            fig = plt.figure(figsize=(width, height), facecolor='white')
            try:
                draw(fig, *args)
                if synthetic:
                    fig.text(.96, .966, 'SYNTHETIC FIXTURE', ha='right', va='top', fontsize=9, color=SLATE)
                fig.savefig(path, dpi=DPI, facecolor='white')
            finally:
                plt.close(fig)
        results[relative] = _figure_manifest(path)
    return results


def _publish(root, stage, identities):
    created = []
    try:
        for relative in OUTPUTS:
            target = root / relative
            eda.require(target.parent.resolve() == target.parent, 'Final-validation output parent redirects.')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                created.append(target)
                with (stage / relative).open('rb') as source:
                    shutil.copyfileobj(source, stream)
        for relative in OUTPUTS:
            eda.require(eda.fingerprint(root / relative) == identities[relative],
                        f'Final-validation publication fingerprint mismatch: {relative}.')
    except BaseException as error:
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup:
                error.add_note(f'Final-validation rollback failed for {path}: {cleanup}')
        raise


def _stage_report(stage, report):
    identifiers = {}
    for relative in FIGURES:
        manifest = report['figures'][relative]
        eda.require(_figure_manifest(stage / relative) == manifest, 'Final-validation staged figure changed.')
        identifiers[relative] = {k: manifest[k] for k in ('bytes', 'sha256')}
    path = stage / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(data)
    staged = path.read_bytes()
    eda.require(data == staged and b'\r' not in staged and staged.endswith(b'\n')
                and accepted._strict_json(staged) == report, 'Final-validation staged JSON changed.')
    return identifiers | {REPORT: eda.fingerprint_bytes(staged)}


def run_final_validation(root=None, *, synthetic=False, fixture_ids=None):
    """Authenticate frozen inputs, evaluate once, and publish the aggregate evidence."""
    started = datetime.now(timezone.utc).isoformat()
    repository = mon._repository()
    root = repository if root is None else Path(root).resolve()
    eda.require((not root.is_relative_to(repository) and not repository.is_relative_to(root))
                if synthetic else root == repository, 'Synthetic final validation requires a separate fixture root.')
    eda.require((fixture_ids is not None) == synthetic, 'Only synthetic fixtures can supply input fingerprints.')
    head = None if synthetic else mon._head(root)
    eda.require(synthetic or head == CHECKPOINT, 'Final-validation checkout mismatch.')
    inputs = (prep.DEPENDENCY_LOCK, eda.CONFIG, eda.SUMMARY, *accepted.BASELINE_IDS,
              accepted.REPORT, *cmp.MITIGATION_IDS, mon.CA01, mon.REPORT, TEST)
    for relative in inputs:
        path = root / relative
        eda.require(path.resolve() == path, f'Final-validation input redirects: {relative}.')
    for relative in OUTPUTS:
        path = root / relative
        eda.require(path.parent.resolve() == path.parent, 'Final-validation output parent redirects.')
        if os.path.lexists(path):
            raise FileExistsError(f'Final-validation output already exists: {relative}.')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        (environment, identities, buffers, config, br, pr, ma, ca, development, expected, inherited
         ) = _authenticate(root, synthetic, fixture_ids)
        frame, population = _load_test(root, config, identities[TEST], expected)
        processor, classifiers, names, learned = cmp._estimators(buffers, identities, br, pr, ma, synthetic)
        contract = accepted._prediction_contract(len(names))
        eda.require(contract == ca['prediction_contract'] and br['prediction_contract'] == {
            k: contract[k] for k in ('positive_class', 'threshold', 'tie_class', 'probability_sum_atol')}
            and br['model_contract']['sample_weight'] is None, 'Frozen prediction contract mismatch.')
        predictive, assessments, indices, evidence = _evaluate(frame, processor, classifiers, names, learned, population)
        test_predictive, test_fairness, groups = _test_comparisons(predictive, assessments, indices)
        dev_predictive, dev_fairness, dev_groups = development
        transfers, effects = _generalize(dev_predictive + dev_fairness, test_predictive + test_fairness)
        indicators = mon._indicators(test_predictive, test_fairness, groups)
        with TemporaryDirectory(prefix='final_validation_stage_', dir=root) as directory:
            stage = Path(directory)
            figures = _plots(stage, effects, assessments, dev_groups, synthetic=synthetic)
            report = {
                'metadata': {'schema_version': 1, 'task': 'MIN-TASK-011', 'stage': 'S11',
                             'phase': 'V01' if synthetic else 'V02', 'execution_started_utc': started,
                             'execution_mode': 'synthetic' if synthetic else 'production'},
                'provenance': {'required_checkpoint': CHECKPOINT, 'source_checkout_head': head,
                               'head_verified': head == CHECKPOINT, 'development_checkpoint': mon.CHECKPOINT,
                               'split_disjointness': inherited},
                'environment': environment,
                'input_fingerprints': {'files': identities, 'record_access_scope': [TEST],
                                       'reference_partition_loaded': False, 'binary_authentication_before_load': True},
                'protected_test': {'population': population, 'transformation': evidence, 'prediction_contract': contract},
                'predictive_results': predictive, 'fairness_assessments': assessments,
                'test_mitigation': {'predictive': test_predictive, 'fairness': test_fairness,
                                    'group_outcomes': groups},
                'generalization': {'within_model_validation_to_test': transfers, 'mitigation_effects': effects,
                                   'classification_counts': dict(sorted(Counter(
                                       r['classification'] for r in effects).items()))},
                'diagnostics': {'absolute_indicators': indicators, 'key_outcomes': _key_diagnostics(effects, indicators),
                                'support_policy': accepted.SUPPORT_POLICY},
                'policy': {'absolute_tolerance': fairness.ATOL, 'relative_tolerance': 0,
                           'predictive_lower_is_better': ['log_loss'], 'selection_screen': mon.SCREENING_RATIO},
                'figures': figures,
                'verification': {'fairlearn_cross_checks': True, 'aggregate_only': True,
                                 'staged_figure_fingerprints_verified': True, 'exclusive_summary_last': True,
                                 'runtime_warnings': [{'category': w.category.__name__, 'message': str(w.message)}
                                                      for w in captured]},
                'limitations': [
                    'Results describe the frozen split and models. They establish no causal effect, statistical '
                    'significance, universal fairness, legal compliance or deployment readiness.',
                    'Small group estimates may be unstable. The 0.80 selection-rate screen is descriptive.',
                    'Fairness comparisons overlap. Counts do not represent independent dimensions or a composite score.',
                    'Publication assumes stable filesystem paths. An interruption may leave partial outputs.',
                ],
            }
            published = _stage_report(stage, report)
            _publish(root, stage, published)
    return {'report': report, 'published': published}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    print(json.dumps(run_final_validation()['published'], sort_keys=True))


if __name__ == '__main__':
    main()
