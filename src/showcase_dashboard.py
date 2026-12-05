"""Build a self-contained showcase from frozen aggregate evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

CHECKPOINT = 'e7ebc08e2fa0d7a9b69872cbc148e3b2606cbf32'
STAGE10 = '5d76cc77fb8327f08e0c5be84c5111f178cffb3e'
SOURCES = {
    'CA-01': ('outputs/metrics/comparison_summary.json', 389321,
              'bb5320c9565e9986c818ec9e40d59e79f240a98cfe203233f9c31508c44c7a42'),
    'MON-01': ('outputs/metrics/monitoring_summary.json', 160905,
               'f62ec13e95631d48cc118048bdef64eda59bdd2aca84a8558e2b000020b81959'),
    'FV-01': ('outputs/metrics/final_validation_summary.json', 616656,
              'b1b4fdff6f008f4f68367d345100a32b6bf1cc7e19127a1395b88ddef93d9b82'),
}
OUTPUT = 'outputs/reports/final_showcase_dashboard.html'
PREDICTIVE = ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1',
              'roc_auc', 'average_precision', 'log_loss', 'majority_class_accuracy')
RATES = ('population_share', 'actual_positive_rate', 'selection_rate', 'accuracy', 'balanced_accuracy',
         'precision', 'tpr', 'tnr', 'fpr', 'fnr', 'f1', 'recall', 'specificity')
GROUPS = {'sex': 2, 'race': 5, 'intersection': 10}
MODELS = ('baseline', 'mitigated')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(data):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), 'Duplicate JSON key.')
        return result

    def reject(value):
        raise ValueError(f'Nonfinite JSON number: {value}.')

    def finite(value):
        number = float(value)
        return number if math.isfinite(number) else reject(value)

    return json.loads(data.decode('utf-8'), object_pairs_hook=unique, parse_float=finite, parse_constant=reject)


def embedded_json(payload):
    """Protect the script-data boundary, including a case-insensitive closing tag."""
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    return data.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')


def _index(rows):
    indexed = {row['id']: row for row in rows}
    _require(len(indexed) == len(rows), 'Duplicate diagnostic identity.')
    return indexed


def _partition(population, outcomes, predictive, fairness, groups, indicators):
    _require(set(outcomes) == set(MODELS) and len(predictive) == 10
             and {row['metric'] for row in predictive} == set(PREDICTIVE), 'Incomplete predictive coverage.')
    _require(sum(row['category'] == 'directional' for row in fairness) == 25
             and sum(row['category'] == 'multigroup' for row in fairness) == 18
             and len(fairness) == 43, 'Incomplete fairness coverage.')
    _require(len(groups) == 17 and all(sum(row['scheme'] == key for row in groups) == count
             for key, count in GROUPS.items()) and all(set(row['rates']) == set(RATES) for row in groups),
             'Incomplete demographic coverage.')
    records = _index(predictive + fairness + groups)
    _require(all(row['record_id'] in records for row in _index(indicators).values()),
             'Indicator refers to an unavailable record.')
    for name, outcome in outcomes.items():
        _require(outcome['observations'] == population['rows'] and outcome['actual_counts'] == population['actual_counts']
                 and all(row[name] == outcome['metrics'][row['metric']] for row in predictive),
                 'Predictive results disagree with the approved comparison.')
    return {'population': population, 'predictive': predictive, 'fairness': fairness, 'groups': groups,
            'indicators': indicators, 'confusion': {k: v['confusion_matrix'] for k, v in outcomes.items()}}


def build_payload(ca, monitoring, final, *, synthetic=False):
    mode = 'synthetic' if synthetic else 'production'
    _require(all(report['metadata']['execution_mode'] == mode for report in (ca, monitoring, final)),
             'Aggregate execution mode mismatch.')
    if not synthetic:
        _require((ca['metadata']['phase'], monitoring['metadata']['phase'], final['metadata']['phase'])
                 == ('C02', 'N02', 'V02') and final['provenance']['head_verified'] is True
                 and final['provenance']['source_checkout_head'] == final['provenance']['required_checkpoint'] == STAGE10,
                 'Frozen upstream checkpoint evidence mismatch.')
    for label, source in (('CA-01', ca), ('MON-01', monitoring)):
        path, count, digest = SOURCES[label]
        if not synthetic:
            _require(final['input_fingerprints']['files'][path] == {'bytes': count, 'sha256': digest},
                     f'Final report does not authenticate {label}.')
    test = final['test_mitigation']
    partitions = {
        'validation': _partition(ca['evaluation_contract']['population'],
                                 {k: v['observed'] for k, v in ca['predictive_reproduction'].items()},
                                 monitoring['predictive_diagnostics'], monitoring['fairness_diagnostics'],
                                 monitoring['group_outcomes'], monitoring['absolute_indicators']),
        'test': _partition(final['protected_test']['population'], final['predictive_results'], test['predictive'],
                           test['fairness'], test['group_outcomes'], final['diagnostics']['absolute_indicators']),
    }
    effects = final['generalization']['mitigation_effects']
    transfers = final['generalization']['within_model_validation_to_test']
    by_partition = {k: _index(v['predictive'] + v['fairness']) for k, v in partitions.items()}
    ids = _index(effects).keys()
    _require(len(ids) == 53 and all(index.keys() == ids for index in by_partition.values())
             and set(transfers) == set(MODELS) and all(_index(rows).keys() == ids for rows in transfers.values()),
             'Incomplete generalization coverage.')
    for effect in effects:
        for partition, index in by_partition.items():
            _require(all(effect[partition][k] == v for k, v in index[effect['id']].items()),
                     'Generalization disagrees with its partition comparison.')
    for model, comparisons in transfers.items():
        for row in comparisons:
            _require(all(row[p] == index[row['id']][model] for p, index in by_partition.items()),
                     'Within-model transfer disagrees with its partition evidence.')
    return {'partitions': partitions, 'effects': effects, 'transfers': transfers,
            'checkpoint': CHECKPOINT, 'selection_screen': monitoring['policy']['selection_ratio_screening_threshold'],
            'support': monitoring['policy']['support_thresholds']}


def _repository():
    return Path(__file__).resolve().parents[1]


def _head(root):
    return subprocess.check_output(['git', '--no-replace-objects', 'rev-parse', '--verify', 'HEAD'],
                                   cwd=root, text=True, timeout=10).strip()


def run(root=None, *, fixture_identities=None):
    repository = _repository()
    root = Path(root).resolve() if root is not None else repository
    synthetic = fixture_identities is not None
    _require(root == repository if not synthetic else not (
        root.is_relative_to(repository) or repository.is_relative_to(root)), 'Invalid showcase execution root.')
    _require(synthetic or _head(root) == CHECKPOINT, 'Frozen showcase checkout mismatch.')
    destination = root / OUTPUT
    _require(destination.parent.resolve() == destination.parent, 'Showcase destination redirects.')
    if os.path.lexists(destination):
        raise FileExistsError(f'Showcase destination already exists: {OUTPUT}')
    reports, fingerprints = [], {}
    for label, (relative, size, digest) in SOURCES.items():
        path = root / relative
        _require(path.resolve() == path, f'Aggregate input redirects: {relative}')
        data = path.read_bytes()
        identity = (len(data), hashlib.sha256(data).hexdigest())
        expected = fixture_identities[label] if synthetic else (size, digest)
        _require(identity == expected, f'Aggregate fingerprint mismatch: {label}.')
        reports.append(strict_json(data))
        fingerprints[label] = {'path': relative, 'bytes': identity[0], 'sha256': identity[1]}
    payload = build_payload(*reports, synthetic=synthetic) | {'sources': fingerprints}
    html = (HTML.replace('@@STYLE@@', CSS).replace('@@SCRIPT@@', SCRIPT)
            .replace('@@AGGREGATES@@', embedded_json(payload))).encode('utf-8')
    created = False
    try:
        with destination.open('xb') as stream:
            created = True
            stream.write(html)
        _require(destination.read_bytes() == html, 'Published showcase differs from generated bytes.')
    except BaseException:
        if created:
            destination.unlink()
        raise
    return {'path': OUTPUT, 'bytes': len(html), 'sha256': hashlib.sha256(html).hexdigest()}


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Beyond Accuracy — Bias Analysis &amp; Mitigation</title><style>@@STYLE@@</style></head><body>
<a class="skip" href="#overview">Skip to results</a>
<header class="hero"><div class="wrap">
<nav aria-label="Sections"><a href="#overview">Overview</a><a href="#predictive">Performance</a><a href="#fairness">Fairness</a>
<a href="#groups">Groups</a><a href="#generalization">Generalization</a><a href="#diagnostics">Diagnostics</a><a href="#method">Methodology</a></nav>
<h1>Beyond Accuracy <span>— Bias Analysis &amp; Mitigation</span></h1>
<p>UCI Adult Income | Logistic Regression | Reweighing</p>
</div></header>
<main class="wrap"><noscript><p>Enable JavaScript to explore the embedded results. The dashboard operates offline.</p></noscript>
<section id="overview"><div class="section-head"><div><h2>Evaluation overview</h2>
<p>How did training-only reweighing affect predictive performance and demographic disparities?</p></div>
<label>Evaluation partition<select id="partition"><option value="validation">Development validation</option>
<option value="test" selected>Protected test</option></select></label></div>
<div class="cards" id="cards"></div><p id="view-note" role="status" class="note"></p>
<p class="callout">Reweighing reduced the Female–Male selection gap on both partitions. The true positive rate gap
crossed zero and grew in absolute size, and overall accuracy and recall declined.</p></section>
<section id="predictive"><h2>Predictive performance</h2><p>Score bars use the full 0–100% scale. Changes are mitigated minus baseline.</p>
<div id="predictive-table"></div><div id="log-loss"></div><div class="matrix-pair" id="confusion"></div></section>
<section id="fairness"><h2>Demographic fairness</h2><p>Directional differences use comparison minus reference. Ratios retain their original orientation.
Smaller parity distance is favorable. Differences target zero and ratios target one.</p>
<div class="filters"><label>Grouping scheme<select id="fair-scheme"></select></label>
<label>Comparison<select id="fair-comparison"></select></label><label>Metric<select id="fair-metric"></select></label></div>
<div id="fairness-table"></div></section>
<section id="groups"><h2>Group and intersectional outcomes</h2><p>Support and outcome rates are based on unweighted observations.</p>
<div class="filters"><label>Grouping scheme<select id="group-scheme"></select></label>
<label>Demographic group<select id="group-name"></select></label><label>Outcome metric<select id="group-metric"></select></label></div>
<div id="group-table"></div><div id="group-rates"></div></section>
<section id="generalization"><h2>Validation-to-test generalization</h2>
<p>Rows show the validation effect and columns show the protected-test effect. These are descriptive comparisons of a fixed split.</p>
<div class="matrix-pair" id="transitions"></div>
<details open><summary>Mitigation-effect classifications</summary><label>Metric family<select id="effect-family"></select></label><div id="effects"></div></details>
<details><summary>Within-model validation-to-test comparisons</summary><label>Classifier<select id="transfer-model"></select></label><div id="transfers"></div></details></section>
<section id="diagnostics"><h2>Offline diagnostics</h2><p id="diagnostic-policy"></p><p>Directional and between-group indicators overlap. Counts are not an overall fairness score.</p>
<div id="deterioration"></div><label>Absolute indicator category<select id="indicator-category"></select></label><div id="indicators"></div></section>
<section id="method"><h2>Methodology</h2><ol class="workflow">
<li><strong>Separate whole predictor profiles.</strong> Use the frozen group-aware 64/16/20 allocation with seed 42 and preserve repeated observations.</li>
<li><strong>Fit preprocessing on training only.</strong> Median-impute and scale numerical features. Fill missing categories and one-hot encode with unknown-category handling.</li>
<li><strong>Freeze both logistic regressions.</strong> Use identical model settings and a 0.50 cutoff. The mitigated fit uses training-only sex-by-label reweighing.</li>
<li><strong>Compare on held-out partitions.</strong> Share one frozen transformation per evaluation and use unweighted predictive and fairness metrics.</li></ol>
<h3>Scientific limitations</h3><p>Results describe the frozen models and observed split. Residual disparities and predictive trade-offs remain.
Small groups can yield unstable rates, and historical income labels may encode bias. The evaluation establishes no causal effects, statistical significance,
legal compliance, or deployment readiness. Diagnostics are offline and provide no evidence of temporal drift.</p>
<details><summary>Authenticated aggregate provenance</summary><div id="sources"></div></details></section>
</main><footer class="wrap">SmartED Innovations · Machine Learning with Python minor project</footer>
<script type="application/json" id="aggregate-data">@@AGGREGATES@@</script>
<script>@@SCRIPT@@</script></body></html>
"""


CSS = """
:root{color-scheme:light;--ink:#17263b;--muted:#50617a;--line:#dce4ee;--indigo:#4f46e5;--teal:#087f78;--violet:#6d28d9;--sky:#0369a1}
*{box-sizing:border-box}body{margin:0;background:#f1f5fa;color:var(--ink);font:1rem/1.55 system-ui,sans-serif}
.wrap{width:min(100% - 2rem,86rem);margin-inline:auto}.hero{background:#12213a;color:white;padding:1rem 0 3rem}
nav{display:flex;flex-wrap:wrap;gap:.45rem 1.1rem;padding-bottom:1rem;border-bottom:1px solid #43546e}
nav a{color:#edf2ff;text-decoration:none;font-size:.9rem}nav a:hover{text-decoration:underline}
h1{font-size:clamp(2.25rem,6vw,4.65rem);line-height:1.04;letter-spacing:-.055em;margin:2.2rem 0 .8rem}
h1 span{display:block;color:#bac6ff;font-size:.63em;letter-spacing:-.035em}.hero p{color:#d4def0;margin:0}
h2{font-size:clamp(1.4rem,3vw,2rem);line-height:1.2;letter-spacing:-.025em;margin:0 0 .4rem}h3{margin:.4rem 0}
section{background:white;margin:1.1rem 0;padding:clamp(1rem,2.6vw,2rem);border:1px solid var(--line);border-radius:1rem}
.section-head,.filters{display:flex;align-items:end;gap:1rem;flex-wrap:wrap}.section-head{justify-content:space-between}
p{margin:.35rem 0 .9rem}label{display:inline-flex;flex-direction:column;gap:.25rem;font-size:.85rem;font-weight:700;max-width:100%}
select{font:inherit;color:var(--ink);background:white;border:1px solid #8091a9;padding:.45rem .7rem;border-radius:.4rem;min-height:2.55rem;max-width:100%}
.cards,.matrix-pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr));gap:.8rem;margin:1rem 0}
.card{border:1px solid var(--line);border-top:4px solid var(--accent,var(--indigo));border-radius:.65rem;padding:1rem;background:#f8faff}
.card h3{font-size:.88rem;color:var(--muted)}.card strong{display:block;font-size:1.55rem;font-variant-numeric:tabular-nums}
.card p,.note{font-size:.87rem;color:var(--muted)}.callout{padding:.85rem 1rem;background:#fff3d5;border-left:4px solid #ad6809;margin-bottom:0}
.scroll{overflow:auto;margin:.9rem 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.86rem}
caption{text-align:left;font-weight:750;padding:.3rem 0}th,td{text-align:left;padding:.5rem .65rem;border-bottom:1px solid var(--line);vertical-align:top}
thead th{background:#eaf0fa;white-space:nowrap}tbody tr:nth-child(even){background:#f7f9fd}tbody th{min-width:9rem}
.badge{display:inline-block;font-size:.78rem;font-weight:700;padding:.1rem .4rem;border-radius:.3rem;background:#e7eef7;color:#263953}
.improved,.improvement_reproduced,.deterioration_reversed{background:#d7f5e6;color:#165c42}
.deteriorated,.deterioration_persisted,.improvement_reversed{background:#ffe1e9;color:#962447}
.not_evaluable,.new_observed_movement,.effect_not_reproduced,.caution{background:#fff1d3;color:#754800}
meter{width:5.4rem;vertical-align:middle;margin-right:.35rem}meter::-webkit-meter-optimum-value{background:var(--indigo)}
meter.mitigated::-webkit-meter-optimum-value{background:var(--teal)}meter::-moz-meter-bar{background:var(--indigo)}
meter.mitigated::-moz-meter-bar{background:var(--teal)}.baseline{color:var(--indigo)}.mitigated{color:var(--teal)}
#fairness .baseline{color:var(--violet)}#fairness .mitigated{color:var(--sky)}
summary{font-weight:750;cursor:pointer;margin:.65rem 0}details{border-top:1px solid var(--line);padding:.25rem 0}
.workflow{padding-left:1.35rem}.workflow li{padding:.23rem 0}footer{color:var(--muted);padding:1rem 0 2rem}
.skip{position:absolute;left:.5rem;top:-5rem;background:white;color:var(--ink);padding:.55rem;z-index:5}.skip:focus{top:.5rem}
:focus-visible{outline:3px solid #9c4910;outline-offset:3px}.transition{text-align:center;font-weight:750}
@media(max-width:38rem){.wrap{width:calc(100% - 1rem)}.hero{padding-bottom:1.6rem}section{padding:.85rem}
.filters label{flex:1 1 9rem}nav{gap:.4rem .8rem}.section-head label{width:100%}}
"""

SCRIPT = r"""
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('aggregate-data').textContent);
const models = ['baseline', 'mitigated'];
const states = ['improved', 'deteriorated', 'unchanged', 'not_evaluable'];
const labels = {spd:'Selection-rate difference',dir:'Selection-rate ratio',eoppd:'True positive rate difference',
    eoddsd:'Equalized-odds difference',tpr:'True positive rate',fpr:'False positive rate',tnr:'True negative rate',
    fnr:'False negative rate',fpr_difference:'False positive rate difference',tpr_difference:'True positive rate difference',
    roc_auc:'ROC AUC',f1:'F1',intersection:'Sex × Race',multigroup:'Between-group',
    directional:'Directional',majority_class_accuracy:'Majority-class accuracy (reference)'};
const title = key => labels[key] ?? String(key).replaceAll('_',' ').replace(/^./, x => x.toUpperCase());
const element = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
};
const number = (x, decimals=3) => x == null ? '—' :
    x !== 0 && Number(x.toFixed(decimals)) === 0 ? x.toExponential(2) : x.toFixed(decimals);
const signed = (x, scale, suffix, decimals) =>
    x == null ? '—' : (x > 0 ? '+' : '') + number(x * scale, decimals) + suffix;
const type = row => row.ideal === 1 ? 'ratio' : row.ideal === 0 ? 'difference' :
    row.metric === 'log_loss' ? 'loss' : 'rate';
const format = (x, kind, delta=false) => {
    if (x == null) return '—';
    const scale = kind === 'rate' || kind === 'difference' ? 100 : 1;
    const suffix = kind === 'difference' || kind === 'rate' && delta ? ' pp' : kind === 'rate' ? '%' : '';
    const decimals = scale === 100 ? 2 : 4;
    return delta || kind === 'difference' ? signed(x, scale, suffix, decimals) : number(x * scale, decimals) + suffix;
};
const value = (q, kind) => q.value == null ? 'Undefined · ' + title(q.status) : format(q.value, kind);
const badge = status => element('span', title(status), 'badge ' + status);
const groupName = row => [row.group.sex,row.group.race].filter(Boolean).join(' / ');
const contrast = row => row.reference ? row.comparison + ' vs ' + row.reference : title(row.scheme) + ' between groups';
const rowName = row => (row.category === 'predictive' ? '' : contrast(row) + ' · ') + title(row.metric);
const current = () => data.partitions[$('partition').value];
const filter = (id, key) => $(id).value === '' || $(id).value === key;

function table(caption, columns, rows, colors=false) {
    const wrap = element('div', undefined, 'scroll');
    wrap.tabIndex = 0; wrap.setAttribute('role','region'); wrap.setAttribute('aria-label',caption);
    const t = element('table'); wrap.append(t); t.append(element('caption',caption));
    const head = t.createTHead().insertRow();
    columns.forEach((label,i) => {
        const h = element('th',label,colors && i === 1 ? 'baseline' : colors && i === 2 ? 'mitigated' : '');
        h.scope = 'col'; head.append(h);
    });
    const body = t.createTBody();
    rows.forEach(entries => {
        const row = body.insertRow();
        entries.forEach((entry,i) => {
            const cell = element(i ? 'td' : 'th');
            if (!i) cell.scope = 'row';
            if (typeof entry === 'object') cell.append(entry); else cell.textContent = entry;
            row.append(cell);
        });
    });
    if (!rows.length) {
        const cell = body.insertRow().insertCell(); cell.colSpan = columns.length; cell.textContent = 'No matching records.';
    }
    return wrap;
}

function options(id, values, allLabel) {
    const select = $(id), saved = select.value;
    const list = allLabel ? [['',allLabel], ...values] : values;
    select.replaceChildren(...list.map(([key,label]) => {const o=element('option',label);o.value=key;return o;}));
    if (list.some(([key]) => key === saved)) select.value = saved;
}
const distinct = (rows, key, label=title) => [...new Set(rows.map(key))].map(k => [k,label(k)]);
function paired(row, bars=false) {
    const kind = type(row);
    return models.map(name => {
        const q = row[name], span = element('span',undefined,name);
        if (bars && q.value != null && row.metric !== 'majority_class_accuracy') {
            const meter = element('meter',undefined,name); meter.min=0; meter.max=1; meter.value=q.value;
            meter.setAttribute('aria-label', title(name) + ' ' + title(row.metric)); span.append(meter);
        }
        span.append(value(q,kind)); return span;
    });
}
function comparisonRow(row, bars=false) {
    return [title(row.metric), ...paired(row,bars), format(row.delta,type(row),true), badge(row.classification)];
}
function overview() {
    const p = current(), acc=p.predictive.find(r=>r.metric==='accuracy');
    const primary=p.fairness.find(r=>r.scheme==='sex' && r.metric==='spd');
    const n = status => p.fairness.filter(r=>r.classification===status).length;
    const card = (label,value,detail,color) => {
        const box=element('article',undefined,'card'); box.style.setProperty('--accent',color);
        box.append(element('h3',label),element('strong',value),element('p',detail)); return box;
    };
    $('cards').replaceChildren(
        card('Observations',p.population.rows.toLocaleString('en-US'),
            p.population.distinct_profiles.toLocaleString('en-US')+' distinct predictor profiles','var(--indigo)'),
        card('Accuracy',format(acc.baseline.value,'rate')+' → '+format(acc.mitigated.value,'rate'),
            format(acc.delta,'rate',true)+' · baseline to mitigated','var(--teal)'),
        card('Female–Male selection gap',format(primary.baseline.value,'difference')+' → '+format(primary.mitigated.value,'difference'),
            primary.percent_parity_distance_reduction == null ? title(primary.percent_status) :
                number(primary.percent_parity_distance_reduction,2)+'% reduction in parity distance','var(--violet)'),
        card('Fairness comparisons',n('improved')+' of '+p.fairness.length+' improved',
            n('deteriorated')+' deteriorated · '+n('unchanged')+' unchanged · '+n('not_evaluable')+' not evaluable','var(--sky)'));
    $('view-note').textContent = $('partition').selectedOptions[0].textContent +
        ' applies to predictive performance, demographic fairness, group outcomes, and offline diagnostics.';
}
function matrix(caption, m) {
    return table(caption,['Actual class','Predicted 0','Predicted 1'],[['0 · ≤ $50K',...m[0]],['1 · > $50K',...m[1]]]);
}
function predictive() {
    const p=current(), headers=['Metric','Baseline','Mitigated','Signed change','Classification'];
    $('predictive-table').replaceChildren(table('Scores and majority-class reference',headers,
        p.predictive.filter(r=>r.metric!=='log_loss').map(r=>comparisonRow(r,true)),true));
    $('log-loss').replaceChildren(table('Log loss · lower is better',headers,
        p.predictive.filter(r=>r.metric==='log_loss').map(r=>comparisonRow(r)),true));
    $('confusion').replaceChildren(...models.map(n=>matrix(title(n)+' confusion matrix',p.confusion[n])));
}
function fairness() {
    let rows=current().fairness;
    options('fair-scheme',distinct(rows,r=>r.scheme),'All schemes');
    rows=rows.filter(r=>filter('fair-scheme',r.scheme));
    options('fair-comparison',distinct(rows,contrast,k=>k),'All comparisons');
    rows=rows.filter(r=>filter('fair-comparison',contrast(r)));
    options('fair-metric',distinct(rows,r=>r.metric),'All metrics');
    rows=rows.filter(r=>filter('fair-metric',r.metric));
    $('fairness-table').replaceChildren(table(rows.length+' fairness comparisons',
        ['Comparison and metric','Baseline','Mitigated','Signed change','Ideal','Parity distance (B → M)',
         'Parity improvement','Distance reduction','Classification'],
        rows.map(r=>[rowName(r),...paired(r),format(r.delta,type(r),true),String(r.ideal),
            format(r.baseline_parity_distance,type(r))+' → '+format(r.mitigated_parity_distance,type(r)),
            format(r.parity_improvement,type(r),true),r.percent_parity_distance_reduction == null ? title(r.percent_status) :
                number(r.percent_parity_distance_reduction,2)+'%',badge(r.classification)]),true));
}
function groups() {
    let rows=current().groups;
    options('group-scheme',distinct(rows,r=>r.scheme),'All schemes');
    rows=rows.filter(r=>filter('group-scheme',r.scheme));
    options('group-name',distinct(rows,groupName,k=>k),'All groups');
    rows=rows.filter(r=>filter('group-name',groupName(r)));
    options('group-metric',Object.keys(current().groups[0].rates).map(k=>[k,title(k)]),'All outcomes');
    $('group-table').replaceChildren(table('Support and confusion counts',
        ['Group','Total','Actual positives','Actual negatives','Support','Baseline TN / FP / FN / TP','Mitigated TN / FP / FN / TP'],
        rows.map(r=>[groupName(r),r.counts.total.baseline,r.counts.actual_positive.baseline,r.counts.actual_negative.baseline,
            r.support.low_support ? badge('caution') : 'Meets thresholds',
            ...models.map(n=>r.confusion_matrices[n].flat().join(' / '))])));
    $('group-rates').replaceChildren(table('Group outcome rates',['Group','Metric','Baseline','Mitigated','Change','Status'],
        rows.flatMap(r=>Object.entries(r.rates).filter(([k])=>filter('group-metric',k)).map(([k,v])=>
            [groupName(r),title(k),value(v.baseline,'rate'),value(v.mitigated,'rate'),format(v.delta,'rate',true),badge(v.status)]))));
}
function generalization() {
    const family = r => r.category==='predictive' ? 'predictive' : 'fairness';
    const filters = [['predictive','Predictive'],['fairness','Fairness']];
    options('effect-family',filters,'All metrics');
    options('transfer-model',models.map(n=>[n,title(n)]));
    $('transitions').replaceChildren(...filters.map(([key,label])=>{
        const subset=data.effects.filter(r=>family(r)===key);
        return table(label+' transitions',['Validation to test',...states.map(title)],states.map(a=>[title(a),...states.map(b=>{
            const n=subset.filter(r=>r.validation.classification===a && r.test.classification===b).length;
            return element('span',String(n),'badge transition '+(n ? b : ''));
        })]));
    }));
    $('effects').replaceChildren(table('Mitigation effects',
        ['Metric','Validation effect','Test effect','Test minus validation signed effect','Change in favorable effect','Generalization'],
        data.effects.filter(r=>filter('effect-family',family(r))).map(r=>{
            const kind=type(r.test), parity=kind==='ratio'||kind==='difference';
            return [rowName(r),badge(r.validation.classification),badge(r.test.classification),
                format(r.test_minus_validation_signed_effect,kind,true),
                format(parity?r.test_minus_validation_parity_improvement:r.test_minus_validation_favorable_change,kind,true),
                badge(r.classification)];
        })));
    const model=$('transfer-model').value;
    $('transfers').replaceChildren(table(title(model)+' within-model comparisons',
        ['Metric','Validation','Test','Signed change','Favorable change or parity improvement','Classification'],
        data.transfers[model].map(r=>[rowName(r),value(r.validation,type(r)),value(r.test,type(r)),format(r.delta,type(r),true),
            format(r.favorable_change ?? r.parity_improvement,type(r),true),badge(r.classification)])));
}
function diagnostics() {
    const p=current();
    const records=new Map([...p.predictive,...p.fairness,...p.groups].map(r=>[r.id,r]));
    $('diagnostic-policy').textContent='Selection-rate ratios strictly below '+number(data.selection_screen,2)+
        ' are flagged as a descriptive screen. Support requires at least '+data.support.total+' observations, '+
        data.support.actual_positive+' positives, and '+data.support.actual_negative+' negatives.';
    $('deterioration').replaceChildren(table('Comparative deterioration',['Metric','Baseline','Mitigated','Signed change','Status'],
        [...p.predictive,...p.fairness].filter(r=>r.classification==='deteriorated').map(r=>
            [rowName(r),...paired(r),format(r.delta,type(r),true),badge(r.classification)])));
    options('indicator-category',distinct(p.indicators,r=>r.category),'All indicators');
    const selected=p.indicators.filter(r=>filter('indicator-category',r.category));
    $('indicators').replaceChildren(table(selected.length+' absolute indicators',['Record','Indicator','Model','Evidence'],
        selected.map(r=>{
            const record=records.get(r.record_id);
            return [record.group ? groupName(record)+(r.metric?' · '+title(r.metric):'') : rowName(record),
                title(r.category),r.model ? title(r.model) : 'Group or comparison',
                r.reason ? 'Undefined · '+title(r.reason) : r.reasons ? r.reasons.map(title).join(', ') :
                    r.category==='not_evaluable' ? 'Not evaluable' : format(r.value,r.metric==='selection_rate'?'rate':type(record))];
        })));
}
function partition() {overview();predictive();fairness();groups();diagnostics();}
$('partition').addEventListener('change',partition);
['fair-scheme','fair-comparison','fair-metric'].forEach(id=>$(id).addEventListener('change',fairness));
['group-scheme','group-name','group-metric'].forEach(id=>$(id).addEventListener('change',groups));
['effect-family','transfer-model'].forEach(id=>$(id).addEventListener('change',generalization));
$('indicator-category').addEventListener('change',diagnostics);
$('sources').append(element('p','Frozen scientific checkpoint '+data.checkpoint),
    table('Embedded aggregate sources',['Evidence','Repository path','Bytes','SHA-256'],
        Object.entries(data.sources).map(([k,r])=>[k,r.path,r.bytes,r.sha256])));
partition();
generalization();
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    print(json.dumps(run(), sort_keys=True))


if __name__ == '__main__':
    main()
