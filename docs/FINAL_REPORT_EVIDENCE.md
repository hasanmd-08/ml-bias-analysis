# Final report evidence register

## Project and interpretation

SmartED Innovations' Machine Learning with Python minor project evaluates whether training-only sex-based reweighing changes selection and error disparities in a UCI Adult income classifier. It compares two matched, frozen logistic regressions on development validation and protected test. Report favorable and unfavorable movements together. The experiment describes these data and models without establishing causality, statistical significance, legal compliance, universal fairness, or deployment readiness.

## Design and model evidence

| Stage | Evidence | Source field |
|---|---|---|
| Acquisition and validation | 48,842 observations preserved. The two UCI source files have 32,561 and 16,281 observations. | `data_quality_report.dataset` |
| Allocation | Training 31,259/25,093, validation 7,815/6,345, protected test 9,768/7,798 (observations/distinct profiles). V2.1, 64/16/20, seed 42. | `split_summary.target_sizes`, `balance.partitions` |
| Preprocessing | Ten predictors yield 99 ordered features. Training missing counts are 1,826 workclass, 1,833 occupation, and 551 native-country, with 2,355 observations missing at least one predictor. | `preprocessing_summary.input.observed`, `features.observed_widths` |
| Classifiers | L2, `lbfgs`, `C=1.0`, `max_iter=1000`, `tol=1e-4`, intercept enabled, no class weighting, seed 42. Baseline and mitigated iterations were 64 and 69. | `baseline_summary.model_contract`, `mitigation_summary.model_contract`, both `training.iterations` |
| Protected-test contract | 7,433 negatives and 2,335 positives. One shared CSR float64 transformation, zero fits, threshold 0.50 and tie class 1. | FV-01 `protected_test`, `provenance.split_disjointness` |

Training reweighing uses `N_a × N_y / (N × N_ay)`. The mean is one within tolerance. The weighted training positive rate is 23.9291% in each sex group. The following values are rounded from `mitigation_summary.reweighing_diagnostics.joint_counts` and `cell_weights`.

| Sex × label | Actual joint count | Training weight |
|---|---:|---:|
| Female × 0 | 9,231 | 0.853995 |
| Female × 1 | 1,132 | 2.190613 |
| Male × 0 | 14,548 | 1.092643 |
| Male × 1 | 6,348 | 0.787685 |

## Complete predictive comparison

| Metric | Validation baseline | Validation mitigated | Validation delta | Test baseline | Test mitigated | Test delta |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0.846449 | 0.838260 | -0.008189 | 0.848587 | 0.842240 | -0.006347 |
| Balanced accuracy | 0.755233 | 0.740335 | -0.014898 | 0.756730 | 0.737433 | -0.019298 |
| Precision | 0.724000 | 0.708219 | -0.015781 | 0.730603 | 0.731893 | +0.001289 |
| Recall | 0.580128 | 0.552350 | -0.027778 | 0.580728 | 0.536617 | -0.044111 |
| Specificity | 0.930338 | 0.928319 | -0.002019 | 0.932732 | 0.938248 | +0.005516 |
| F1 | 0.644128 | 0.620648 | -0.023480 | 0.647101 | 0.619224 | -0.027877 |
| ROC AUC | 0.901636 | 0.894911 | -0.006725 | 0.899812 | 0.895478 | -0.004334 |
| Average precision | 0.759261 | 0.741314 | -0.017946 | 0.756846 | 0.745634 | -0.011212 |
| Log loss | 0.324950 | 0.336917 | +0.011968 | 0.327430 | 0.335511 | +0.008080 |
| Majority class accuracy | 0.760461 | 0.760461 | +0.000000 | 0.760954 | 0.760954 | +0.000000 |

Metric values are on the unit scale except log loss. Signed changes are mitigated minus baseline. Majority-class accuracy is a reference. The matrices are `[[TN, FP], [FN, TP]]`.

| Partition | Baseline | Mitigated |
| --- | --- | --- |
| Validation | [[5529, 414], [786, 1086]] | [[5517, 426], [838, 1034]] |
| Protected test | [[6933, 500], [979, 1356]] | [[6974, 459], [1082, 1253]] |

## Fairness and generalization

| Comparison | Metric | Validation baseline to mitigated | Test baseline to mitigated | Test classification |
| --- | --- | --- | --- | --- |
| Female vs Male | Selection difference | -16.32 to -8.97 pp | -16.54 to -9.39 pp | Improved |
| Female vs Male | Selection ratio | 0.3370 to 0.5858 | 0.3244 to 0.5451 | Improved |
| Female vs Male | TPR difference | -4.46 to 13.34 pp | -5.67 to 13.88 pp | Deteriorated |
| Female vs Male | FPR difference | -7.07 to -1.81 pp | -7.08 to -2.55 pp | Improved |
| Female vs Male | Equalized-odds difference | 7.07 to 13.34 pp | 7.08 to 13.88 pp | Deteriorated |
| Amer-Indian-Eskimo vs White | Selection difference | -13.66 to -11.74 pp | -10.47 to -6.70 pp | Improved |
| Amer-Indian-Eskimo vs White | Selection ratio | 0.3223 to 0.3989 | 0.4804 to 0.6384 | Improved |
| Amer-Indian-Eskimo vs White | TPR difference | -24.41 to -21.58 pp | -3.52 to 0.87 pp | Improved |
| Amer-Indian-Eskimo vs White | FPR difference | -4.39 to -3.06 pp | -3.59 to -0.48 pp | Improved |
| Amer-Indian-Eskimo vs White | Equalized-odds difference | 24.41 to 21.58 pp | 3.59 to 0.87 pp | Improved |
| Asian-Pac-Islander vs White | Selection difference | 10.71 to 9.27 pp | 3.95 to 2.26 pp | Improved |
| Asian-Pac-Islander vs White | Selection ratio | 1.5317 to 1.4745 | 1.1960 to 1.1222 | Improved |
| Asian-Pac-Islander vs White | TPR difference | 19.18 to 15.85 pp | 9.84 to 6.81 pp | Improved |
| Asian-Pac-Islander vs White | FPR difference | 6.72 to 6.01 pp | 0.86 to -0.27 pp | Improved |
| Asian-Pac-Islander vs White | Equalized-odds difference | 19.18 to 15.85 pp | 9.84 to 6.81 pp | Improved |
| Black vs White | Selection difference | -10.82 to -9.54 pp | -11.28 to -9.87 pp | Improved |
| Black vs White | Selection ratio | 0.4632 to 0.5119 | 0.4402 to 0.4671 | Improved |
| Black vs White | TPR difference | -2.79 to 0.03 pp | -6.74 to -6.78 pp | Deteriorated |
| Black vs White | FPR difference | -4.29 to -3.67 pp | -4.21 to -3.17 pp | Improved |
| Black vs White | Equalized-odds difference | 4.29 to 3.67 pp | 6.74 to 6.78 pp | Deteriorated |
| Other vs White | Selection difference | -14.00 to -13.38 pp | -10.27 to -7.42 pp | Improved |
| Other vs White | Selection ratio | 0.3054 to 0.3150 | 0.4903 to 0.5997 | Improved |
| Other vs White | TPR difference | -32.74 to -29.91 pp | 1.93 to 16.32 pp | Deteriorated |
| Other vs White | FPR difference | -3.82 to -3.96 pp | -4.43 to -3.76 pp | Improved |
| Other vs White | Equalized-odds difference | 32.74 to 29.91 pp | 4.43 to 16.32 pp | Deteriorated |
| Sex between groups | Demographic parity difference | 16.32 to 8.97 pp | 16.54 to 9.39 pp | Improved |
| Sex between groups | Demographic parity ratio | 0.3370 to 0.5858 | 0.3244 to 0.5451 | Improved |
| Sex between groups | TPR difference | 4.46 to 13.34 pp | 5.67 to 13.88 pp | Deteriorated |
| Sex between groups | FPR difference | 7.07 to 1.81 pp | 7.08 to 2.55 pp | Improved |
| Sex between groups | Equalized odds difference | 7.07 to 13.34 pp | 7.08 to 13.88 pp | Deteriorated |
| Sex between groups | Equalized odds ratio | 0.2720 to 0.7704 | 0.2527 to 0.6439 | Improved |
| Race between groups | Demographic parity difference | 24.71 to 22.65 pp | 15.22 to 12.14 pp | Improved |
| Race between groups | Demographic parity ratio | 0.1994 to 0.2136 | 0.3681 to 0.4162 | Improved |
| Race between groups | TPR difference | 51.92 to 45.77 pp | 16.57 to 23.10 pp | Deteriorated |
| Race between groups | FPR difference | 11.10 to 9.97 pp | 5.29 to 3.76 pp | Improved |
| Race between groups | Equalized odds difference | 51.92 to 45.77 pp | 16.57 to 23.10 pp | Deteriorated |
| Race between groups | Equalized odds ratio | 0.2094 to 0.2602 | 0.3474 to 0.4284 | Improved |
| Sex × Race between groups | Demographic parity difference | 39.18 to 35.09 pp | 28.37 to 20.07 pp | Improved |
| Sex × Race between groups | Demographic parity ratio | 0.0000 to 0.0000 | 0.0868 to 0.2048 | Improved |
| Sex × Race between groups | TPR difference | 85.71 to 85.71 pp | 41.67 to 55.56 pp | Deteriorated |
| Sex × Race between groups | FPR difference | 20.35 to 17.70 pp | 11.13 to 10.50 pp | Improved |
| Sex × Race between groups | Equalized odds difference | 85.71 to 85.71 pp | 41.67 to 55.56 pp | Deteriorated |
| Sex × Race between groups | Equalized odds ratio | 0.0000 to 0.0000 | 0.0966 to 0.1600 | Improved |

Differences are signed unless they are equalized odds or between-group measures. Directional ratios preserve their comparison/reference orientation. The primary selection gap reduction was **45.02% on validation** and **43.23% on protected test**. The sex TPR gap crossed zero and widened, and the equalized-odds difference deteriorated on both partitions. On test, accuracy and recall declined while precision and specificity improved. The Black–White TPR and equalized-odds improvements reversed. The Other–White FPR deterioration reversed. Selection-rate improvements left residual disparities, particularly across sex and race intersections.

| Descriptive transition | Predictive | Fairness |
| --- | --- | --- |
| Improvement reproduced | 0 | 28 |
| Improvement reversed | 0 | 6 |
| Deterioration persisted | 7 | 4 |
| Deterioration reversed | 2 | 1 |
| Effect not reproduced | 0 | 0 |
| New observed movement | 0 | 4 |
| Unchanged both | 1 | 0 |
| Not evaluable | 0 | 0 |

| Absolute indicator | Validation | Protected test |
| --- | --- | --- |
| Low support | 7 | 4 |
| Not evaluable | 1 | 0 |
| Remaining parity distance | 43 | 43 |
| Selection ratio below threshold | 14 | 14 |
| Undefined metric | 2 | 0 |
| Zero selection rate | 2 | 0 |
| Total | 69 | 61 |

On test, Female / Amer-Indian-Eskimo, Female / Other, Male / Amer-Indian-Eskimo, and Male / Other had low support. Female / Other also fell below 30 observations. Validation Female / Other had zero selection and undefined precision in both models. Test Female / Other precision was defined. All 342 reported test Fairlearn checks matched. Comparisons overlap and do not constitute a fairness score.

## Original figures for report layout

| Original figure | Caption | Bytes | SHA-256 |
| --- | --- | --- | --- |
| [FV-02](../outputs/figures/final_predictive_comparison.png) | Predictive scores and separately scaled log loss on validation and protected test. | 218589 | `fbeebb91e09fe87389d9e44a754b855c65daa12c476d5e39eedfa70668bc2d33` |
| [FV-03](../outputs/figures/final_fairness_comparison.png) | Representative signed gaps, parity distances, and ratios with support and deterioration flags. | 427379 | `6b1d718d3fd94de45a6aee6450c082e5aadbd7d4c64b061fee4ffc7bb802a6df` |
| [FV-04](../outputs/figures/final_generalization_summary.png) | Separate predictive and fairness matrices of observed validation-to-test effect transitions. | 211334 | `4b8155c33238c7bc628d7548a18bbd563f174d9937477cce7877e3c640f9d719` |

V02 visual review found that some reference lines pass behind numeric annotations in FV-02 and FV-03. Labels remain legible. Keep the originals and their fingerprints in the evidence register.

## Evidence locations and verification

| Evidence | JSON paths |
|---|---|
| [CA-01 · Validation comparison](../outputs/metrics/comparison_summary.json) | `predictive_reproduction`, `predictive_changes`, `fairness`, `fairness_changes`, `figures` |
| [MON-01 · Offline validation diagnostics](../outputs/metrics/monitoring_summary.json) | `counts`, `absolute_indicators`, `group_outcomes`, `policy` |
| [FV-01 · Protected test](../outputs/metrics/final_validation_summary.json) | `predictive_results`, `fairness_assessments`, `test_mitigation`, `generalization`, `diagnostics`, `figures` |
| [Earlier scientific stages](../outputs/metrics/) | `data_quality_report.json`, `split_summary.json`, `preprocessing_summary.json`, `baseline_summary.json`, `mitigation_summary.json` |

The frozen scientific HEAD is `e7ebc08e2fa0d7a9b69872cbc148e3b2606cbf32`. The accepted V01 regression result was 628 passed with 14 third-party deprecation warnings. The authorized V02 run was invoked once and reported no runtime warnings. Its aggregate audit reconstructed count-derived metrics and preserved probability-dependent values from recorded evidence. Report all support cautions and reserve protected test from tuning.
