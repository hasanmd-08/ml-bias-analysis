# Model card · frozen Adult Income classifiers

| Property | Baseline | Mitigated |
|---|---|---|
| Estimator | L2 logistic regression | Same L2 logistic regression |
| Training | Unweighted | Training-only sex-by-income reweighing |
| Preprocessor | Frozen median imputation, scaling, constant categorical imputation, one-hot encoding | Same fitted preprocessor |
| Decision rule | Positive probability ≥ 0.50 | Same rule |
| Fit evidence | One fit, 64 solver iterations | One fit, 69 solver iterations |

Both classifiers use `solver=lbfgs`, `C=1.0`, `tol=1e-4`, `max_iter=1000`, `fit_intercept=True`, `class_weight=None`, and `random_state=42`. The ten predictors comprise age, capital gain and loss, hours per week, workclass, education, marital status, occupation, relationship, and native country. Sex and race remain available for group auditing, and sex supplies the training weights. Sex, race, `fnlwgt`, `education-num`, and provenance fields are excluded from model input. The frozen transformed schema has 99 ordered features.

## Intended use and evaluation

Use these models to study observed-sample trade-offs among income prediction, selection-rate parity, and error-rate parity. The project is suitable for educational discussion and aggregate source review. Individual decision-making, eligibility, screening, ranking, or real-world statistical or compliance assessments are outside its intended use.

Development validation and final protected-test evaluation used the same fixed threshold and unweighted metrics. Protected-test accuracy was **84.86% baseline and 84.22% mitigated**, and recall was **58.07% and 53.66%**. Precision and specificity improved on test. The Female–Male selection-rate gap narrowed from **−16.54 to −9.39 points**, while the TPR gap crossed zero from **−5.67 to +13.88 points**. The sex equalized-odds difference widened from **7.08 to 13.88 points**. The full predictive and group evidence, including all test and validation comparisons, is available in the [evidence register](FINAL_REPORT_EVIDENCE.md).

Historical labels can encode social and measurement bias. Group labels and support are limited to the dataset's observed categories. Small intersections yield unstable rates, and predictive features can proxy excluded attributes. Reweighing addresses training sex-by-label proportions and does not guarantee prediction or error-rate parity. Neither classifier has evidence of suitability for deployment.

Sources include [baseline summary](../outputs/metrics/baseline_summary.json), [mitigation summary](../outputs/metrics/mitigation_summary.json), and [final evaluation](../outputs/metrics/final_validation_summary.json).
