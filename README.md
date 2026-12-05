# Beyond Accuracy — Bias Analysis & Mitigation

**Curated public snapshot.** Explore the completed project through the [public release guide](PUBLIC_RELEASE.md), the [comprehensive PDF report](docs/Hasan_Mohamed_Analyzing_Bias_Project_Report.pdf), and the published aggregate evidence. The development history, dataset records, and per-record split assignments stay private. The public files support evidence review. Full scientific reproduction requires the original verified inputs and historical checkpoints.

**UCI Adult Income · Logistic Regression · Training-only Reweighing**

This SmartED Innovations Machine Learning with Python minor project asks whether sex-based reweighing reduces observed selection disparity in a frozen income classifier, what happens to its error rates and predictive performance, and which changes recur on a protected test partition.

Reweighing reduced the absolute Female–Male selection gap by **45.02% on development validation** and **43.23% on protected test**. On test, accuracy declined from **84.86% to 84.22%**, and recall from **58.07% to 53.66%**. Precision and specificity improved. The Female–Male true positive rate gap crossed zero and widened in absolute terms, while equalized odds deteriorated by the difference measure. The intervention improved important selection metrics while leaving substantial residual disparities.

## Explore the results

Download or open [the standalone showcase HTML](outputs/reports/final_showcase_dashboard.html) directly in a local browser with JavaScript enabled. It works offline and offers a validation/test selector, prediction and confusion tables, fairness and demographic filters, generalization matrices, and diagnostic indicators. The [original monitoring dashboard](outputs/reports/monitoring_dashboard.html) is a separate static view of development-validation diagnostics.

### Dashboard showcase

Open the [showcase HTML](outputs/reports/final_showcase_dashboard.html) with JavaScript enabled in a local browser. Use the partition selector to switch between development validation and protected test, and the demographic controls to filter comparisons. An internet connection and local server are unnecessary. The screenshots below show the validation view.

| Executive overview | Predictive performance | Demographic fairness |
|---|---|---|
| [![Executive overview screenshot](outputs/screenshots/ml-bias-dashboard1.webp)](outputs/screenshots/ml-bias-dashboard1.webp) | [![Predictive performance screenshot](outputs/screenshots/ml-bias-dashboard2.webp)](outputs/screenshots/ml-bias-dashboard2.webp) | [![Demographic fairness screenshot](outputs/screenshots/ml-bias-dashboard3.webp)](outputs/screenshots/ml-bias-dashboard3.webp) |

| Protected-test metric | Baseline | Reweighed |
|---|---:|---:|
| Accuracy | 84.86% | 84.22% |
| Balanced accuracy | 75.67% | 73.74% |
| Precision | 73.06% | 73.19% |
| Recall | 58.07% | 53.66% |
| Specificity | 93.27% | 93.82% |
| F1 | 64.71% | 61.92% |
| ROC AUC | 0.8998 | 0.8955 |
| Average precision | 0.7568 | 0.7456 |
| Log loss | 0.3274 | 0.3355 |
| Majority-class accuracy reference | 76.10% | 76.10% |

![Baseline and reweighed predictive results on validation and protected test, with log loss shown separately](outputs/figures/final_predictive_comparison.png)

On protected test, the signed Female–Male selection gap moved from **−16.54 to −9.39 percentage points**, and the TPR gap from **−5.67 to +13.88 points**. The equalized-odds difference increased from **7.08 to 13.88 points**. The Sex × Race selection-rate difference fell from **28.37 to 20.07 points**, while its equalized-odds difference grew from **41.67 to 55.56 points**. Four test intersections had low support.

Of 43 overlapping fairness comparisons, **34 improved on validation** and **31 improved on test**, while **12 deteriorated on test**. **28 of the 34 validation improvements** reproduced descriptively. These counts summarize metric movements, including overlapping views of the same groups.

![Separate validation-to-test transition matrices for predictive and fairness comparisons](outputs/figures/final_generalization_summary.png)

## Experimental workflow

| Frozen partition | Observations | Distinct predictor profiles | Role |
|---|---:|---:|---|
| Training | 31,259 | 25,093 | Fit the preprocessor and both classifiers |
| Development validation | 7,815 | 6,345 | Evaluate and document the frozen comparison |
| Protected test | 9,768 | 7,798 | Final evaluation after methods and threshold were fixed |

The project pools the two source files, preserves all 48,842 observations and source provenance, and separates whole predictor profiles using the approved V2.1 group-aware 64/16/20 allocation with seed 42. Ten predictors become 99 ordered features through train-only median imputation and scaling for numeric fields, and constant missing-value imputation plus one-hot encoding for categorical fields.

Both classifiers use the same L2 logistic-regression configuration and threshold 0.50. The baseline fit is unweighted. The mitigated fit weights the four training sex-by-label cells according to Kamiran–Calders reweighing. Neither sex nor race is used as a predictor, and held-out evaluation is unweighted. Fairness uses reference-oriented and between-group metrics with Fairlearn cross-checks.

## Repository and reproducibility

| Path | Purpose |
|---|---|
| `src/`, `tests/` | Scientific implementations, integrity checks, and focused tests |
| `configs/` | Approved analysis configuration |
| `outputs/metrics/` | Frozen aggregate evidence |
| `outputs/figures/` | Original scientific figures |
| `outputs/reports/` | Offline monitoring and interactive showcase |
| `docs/` | Dataset, model card, methodology, reproducibility, and evidence register |

The accepted environment is Python 3.11.9 with NumPy, pandas, SciPy, scikit-learn, Fairlearn, Matplotlib, joblib, and pytest. For source review in a fresh Windows CMD environment, create a virtual environment with Python 3.11.9, install the pinned `requirements-lock.txt`, and run `pip check`. The HTML viewer itself needs only a browser.

Controlled scientific runners require historical development checkpoints and frozen inputs. This snapshot supports aggregate and figure verification using the published fingerprints, while end-to-end scientific execution requires the original controlled environment. Use the [reproducibility guide](docs/REPRODUCIBILITY.md) to verify the existing aggregates, source state, and figure manifests before considering any separately authorized execution. The existing showcase opens directly and needs no regeneration. Additional documentation includes the [model card](docs/MODEL_CARD.md), [methodology](docs/METHODOLOGY.md), [dataset and attribution](docs/DATASET.md), and [quantitative evidence register](docs/FINAL_REPORT_EVIDENCE.md).

## Limitations and future work

This is an educational evaluation of historical census-income labels and a fixed split. Sensitive-attribute exclusion does not eliminate proxy relationships. Small intersectional groups produce unstable estimates, and selection parity and error-rate parity can move in opposing directions. These findings establish no causal effect, statistical significance, legal compliance, or deployment readiness. Future work could assess uncertainty and other mitigation strategies under a new predeclared evaluation plan without using this protected test for tuning.

**Dataset citation.** Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5XW20](https://doi.org/10.24432/C5XW20). [UCI dataset and license](https://archive.ics.uci.edu/dataset/2/adult).

**Mitigation reference.** Kamiran, F., & Calders, T. (2012). *Data preprocessing techniques for classification without discrimination*. [DOI 10.1007/s10115-011-0463-8](https://doi.org/10.1007/s10115-011-0463-8).
