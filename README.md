
# ⚖️ Analyzing Bias in a Machine Learning Model

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![Fairlearn](https://img.shields.io/badge/Fairlearn-0.12.0-6750A4)
![Pandas](https://img.shields.io/badge/Pandas-2.2.3-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-648%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Project-Completed-success)

An end-to-end responsible machine learning project focused on identifying, evaluating and mitigating algorithmic bias in income classification models using fairness-aware machine learning techniques.

Developed as part of the **Machine Learning with Python Internship at SmartED Innovations**.

---

## 📌 Overview

Machine learning models can achieve strong predictive performance while producing unequal outcomes across demographic groups.

This project investigates algorithmic fairness using the UCI Adult Income dataset. It establishes a logistic regression baseline, evaluates demographic and intersectional disparities, applies training-stage bias mitigation through sample reweighing, and analyzes the resulting fairness–performance trade-offs.

The project also incorporates protected-test validation, reproducible scientific workflows and interactive offline monitoring dashboards.

Rather than treating fairness as a single numerical score, this project examines multiple fairness criteria and acknowledges the trade-offs between competing objectives.

---

## 🎯 Project Objectives

- Identify potential sources of algorithmic bias.
- Establish a reproducible classification baseline.
- Evaluate demographic and intersectional fairness.
- Implement training-stage bias mitigation.
- Compare baseline and mitigated predictive performance.
- Analyze fairness–performance trade-offs.
- Evaluate generalization on a protected test partition.
- Develop interactive fairness and monitoring dashboards.
- Document scientific findings, limitations and reproducibility requirements.

---

## ✨ Project Highlights

| Component | Achievement |
|---|---:|
| Dataset observations | 48,842 |
| Encoded model features | 99 |
| Predictive metrics | 10 |
| Fairness comparisons | 43 |
| Demographic and intersectional groups | 17 |
| Scientific visualizations | 21 |
| Interactive dashboards | 2 |
| Scientific tests passed | 628 |
| Presentation tests passed | 20 |
| Technical project report | 25 pages |
| Test-set statistical parity gap reduction | 43.23% |

---

## 📂 Dataset

The project uses the **UCI Adult Income Dataset**, also known as the Census Income dataset.

| Attribute | Description |
|---|---|
| Source | UCI Machine Learning Repository |
| Total observations | 48,842 |
| Problem type | Binary classification |
| Prediction target | Annual income |
| Negative class | Income ≤ $50,000 |
| Positive class | Income > $50,000 |
| Sensitive attributes | Sex and race |
| Fairness analysis | Demographic and intersectional |
| Dataset license | CC BY 4.0 |

### Dataset Source

[UCI Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult)

DOI: [10.24432/C5XW20](https://doi.org/10.24432/C5XW20)

### Dataset Partitioning

A group-aware partitioning strategy was implemented to reduce leakage associated with repeated predictor profiles.

| Partition | Observations | Unique predictor profiles |
|---|---:|---:|
| Training | 31,259 | 25,093 |
| Validation | 7,815 | 6,345 |
| Protected test | 9,768 | 7,798 |
| Total observations | 48,842 | — |

All observations were preserved. Exact duplicate records were not simply discarded.

Sensitive attributes were retained for fairness auditing and mitigation but excluded from the model's predictor inputs.

For additional information, see the [Dataset Documentation](docs/DATASET.md).

---

## 🔍 Exploratory Data Analysis

Exploratory data analysis was conducted to understand the dataset's structure, demographic representation, target distribution and potential sources of bias.

The analysis includes:

- Missing-value distribution.
- Target-class distribution.
- Demographic representation.
- Group-specific positive outcome rates.
- Numerical and categorical feature distributions.
- Feature–target relationships.
- Potential proxy associations.
- Duplicate and repeated predictor-profile analysis.

### Target Distribution

![Target Distribution](outputs/figures/eda_target_distribution.png)

### Sensitive Attribute Distribution

![Sensitive Attribute Distribution](outputs/figures/eda_sensitive_distribution.png)

### Group-wise Positive Outcome Rates

![Group Positive Rates](outputs/figures/eda_group_positive_rates.png)

The exploratory analysis provides context for interpreting downstream disparities. Observed associations do not establish causal discrimination.

Additional visualizations are available in the [Figures Directory](outputs/figures/).

---

## ⚙️ Data Preprocessing

A reproducible preprocessing pipeline was implemented using Scikit-learn.

### Numerical Features

- Age
- Capital gain
- Capital loss
- Hours per week

Numerical preprocessing includes median imputation and standardization.

### Categorical Features

- Workclass
- Education
- Marital status
- Occupation
- Relationship
- Native country

Categorical preprocessing includes constant-value imputation and one-hot encoding with unknown-category handling.

### Leakage Prevention

- Group-aware dataset partitioning.
- Training-only preprocessing fit.
- Consistent transformation across all partitions.
- Exclusion of sensitive attributes from predictor inputs.
- Exclusion of sampling weights, redundant education encoding and provenance fields.
- Protected-test evaluation after methodology selection.

The final preprocessing pipeline produces **99 encoded features**.

---

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[UCI Adult Income Dataset] --> B[Data Acquisition and Validation]
    B --> C[Exploratory Data Analysis]
    C --> D[Group-Aware Dataset Partitioning]
    D --> E[Training-Only Preprocessing]
    E --> F[Baseline Logistic Regression]
    E --> G[Training Sample Reweighing]
    G --> H[Mitigated Logistic Regression]
    F --> I[Predictive and Fairness Evaluation]
    H --> I
    I --> J[Fairness-Performance Comparison]
    J --> K[Protected-Test Validation]
    K --> L[Offline Monitoring]
    K --> M[Scientific Reports]
    L --> N[Interactive Dashboards]
    M --> N
```

---

## 🤖 Machine Learning Models

Two logistic regression models were developed under a controlled experimental framework.

| Model | Description |
|---|---|
| Baseline model | Conventional logistic regression |
| Mitigated model | Logistic regression trained using fairness-aware sample weights |

Both models use the same preprocessing pipeline, estimator configuration and classification threshold.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Regularization | L2 |
| C | 1.0 |
| Solver | lbfgs |
| Maximum iterations | 1000 |
| Random state | 42 |
| Decision threshold | 0.5 |

Maintaining a consistent model configuration allows the effect of training-stage reweighing to be evaluated without introducing unrelated model changes.

---

## ⚖️ Bias and Fairness Analysis

Fairness evaluation was conducted across:

- Sex-based demographic groups.
- Race-based demographic groups.
- Intersectional groups formed by sex and race.

### Fairness Metrics

| Metric | Description |
|---|---|
| Selection Rate | Proportion of positive predictions |
| Statistical Parity Difference | Difference in positive prediction rates |
| Disparate Impact Ratio | Ratio of group selection rates |
| Equal Opportunity Difference | Difference in true positive rates |
| False Positive Rate Difference | Difference in false positive rates |
| Equalized Odds Difference | Disparity in group-specific error rates |

Multiple fairness metrics were evaluated because improvements under one fairness definition do not necessarily imply improvements under another.

---

## 🛡️ Bias Mitigation

### Training-Stage Reweighing

Bias mitigation was implemented by assigning sample weights according to the joint distribution of sensitive-group membership and target labels.

The reweighing formulation is:

$$
w(a,y)=\frac{N_a N_y}{N N_{a,y}}
$$

Where:

- $N$ is the total number of training observations.
- $N_a$ is the number of observations belonging to group $a$.
- $N_y$ is the number of observations with target label $y$.
- $N_{a,y}$ is the number of observations belonging to both group $a$ and label $y$.

### Training Sample Weights

| Group | Target | Sample weight |
|---|---:|---:|
| Female | 0 | 0.853995 |
| Female | 1 | 2.190613 |
| Male | 0 | 1.092643 |
| Male | 1 | 0.787685 |

Weights were calculated exclusively from training data.

Validation and protected-test observations remained unweighted.

The mitigation strategy changes the influence of training observations without introducing synthetic records or altering the original target labels.

---

## 📊 Model Performance

The following results were obtained on the protected test partition.

| Metric | Baseline | Mitigated |
|---|---:|---:|
| Accuracy | 84.86% | 84.22% |
| Balanced Accuracy | 75.67% | 73.74% |
| Precision | 73.06% | 73.19% |
| Recall | 58.07% | 53.66% |
| Specificity | 93.27% | 93.82% |
| F1-Score | 64.71% | 61.92% |
| ROC-AUC | 0.8998 | 0.8955 |
| Average Precision | 0.7568 | 0.7456 |
| Log Loss | 0.3274 | 0.3355 |
| Majority-Class Accuracy | 76.10% | 76.10% |

### Predictive Performance Comparison

![Predictive Performance](outputs/figures/final_predictive_comparison.png)

### Confusion Matrix Results

| Outcome | Baseline | Mitigated |
|---|---:|---:|
| True negatives | 6,933 | 6,974 |
| False positives | 500 | 459 |
| False negatives | 979 | 1,082 |
| True positives | 1,356 | 1,253 |

The mitigated model maintained comparable overall predictive performance but exhibited reduced recall and increased false negatives.

---

## 📈 Fairness–Performance Trade-offs

### Sex-Based Fairness Results

The following results compare female and male groups on the protected test partition.

| Fairness metric | Baseline | Mitigated |
|---|---:|---:|
| Statistical Parity Difference | -0.1654 | -0.0939 |
| Disparate Impact Ratio | 0.3244 | 0.5451 |
| Equal Opportunity Difference | -0.0567 | +0.1388 |
| False Positive Rate Difference | -0.0708 | -0.0255 |
| Equalized Odds Difference | 0.0708 | 0.1388 |

### Statistical Parity Gap Reduction

**43.23% reduction in the magnitude of the female–male statistical parity gap**, accompanied by an approximately **0.63 percentage-point reduction in accuracy**.

### Fairness Comparison

![Fairness Comparison](outputs/figures/final_fairness_comparison.png)

### Key Observations

- Demographic parity improved.
- The disparate impact ratio moved closer to parity.
- The false positive rate gap narrowed.
- Equal opportunity disparity increased and changed direction.
- Equalized odds disparity worsened.
- Overall classification recall decreased.

The mitigation strategy improved several fairness measures, but it did not achieve universal fairness improvement.

---

## 🔬 Intersectional Fairness Analysis

Evaluating sensitive attributes independently can conceal disparities affecting individuals who belong to multiple demographic groups.

The project therefore evaluates intersectional groups formed by sex and race.

![Intersectional Fairness](outputs/figures/comparison_intersectional_fairness.png)

The protected-test analysis identified improvements in some intersectional demographic parity measures alongside deterioration in certain error-rate disparities.

Low-support groups were explicitly flagged to avoid overinterpreting unstable estimates.

---

## 🧪 Final Validation and Generalization

The mitigation strategy was evaluated across independent validation and protected-test partitions.

| Evaluation outcome | Validation | Protected test |
|---|---:|---:|
| Fairness comparisons | 43 | 43 |
| Improved comparisons | 34 | 31 |
| Deteriorated comparisons | 5 | 12 |
| Unchanged comparisons | 4 | 0 |
| Sex-based parity gap reduction | 45.02% | 43.23% |

Of the 34 fairness comparisons that improved on validation data, 28 also improved on protected-test data.

This corresponds to an **82.35% descriptive reproduction rate** for the validation improvements.

![Generalization Summary](outputs/figures/final_generalization_summary.png)

These counts are descriptive comparisons across overlapping metrics, not a statistically independent or universal fairness score.

---

## 📡 Offline Model Monitoring

An offline monitoring workflow was implemented to summarize predictive performance, demographic disparities and diagnostic indicators.

Monitoring components include:

- Predictive performance tracking.
- Group-level selection and error rates.
- Fairness indicator evaluation.
- Low-support group diagnostics.
- Validation-to-test comparison.
- Fairness deterioration identification.

The monitoring workflow evaluates fixed experimental partitions. It does not implement live production monitoring, real-time alerting or temporal drift detection.

---

## 🖥️ Interactive Dashboards

The project includes two self-contained HTML dashboards that present the scientific results without requiring a running web server.

| Dashboard | Description |
|---|---|
| Final Showcase Dashboard | Comprehensive project findings and fairness comparisons |
| Monitoring Dashboard | Offline monitoring indicators and diagnostic summaries |

### Dashboard Preview

![Dashboard Preview 1](outputs/screenshots/ml-bias-dashboard1.webp)

![Dashboard Preview 2](outputs/screenshots/ml-bias-dashboard2.webp)

![Dashboard Preview 3](outputs/screenshots/ml-bias-dashboard3.webp)

### Dashboard Files

- [Final Showcase Dashboard](outputs/reports/final_showcase_dashboard.html)
- [Offline Monitoring Dashboard](outputs/reports/monitoring_dashboard.html)

Download or clone the repository and open the HTML files in a local browser for the interactive experience.

---

## ✅ Testing and Validation

The project was validated using automated scientific and presentation tests.

| Test category | Passed |
|---|---:|
| Scientific implementation | 628 |
| Presentation and showcase | 20 |
| Total | 648 |

Testing covered:

- Dataset validation.
- Group-aware partitioning.
- Preprocessing consistency.
- Model training and evaluation.
- Fairness metric calculations.
- Bias mitigation.
- Comparative analysis.
- Protected-test validation.
- Offline monitoring.
- Dashboard generation and input validation.

These results represent the accepted development checkpoints before the curated public release. A complete scientific test rerun may require the original private artifacts and datasets.

---

## 📁 Project Structure

```text
ml-bias-analysis/
│
├── artifacts/
│   ├── models/
│   └── preprocessing/
│
├── configs/
│   └── config.json
│
├── docs/
│   ├── DATASET.md
│   ├── METHODOLOGY.md
│   ├── MODEL_CARD.md
│   ├── REPRODUCIBILITY.md
│   ├── FINAL_REPORT_EVIDENCE.md
│   └── Hasan_Mohamed_Analyzing_Bias_Project_Report.pdf
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── reports/
│   └── screenshots/
│
├── scripts/
│
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── splitter.py
│   ├── preprocessing.py
│   ├── baseline_model.py
│   ├── fairness.py
│   ├── mitigation.py
│   ├── comparison_runner.py
│   ├── final_validation_runner.py
│   ├── monitoring_runner.py
│   ├── showcase_dashboard.py
│   └── ...
│
├── tests/
├── .gitattributes
├── .gitignore
├── PUBLIC_RELEASE.md
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/hasanmd-08/ml-bias-analysis.git
cd ml-bias-analysis
```

### 2. Create a Virtual Environment

```cmd
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 4. Install Dependencies

```cmd
python -m pip install -r requirements-lock.txt
```

Python 3.11 is recommended.

### 5. Explore the Dashboards

```cmd
start "" "outputs\reports\final_showcase_dashboard.html"
```

```cmd
start "" "outputs\reports\monitoring_dashboard.html"
```

No API server or external dashboard service is required.

### 6. Review Scientific Reproducibility

Refer to:

- [Reproducibility Guide](docs/REPRODUCIBILITY.md)
- [Methodology](docs/METHODOLOGY.md)
- [Public Release Information](PUBLIC_RELEASE.md)

This repository is a curated public release rather than the complete private scientific development workspace.

The original datasets, frozen record-level split assignments and identifier-bearing data-quality report are excluded.

Consequently, the complete historical training and evaluation workflow cannot be reproduced directly from a fresh clone alone.

Published fitted artifacts should only be loaded from trusted sources.

---

## 🛠️ Tools and Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy |
| Scientific computing | SciPy |
| Machine learning | Scikit-learn |
| Responsible AI | Fairlearn |
| Data visualization | Matplotlib |
| Artifact persistence | Joblib |
| Interactive dashboards | HTML, CSS, JavaScript |
| Automated testing | Pytest |
| Development environment | VS Code |
| Version control | Git, GitHub |

---

## 📄 Project Documentation

| Document | Description |
|---|---|
| [Project Report](docs/Hasan_Mohamed_Analyzing_Bias_Project_Report.pdf) | Comprehensive 25-page technical report |
| [Dataset Documentation](docs/DATASET.md) | Dataset characteristics and preparation |
| [Methodology](docs/METHODOLOGY.md) | Experimental design and evaluation methodology |
| [Model Card](docs/MODEL_CARD.md) | Model behavior, intended use and limitations |
| [Reproducibility Guide](docs/REPRODUCIBILITY.md) | Scientific reproduction requirements |
| [Final Report Evidence](docs/FINAL_REPORT_EVIDENCE.md) | Supporting scientific evidence |
| [Public Release Information](PUBLIC_RELEASE.md) | Publication scope and excluded artifacts |

---

## ⚠️ Limitations

- The Adult dataset represents historical census-derived observations.
- Observational disparities do not establish causal discrimination.
- Excluding sensitive attributes does not eliminate potential proxy bias.
- Demographic parity and error-rate fairness objectives can conflict.
- Reweighing primarily targets sex-based disparities.
- Low-support intersectional groups may produce unstable estimates.
- Reported fairness comparisons are descriptive rather than causal or inferential.
- Monitoring is offline rather than a live production service.
- The model is an educational research artifact and is not intended for real-world employment, lending or other high-stakes decisions.
- The curated public release excludes record-level scientific artifacts.

---

## 🔮 Future Improvements

- Compare additional preprocessing, in-processing and post-processing mitigation techniques.
- Investigate fairness-constrained optimization.
- Incorporate uncertainty estimation for subgroup fairness metrics.
- Explore additional datasets and demographic dimensions.
- Evaluate fairness under distribution shift.
- Investigate intersectional mitigation strategies.
- Extend offline monitoring into a production-oriented monitoring framework.
- Develop more comprehensive fairness and performance optimization experiments.

---

## 🎓 Key Learning Outcomes

Through this project, I developed practical experience in:

- Responsible AI and algorithmic fairness.
- Demographic and intersectional bias analysis.
- Leakage-aware experimental design.
- Fairness-aware machine learning.
- Training-stage sample reweighing.
- Multi-metric model evaluation.
- Scientific reproducibility and validation.
- Offline monitoring and diagnostic reporting.
- Interactive dashboard development.
- Automated testing and technical documentation.

---

## 📚 References

1. Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository.  
   https://doi.org/10.24432/C5XW20

2. Kamiran, F. and Calders, T. (2012). Data preprocessing techniques for classification without discrimination.  
   https://doi.org/10.1007/s10115-011-0463-8

3. Fairlearn Documentation.  
   https://fairlearn.org/

4. Scikit-learn Documentation.  
   https://scikit-learn.org/

---

## 📝 Public Release and Dataset Attribution

The UCI Adult dataset is attributed to its original contributors and is distributed under the Creative Commons Attribution 4.0 International license.

The dataset license does not constitute a license for the project's source code. No separate source-code license has been assigned.

The original record-level split assignments, raw and processed datasets, and identifier-bearing data-quality report are intentionally excluded from this public repository.

Historical references to these artifacts describe private scientific provenance rather than publicly available files.

The complete project deliverables were prepared separately for internship evaluation.

For more details, see [PUBLIC_RELEASE.md](PUBLIC_RELEASE.md).

---

## 👨‍💻 Author

**Hasan Mohamed**

Aspiring Machine Learning Engineer | Artificial Intelligence & Data Science Enthusiast

Developed as part of the Machine Learning with Python Internship at SmartED Innovations.

## 🤝 Connect

[![GitHub](https://img.shields.io/badge/GitHub-hasanmd--08-181717?logo=github&logoColor=white)](https://github.com/hasanmd-08)
[![Kaggle](https://img.shields.io/badge/Kaggle-hasan555-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/hasan555)

---

⭐ If you find this project useful, consider starring the repository.
