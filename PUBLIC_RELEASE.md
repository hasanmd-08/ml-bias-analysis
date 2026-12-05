# Public release guide

This curated snapshot presents a completed educational machine-learning project. The [README](README.md), [comprehensive report](docs/Hasan_Mohamed_Analyzing_Bias_Project_Report.pdf), [evidence register](docs/FINAL_REPORT_EVIDENCE.md), and [standalone showcase](outputs/reports/final_showcase_dashboard.html) explain the experiment, the observed trade-offs, and their limitations.

## Scope and provenance

The original development repository and its complete scientific history remain private. The hashes retained in the reports identify historical development checkpoints. They are provenance references, and the associated commits are unavailable in this snapshot.

| Development provenance | Checkpoint |
|---|---|
| Frozen scientific checkpoint | `e7ebc08e2fa0d7a9b69872cbc148e3b2606cbf32` |
| Final private development checkpoint | `793b648268b828d366a17f9681cfd0d47be0d6a5` |

The scientific runners enforce their historical checkpoint, input fingerprint, and output collision safeguards. All integrity checks remain intact. Full end-to-end execution requires the original authorized inputs and checkpoints. To verify the published results, read the [aggregate reports](outputs/metrics/) and compare the original [figure files](outputs/figures/) with their recorded fingerprints. See the [reproducibility guide](docs/REPRODUCIBILITY.md) for details.

The frozen preprocessor and classifiers are educational artifacts. The study does not establish suitability for deployment. The [monitoring dashboard](outputs/reports/monitoring_dashboard.html) and interactive showcase use fixed offline validation and protected-test evidence. They provide no continuous production monitoring or temporal drift evidence.

## Dataset and attribution

Raw and processed records and per-record split assignments are intentionally excluded. The project preserves source observations and provenance in its private workflow, normalizes target labels, and allocates whole predictor profiles across a group-aware training, validation, and protected-test split.

**Citation.** Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. DOI 10.24432/C5XW20. UCI lists the dataset under Creative Commons Attribution 4.0 International. The owner has not selected a source-code license for this snapshot. [Dataset source](https://archive.ics.uci.edu/dataset/2/adult) · [DOI](https://doi.org/10.24432/C5XW20) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Project dataset documentation](docs/DATASET.md)

## Verification evidence

The accepted **628 scientific regression tests** and **20 focused presentation tests** were run in the original development environment and carry forward as separate historical evidence. They were not rerun in the public snapshot.
 ## Additional privacy exclusions The original data_quality_report.json is intentionally excluded because it contains source-record identifiers. It remains preserved in the private development repository and submission archive. References to this report in historical documentation and scientific source code describe private provenance, not an available public artifact.

## Additional privacy exclusions

The original data_quality_report.json is intentionally excluded because it contains source-record identifiers. It remains preserved in the private development repository and submission archive. Historical references describe private provenance, not an available public artifact.
