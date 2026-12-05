# Dataset and attribution

The UCI Adult dataset, also called Census Income, was extracted from the 1994 Census database. The target is whether reported annual income exceeds $50,000. Project loaders normalize source label punctuation and map `<=50K` to **0** and `>50K` to **1**. The authenticated data-quality report records **32,561** observations from `adult.data`, **16,281** from `adult.test`, and **48,842** preserved observations in total. Source filenames indicate acquisition provenance. The frozen project partitions were assigned across the pooled observations. [Data-quality aggregate](../outputs/metrics/data_quality_report.json) · [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)

| Role | Fields |
|---|---|
| Numeric predictors | `age`, `capital-gain`, `capital-loss`, `hours-per-week` |
| Categorical predictors | `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `native-country` |
| Sensitive audit dimensions | `sex` and `race`. Sex also supplies the mitigation weights during training. |
| Retained audit fields outside model predictors | `fnlwgt`, `education-num`, `record_id`, `source_file`, `source_row_number` |
| Binary target | `income` |

The accepted group-aware V2.1 allocation keeps identical predictor profiles in one partition, including repeated observations and profiles with conflicting labels. Train-only preprocessing median-imputes and scales numeric predictors and fills missing categorical values with `Missing` before one-hot encoding. Unknown categories are ignored at transform time. The project uses unweighted observed-sample evaluation rather than Census sampling weights.

| Partition | Observations | Distinct profiles | Actual negatives | Actual positives |
|---|---:|---:|---:|---:|
| Training | 31,259 | 25,093 | 23,779 | 7,480 |
| Development validation | 7,815 | 6,345 | 5,943 | 1,872 |
| Protected test | 9,768 | 7,798 | 7,433 | 2,335 |

Sources for the table are `split_summary.target_sizes` and `balance.partitions`, `preprocessing_summary.input.observed.targets`, `comparison_summary.evaluation_contract.population`, and `final_validation_summary.protected_test.population`.

## License and citation

The authoritative UCI Adult page lists **Creative Commons Attribution 4.0 International (CC BY 4.0)**, consistent with the accepted acquisition manifest. UCI describes sharing and adaptation with appropriate credit. Cite **Becker, B., & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. DOI 10.24432/C5XW20.** If dataset material is ever redistributed, credit the source and license and identify project changes such as normalized labels and the new partition assignment. D01 did not include any dataset in a distribution. Exact submission contents remain an owner decision for D02/D03. [UCI dataset and license](https://archive.ics.uci.edu/dataset/2/adult) · [Dataset DOI](https://doi.org/10.24432/C5XW20) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Acquisition manifest](../outputs/metrics/data_manifest.json)
