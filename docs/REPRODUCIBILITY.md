# Reproducibility and preservation

## Frozen environment

The scientific checkpoint is `e7ebc08e2fa0d7a9b69872cbc148e3b2606cbf32` (parent `5d76cc77fb8327f08e0c5be84c5111f178cffb3e`). The accepted environment is 64-bit Python 3.11.9 and the 22-package [dependency lock](../requirements-lock.txt), SHA-256 `4ea257cd8da035dd1d605dbf69eb99e9194a238ac475b7ee529759e34507e3e7`. Direct pins are NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, scikit-learn 1.5.2, Fairlearn 0.12.0, Matplotlib 3.9.2, joblib 1.4.2, and pytest 8.3.4.

For a fresh review environment, select a Python 3.11.9 installation, then run from Windows CMD:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip check
```

Use the checked-in lock and verify the exact interpreter patch version. Dataset retrieval and scientific execution are separate controlled operations.

## Verify without reevaluating

1. Inspect the Git checkpoint, parent, and inventory using `git rev-parse HEAD HEAD~1` and `git --no-optional-locks status --short --untracked-files=all`.
2. Compare the following raw-byte SHA-256 digests. For example, use `certutil -hashfile outputs\metrics\final_validation_summary.json SHA256`. This workflow needs no row data or model loading.
3. Check the figure manifests in CA-01 and FV-01, and the MON-02 fingerprint in MON-01. The [evidence register](FINAL_REPORT_EVIDENCE.md) identifies quantitative source sections and the original final figure fingerprints.
4. Open the [showcase HTML](../outputs/reports/final_showcase_dashboard.html) directly. The [monitoring HTML](../outputs/reports/monitoring_dashboard.html) remains the original static validation report.

| Evidence | Bytes | SHA-256 |
|---|---:|---|
| CA-01 · `outputs/metrics/comparison_summary.json` | 389,321 | `bb5320c9565e9986c818ec9e40d59e79f240a98cfe203233f9c31508c44c7a42` |
| MON-01 · `outputs/metrics/monitoring_summary.json` | 160,905 | `f62ec13e95631d48cc118048bdef64eda59bdd2aca84a8558e2b000020b81959` |
| MON-02 · `outputs/reports/monitoring_dashboard.html` | 53,129 | `86040d7f0c9b0d45f062e3f5ce4c8441506aa23edd7a28416156b74439ca86f8` |
| FV-01 · `outputs/metrics/final_validation_summary.json` | 616,656 | `b1b4fdff6f008f4f68367d345100a32b6bf1cc7e19127a1395b88ddef93d9b82` |
| Fitted preprocessor · PA-01 | 6,957 | `51dcc89163eb503527f5c1aa4ef813b2ade9eedf0033598a1ed4ad74da623692` |
| Baseline classifier · BA-01 | 1,647 | `7eae8ef96620b88f90a9d0bd8ec8ee90bf4cff36555f42ed6fe88f2526f44dbd` |
| Mitigated classifier · MA-01 | 1,647 | `3bc427bc00699e9cf4d86754a6c3940ba902fd7af9212985bb0c534ea8493532` |

Git previously warned about LF-to-CRLF conversion for HTML. A normalized Git blob can agree while checkout bytes differ. Compare the raw byte hash before treating a file as the original evidence. Preserve the accepted files and checkout configuration if a mismatch is found.

## Controlled execution history

The approved sequence was frozen split and training EDA → fitted preprocessor → baseline and fairness audit → training-only reweighing → matched validation comparison → offline aggregate monitoring → protected-test evaluation → aggregate showcase. Scientific runners authenticate their historical checkpoints and refuse output collisions. Reopening protected test, refitting, or changing the threshold would require a separate approved workflow. Multi-file scientific publication assumes stable paths and is not crash-atomic.

For an authorized checkout at the frozen scientific checkpoint with an absent showcase destination, the presentation-only command is `.venv\Scripts\python.exe -m src.showcase_dashboard run`. It reads only the three pinned aggregate JSON files and exclusively creates the HTML. Routine viewing uses the existing HTML. No scientific runner is needed.

The accepted V01 regression baseline was **628 passed** with 14 Matplotlib/Pyparsing warnings. The V02 production evaluation ran once and emitted no runtime warnings. D01 separately ran the showcase-focused tests, with **20 passed** and no reported warnings. [Protected-test verification](../outputs/metrics/final_validation_summary.json)
