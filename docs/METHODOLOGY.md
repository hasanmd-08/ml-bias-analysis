# Scientific methodology

## Frozen experimental design

1. Normalize and validate the UCI Adult schema and binary target while preserving all observations and source provenance.
2. Allocate whole predictor profiles with the V2.1 proportional group-aware 64/16/20 split at seed 42. Use training for EDA, fitting, and learned preprocessing. Validation is for development evaluation, with the protected test reserved until methods and the threshold are frozen.
3. Fit numerical median imputation and StandardScaler on training. Fill missing categorical values with `Missing`, one-hot encode the train vocabulary, and ignore unseen categories during transform. Preserve the order of the 99 sparse float64 features.
4. Fit matched L2 logistic regressions using `lbfgs`, `C=1.0`, `tol=1e-4`, `max_iter=1000`, an intercept, no class weighting, and seed 42. The baseline uses unit weights. The mitigated fit applies only training weights. Use threshold 0.50, assigning ties to class 1.
5. For a given evaluation partition, supply both frozen estimators with the same transformation. Evaluate using unweighted observed-sample counts and scores.

The Kamiran–Calders weight for sex group \(a\) and label \(y\) is `w(a,y) = N_a × N_y / (N × N_ay)`. Here `N_a` and `N_y` are the training marginals, `N_ay` is the observed joint training count, and `N` is training size. All four cells are positive, and the mean training weight is one within the accepted verification tolerance. This produces weighted empirical sex-by-label independence without altering or removing records. [Weighting contract and diagnostics](../outputs/metrics/mitigation_summary.json)

## Predictive and fairness metrics

Confusion matrices use actual classes as rows, predicted classes as columns, and label order `[0, 1]`. The ten predictive measures are accuracy, balanced accuracy, precision, recall, specificity, F1, ROC AUC, average precision, log loss, and a majority-class accuracy reference. Log loss is lower-is-better. The reference is the share of the majority actual class and is independent of the two fitted models.

The audit includes sex, race, and all observed Sex × Race groups. Directional comparisons use Female versus Male and each non-White race category versus White, with Black versus White as the primary race contrast. Differences are comparison minus reference. The selection-rate ratio is comparison divided by reference. Equal opportunity is the signed TPR difference, and the directional equalized-odds difference is the maximum of the absolute TPR and FPR gaps.

Between-group measures use the full grouping scheme. They include selection-rate max–min difference and min/max ratio, max–min TPR and FPR differences, the larger of the two error-rate differences, and the smaller of their respective min/max ratios. Fairlearn cross-checks defined, equivalent statistics. Undefined quantities retain their mathematical status and display as null. Low support means fewer than 30 observations, 10 actual positives, or 10 actual negatives. These thresholds flag descriptive uncertainty and preserve categories.

## Comparisons, monitoring, and generalization

Signed changes are mitigated minus baseline. For a difference, parity distance is the absolute metric value. For a ratio, it is the absolute distance from one. Positive baseline-minus-mitigated distance indicates improvement, and the absolute comparison tolerance is `1e-12` with zero relative tolerance. Percentage distance reduction requires meaningful baseline distance. Predictive change uses the metric's favorable direction, including lower log loss.

Offline monitoring annotates comparative deterioration, ratios strictly below 0.80, remaining distance from parity, low support, zero selection rates, and undefined outcomes. The ratio threshold is a descriptive screen. Diagnostic counts overlap across comparison types.

The protected-test analysis compares each frozen model from validation to test, the two models on test, and the validation and test mitigation effects. Descriptive transition categories distinguish reproduced improvements, reversed improvements, persisted and reversed deteriorations, effects not reproduced, new observed movements, unchanged effects, and unevaluable comparisons. This workflow preserves unfavorable and undefined results and makes no significance or deployment claims. [Comparison](../outputs/metrics/comparison_summary.json) · [Monitoring](../outputs/metrics/monitoring_summary.json) · [Protected test](../outputs/metrics/final_validation_summary.json)
