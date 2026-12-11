# Model-development extension: protocol

Written 28 October 2026, before any extension model was fitted. Version 2 is frozen and unchanged.

## Question

Using only early-information predictors (S2), can a more flexible or more interpretable model, with class weighting and calibration, give better and more trustworthy severity predictions than the Version 2 logistic regression?

## Important caveat

The final test sets (Canada 2022 onward; UK 2024 onward) have already been used in Versions 1 and 2. They are therefore not untouched. To limit further optimism:

- **All choices are made on training-period data only.** This covers model family, hyperparameters, class weighting and calibration method. Each country's selection script loads only its training years.
- **The selection is saved and locked before testing.** The selection file and its SHA-256 checksum are recorded before any test-period record is read.
- **The test sets are evaluated once,** for the selected model and the Version 2 baseline. Results for the other candidates are reported only as descriptive, and are never used to change the selection.

## Data and predictors

- **Canada:** S2, 12 variables, label y_main. Training years 2014–2021.
- **UK commercial vessels:** S2, 12 variables, label y_vs. Training years 2020–2023.

## Validation inside the training period (expanding window)

- **Canada:** 4 folds. Each fold trains on 2014 up to year t−1 and validates on year t, for t = 2018, 2019, 2020 and 2021. The validation years hold 88 severe cases in total.
- **UK:** 2 folds. Each fold trains on 2020 up to year t−1 and validates on year t, for t = 2022 and 2023. The validation years hold 40 severe cases.

All preprocessing is fitted inside each training fold:
- imputation;
- encoding;
- scaling;
- category-frequency limits.

## Candidates

Each candidate is run with class weighting "none" and with "balanced".

| Family | Grid |
|---|---|
| LR baseline (Version 2) | C = 0.3, no weighting, no calibration (fixed reference) |
| Logistic regression | C ∈ {0.03, 0.1, 0.3, 1} |
| Explainable Boosting Machine | interactions ∈ {0, 5}; learning rate ∈ {0.005, 0.02} |
| LightGBM | leaves ∈ {4, 15}; trees ∈ {200, 600}; learning rate 0.03; minimum child samples ∈ {20, 50} |
| CatBoost | depth ∈ {4, 6}; learning rate ∈ {0.03, 0.1}; 500 iterations; l2 ∈ {3, 10} |

**Encoding.**
- Native categorical handling for CatBoost, LightGBM and EBM.
- One-hot encoding for logistic regression, as in Version 2.

**Calibration**, applied to each configuration's out-of-fold predictions:
- none;
- Platt (logistic on the logit of the prediction);
- isotonic.

The calibrator is cross-fitted. For each validation year, it is fitted on the out-of-fold predictions of the other validation years.

## Selection rule

1. **Criterion.** Pooled validation log loss of the calibrated predictions, which is a proper scoring rule.
2. **Within each family.** Keep the configuration (hyperparameters × weighting × calibration) with the lowest log loss.
3. **Across families (one-standard-error rule).** Take all family winners and the fixed baseline whose log loss lies within one bootstrap standard error of the minimum. The standard error comes from a paired bootstrap of the log-loss difference against the minimum, with 1,000 resamples of validation records. Among those, choose the simplest, in this order:
   - LR baseline;
   - tuned logistic regression;
   - EBM;
   - LightGBM;
   - CatBoost.
4. **Reporting.** Validation AUROC, AUPRC and Brier score are reported, but do not drive the selection.

## Final model

- **Fit.** The selected configuration is refitted on the full training period.
- **Calibration.** Its calibrator is fitted on that configuration's pooled out-of-fold predictions. The final model is trained on more data than the fold models, which is documented as a limitation.
- **Lock.** The model specification and calibrator parameters are saved and locked before testing.

## Test evaluation (once)

Measured on Canada 2022 onward and UK 2024 onward, for the selected model and the Version 2 baseline:

- AUROC and AUPRC with bootstrap 95% intervals;
- Brier score and Brier skill against the training base rate;
- calibration slope, calibration-in-the-large and O/E;
- share of severe cases in the top 10% of predicted risk;
- paired bootstrap of the AUROC and Brier differences against the baseline (2,000 resamples).

## Transfer (compatible UK data)

- **Setup.** T-S2 shared variables, common label and four vessel groups, as in Version 2.
- **Model.** The source country's selected family and hyperparameters, unchanged and without re-selection.
- **Training windows.**
  - all source years (retrospective);
  - for Canada→UK, also Canadian years up to 2023 (chronological).
- **Evaluation.** On the matched destination test records:
  - external use unchanged;
  - after Platt recalibration on destination earlier years;
  - against the Version 2 logistic regression.

## Explanations

The selected model's global explanation is compared with the logistic-regression coefficients, to check whether the explanations agree:
- EBM term importances;
- mean absolute SHAP values (CatBoost or LightGBM).

## Status

Post-hoc model-development extension. It is not part of Version 2.
