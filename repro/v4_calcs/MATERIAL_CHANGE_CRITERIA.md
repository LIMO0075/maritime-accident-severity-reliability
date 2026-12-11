# Version 4 calculations B1–B7: criteria for a material change

Written 28 October 2026, before any B1–B7 calculation was run.

**Rules for these calculations:**
- None of them is used to select or modify a model.
- The models and predictions selected and locked for Version 3 are reused unchanged.
- B1 and B7 use test periods that were already examined, so they are labelled exploratory.

**What happens if a criterion is met:** if any calculation meets a "material" criterion below, the work stops and the result goes to the author for review before Version 4 is written.

## B1. Intervals for Brier skill and net benefit

**Method:** bootstrap 95% intervals, with 2,000 resamples of the test records. The primary models' predictions are taken from Version 3 unchanged.

**Material if either:**
- the Brier skill interval lies entirely at or below 0 in **both** countries (the statement "facts-only models improve the Brier score over a constant prediction by 2–3%" would then become "no demonstrable improvement"); or
- net benefit at the 2% threshold (Canada) or the 5% threshold (UK) has an interval lying entirely at or below 0, i.e. the model cannot be shown to beat both default strategies at those thresholds. (These are the thresholds quoted in Version 3.)

**Not material:** intervals that include 0 but are centred on the Version 3 values. The text gains the interval, and the wording is softened where needed.

## B2. Explanation agreement on development-period held-out years

**Method:**
- Each family's selected configuration is refitted within the expanding-window folds:
  - Canada: trained on years before t, evaluated on t = 2018–2021;
  - UK: t = 2022 and 2023.
- Grouped permutation importance (increase in log loss, 5 repeats) is computed on year t, then averaged across years.

**Holdout status:**
- Year t is not used to *fit* the model being explained.
- However, the validation years were used to *select* each family's configuration (Version 3 extension).
- The result is therefore labelled **development-period out-of-fold evaluation**, not held-out test evaluation.
- The test periods are not used.

**Agreement measures:**
- Spearman correlation with the primary logistic regression, (a) on all 12 predictors;
- (b) on predictors whose mean importance is positive in both models being compared.

**Material (weakening or reversal of "equally accurate models gave different explanations") if either:**
- every flexible family (EBM, LightGBM, CatBoost) reaches Spearman ≥ 0.80 with the primary logistic regression on measure (a) in **both** countries; or
- the shared leading predictor (vessel size: length or tonnage among each model's top three) no longer holds for any model.

**Also reported, not material by itself:** whether the specific Version 3 example still holds (UK vessel age 11th in the logistic regression vs 2nd in CatBoost). If it does not, the example is replaced.

## B3. Missingness-by-severity check on training years only

**Method:**
- Same rule as Version 3 Table S1: a field is flagged when its missingness alone gives AUROC ≥ 0.60 or ≤ 0.40.
- Training years only: Canada 2014–2021; UK up to 2023.

**Material (weakening or reversal of the report-completeness finding) if any of these holds:**
- a Canadian field flagged in Version 3 (cargo category, crew number) loses its flag;
- the direction of its association reverses;
- a field in the primary F2 set becomes flagged in either country;
- the UK length flag disappears. This affects the explanation of the transfer gap and the UK length sensitivity analysis.

## B4. Table S6 regenerated

**Material if** any cleaning rule other than the withdrawn crew = 0 rule changes Canadian AUROC by more than 0.01, or the calibration slope by more than 0.05.

## B5. Matched P3 transfer rows tabulated

Existing numbers. **Material if** they differ from the values quoted in Version 3 Section 4.5 (Canada → UK 0.61 vs 0.81; UK → Canada 0.67 vs 0.70).

## B6. Logistic-regression coefficient table and record-flow table

Descriptive. **Material if** the record flow cannot reproduce the sample sizes in Table 1.

## B7. Calibration check for the Canadian under-prediction (exploratory)

**Method:**
- The locked Canadian EBM and its Platt calibrator are used unchanged.
- An adjusted version shifts the calibrated predictions on the log-odds scale. The shift is chosen so that their mean on the **training period** (2014–2021) equals the training-period severe rate.
- No test outcome is used to set the shift.
- Observed/expected (O/E) on the Canadian test period is then compared before and after the adjustment.

**Material (weakening or reversal of the base-rate-drift explanation) if** the adjusted O/E stays at or above 1.20, i.e. most of the under-prediction remains after correcting for the training-period base rate.

**Supported if** the adjusted O/E falls within 0.85–1.15.

**In between (1.15–1.20):** reported as partial support, and the wording is softened. Not material.
