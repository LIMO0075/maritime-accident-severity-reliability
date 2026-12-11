# Analysis decision log (Paper 1)

Status labels:
- **Planned before test results**: decided before any test-set result for that analysis was seen.
- **Added after results**: decided or changed after seeing test results (post hoc).
- **Audit correction**: changed during the reproducibility audit (27 Oct 2026) to fix a data or coding problem.

No analysis in this project was formally pre-registered. "Planned before test results" means the choice is recorded in the working files before the corresponding test results existed.

| # | Decision | Status | Effect on headline results |
|---|---|---|---|
| 1 | Canada window 2014 onward (reporting volume jumps around 2013; IMO class filled only from 2014) | Planned before test results | Defines the main Canadian sample |
| 2 | Canada primary vessel = vessel flagged as primary; severe = IMO very serious OR death OR total loss of any vessel | Planned before test results | Defines the main Canadian label |
| 3 | Information ladder rungs and variable placement | Planned before test results (placement is a judgement; see variable table, step 2) | Core result |
| 4 | Time splits: Canada train 2014–2021 / test 2022+; UK train ≤2023 / test 2024+ | Planned before test results | Core result |
| 5 | Fixed model settings (LR C = 0.3; GB depth 3, rate 0.05, 250 iterations); no tuning on test data | Planned before test results | All results |
| 6 | Oversampling demonstration (leaky vs inside folds vs held-out), mirroring a public notebook pipeline | Planned before test results | Table 3 |
| 7 | Re-analysis of the 223-case table with the authors' own file | Planned before test results | Table 2, Table 3 |
| 8 | Canada label variants (official label only; person-injury/overboard types removed) | Planned before test results | Sensitivity |
| 9 | UK: exclude recreational craft (to match Canadian scope) | **Added after results** (first UK runs included them) | UK facts-only AUROC fell from 0.86 to about 0.82 |
| 10 | UK "casualties only" subset | Added after results (exploratory) | Sensitivity only |
| 11 | First transfer test (10 shared variables, own labels) | Planned before test results | Transfer B0 |
| 12 | Transfer versions P1–P3, with P3 named primary | **Added after results**: written after the first transfer result (B0) had been seen | Transfer findings are exploratory |
| 13 | UK ship length / tonnage recorded as 0 treated as missing | **Audit correction** (found while exploring the poor transfer result) | Changed all UK results; transfer moved from about 0.53 to about 0.64 |
| 14 | Recalibration and adaptation experiments | Added after results | Reported separately from external validation |
| 15 | Canada longer window (1995+) and label without IMO class | Added after results (idea taken from a second draft) | Sensitivity, Table 4 |
| 16 | Hidden-leak check of vague accident-type codes | Added after results | No leak found |
| 17 | Decision curves and conformal sets | Added after results | Supporting analyses |
| 18 | Canada missing flag treated as missing (draft counted it as foreign) | **Audit correction** | Small changes (third decimal for most results; transfer B0 UK→Canada changed more) |
| 19 | Korkmaz table: missing ship length imputed by median (draft oversampling demo filled it with 100) | **Audit correction** | Small changes in Table 3 |
| 20 | UK conformal split: train ≤2021, calibrate 2022–2023, test 2024+ (draft text said this, but the draft code calibrated on 2023 only) | **Audit correction** (text and code now agree) | UK conformal numbers change |
| 21 | Gradient boosting uses l2 = 1.0 in every analysis (draft used it for Canada only) | **Audit correction** (consistency) | Small changes in GB results |
| 22 | Missing categorical values get their own "MISSING" category in UK models too (draft did this for Canada only) | **Audit correction** (consistency) | Small changes in UK results |
| 23 | Canada plausibility cleaning: length > 500 m, visibility > 50 nm, wind > 150 kn, air temperature outside −60 to 45 °C set to missing; time exactly 00:00:00 treated as not recorded | **Audit correction** (flagged by the independent check) | Negligible (third decimal) |
| 24 | Crew = 0 (61% of Canadian records) tried as "not recorded", then **reverted** to the recorded value | **Audit correction tested and withdrawn**: it alone moved the facts-only calibration slope from 0.73 to 0.65 and top-10% capture from 43% to 39% (see canada_cleaning_ablation.csv). Severe rate is 1.4% when crew = 0 against 3.8% otherwise, so the field may reflect how fully a report was completed. Flagged for the predictor-availability review (step 2). | None in final; the ablation is reported |

## Known data features that are documented, not changed
- Canada: 640 occurrences (2014+) have more than one occurrence row; they differ mainly in weather condition (one row kept). The vessel file repeats some occurrence–vessel pairs with different cargo or damage values; the primary-vessel rule keeps one.
- UK: vessel severity copies occurrence severity, so the primary vessel is in practice the largest by gross tonnage.
- UK dates are month-level only; the event year differs from Year_Reported for 105 occurrences (splits use Year_Reported).
- The 223-case table repeats 3 IMO numbers (same ship in more than one case).

## Step 2 (27 Oct 2026)
| # | Decision | Status | Effect |
|---|---|---|---|
| 25 | Predictor groups (vessel / occurrence / environment / uncertain timing) and the missingness-by-severity check | Defined before running the step-2 models, after earlier ladder results were known | New Table S1 and S2 |
| 26 | Proposed main facts-only model = vessel + basic occurrence information (S2) | **Proposal only, not applied**; to be agreed before any manuscript change | Would lower Canada facts-only AUROC from 0.76 to about 0.71 |

## Step 3 (27 Oct 2026): S2 made primary (approved by the user)
| # | Decision | Status | Effect |
|---|---|---|---|
| 27 | S2 (vessel characteristics + date and location) is the primary facts-only set; S1, S3, S4 kept as sensitivity; full ladder kept | **Post-hoc refinement**, chosen for information availability and compatibility, not performance (S2 performs worse than S3/S4) | Canada facts-only AUROC 0.76 → 0.71; UK 0.82 → 0.80 |
| 28 | Transfer primary = T-S2 (8 shared vessel and occurrence variables, common label, same vessel groups); P3 with environmental variables kept as sensitivity | Post-hoc refinement | Primary LR transfer 0.64 (Canada→UK), 0.62 (UK→Canada) |
| 29 | Check without ship length in transfer | Post-hoc check, announced before running, not chosen for performance | Canada→UK 0.73; shows the effect of the poorly recorded UK length field |
| 30 | 223-case S2-equivalent rung 1 (date, ship type, age, length, flag, sea area); original rung 1 kept as sensitivity | Post-hoc refinement; same principle, different variables per dataset | AUROC 0.68 (original 0.67) |
| 31 | All facts-only analyses (oversampling, calibration, decision curves, conformal sets, Table 4) moved to S2 | Consequence of #27 | See STEP3_REPORT.md |

## Step 4 (28 Oct 2026)
| # | Decision | Status | Effect |
|---|---|---|---|
| 32 | Transfer evaluated on matched destination records (UK 2024+, Canada 2022+) for local, external, recalibration and adaptation; source models trained on all source records; recalibration on destination earlier years | **Audit correction** (the earlier comparison used different test sets), post hoc | Primary LR loss: Canada→UK 0.15 (0.08–0.21); UK→Canada 0.04 (−0.01 to 0.09) |
| 33 | Paired bootstrap of local-minus-transferred AUROC | Added after results | Quantifies the transfer loss on identical records |
| 34 | Calibration-in-the-large, observed/expected, slope intervals and Brier skill reported for facts-only models | Added after results (reviewer request) | Canada Brier skill 2.3%, UK 3.1%; slope intervals wide |
| 35 | Earlier unmatched transfer results kept as a supplementary, separately labelled analysis | Records | — |

## Step 5 (28 Oct 2026)
| # | Decision | Status | Effect |
|---|---|---|---|
| 36 | Chronological transfer sensitivity: source training restricted to years before the destination test period (Canada ≤ 2023; UK ≤ 2021) | Added after results (reviewer request) | Canada→UK unchanged (0.68 vs 0.66); UK→Canada LR unstable (0.54; 24 severe training cases), GB 0.64 |
| 37 | All-source-years matched comparison renamed "retrospective geographical transfer" | Wording | — |

## Post-hoc feasibility (28 Oct 2026; after Version 1 freeze; not in V2 yet)
| # | Decision | Status | Effect |
|---|---|---|---|
| 38 | Vessel-category feasibility (cargo + passenger; merchant ≥100 GT by category and tonnage), with a screening rule of ≥30 severe cases per test set, stated before counting | Added after results (post hoc feasibility) | No subset passed (Canada test 12–19, UK 10–12 severe); no models run. See feasibility/FEASIBILITY_REPORT.md |
| 39 | UK inland-waterway vessel mapping sensitivity check (inland passenger → passenger, tugs → service, barges and tankers → cargo; plan written before running) | Post-hoc sensitivity check; primary mapping unchanged | 275 records reassigned; all AUROC changes ≤0.02; Canada→UK LR loss 0.15 → 0.13; conclusions unchanged |

## Model-development extension (28 Oct 2026; after the Version 2 freeze; not in any manuscript version)
| # | Decision | Status | Effect |
|---|---|---|---|
| 40 | Extension comparing LR, EBM, LightGBM and CatBoost on S2, with class weighting and calibration chosen by expanding-window validation inside the training period; selection rule (log loss, one-SE, simplest first) written and checksummed before fitting; selections locked before test data were read; test sets evaluated once | Post hoc (test sets previously examined) | EBM selected in both countries; Canada AUROC +0.02 (−0.00 to 0.04) but O/E 1.35; UK −0.01; no transfer gain. See extension/EXTENSION_REPORT.md |
| 41 | Extension incorporated in Manuscript Version 3 (Section 3.8, Section 4.8, Table 7, Tables S10–S11, checklist 8 → 10 items; abstract, one highlight and conclusions minimally changed) | Approved by the author | No change to Version 2 numbers |
| 42 | Enrichment feasibility audit (data checks only; no models): precision of time, location and vessel identity; ERA5, location-risk and vessel-history linkage; ordinal labels; prior-outcome calibration updating | Feasibility, after Version 3 | Recommendations: core framework (location risk, ordinal training, calibration updating) in both countries; hourly ERA5 and vessel history in Canada only (UK dates month-level, no repeat vessel IDs). See enrichment_audit/ENRICHMENT_FEASIBILITY_REPORT.md |

## Manuscript Version 4 (29 Oct 2026; Version 3 unchanged)
| # | Decision | Status | Effect |
|---|---|---|---|
| 43 | Criteria for a material change written and checksummed before the B calculations (v4_calcs/MATERIAL_CHANGE_CRITERIA.md) | Planned before running | B2 and B5 met a criterion; both flagged and approved by the author before writing |
| 44 | Calculations B1–B7 on the locked Version 3 models and predictions; no model selected, tuned or modified | Post hoc; B1 and B7 exploratory | See v4_calcs/B_RESULTS.md |
| 45 | Explanation agreement reported on development-period out-of-fold validation years (main); training-data values kept for comparison; described as development-period evaluation | Approved by the author | Agreement 0.06–0.60; UK age example 10th vs 3rd |
| 46 | Transfer AUROC for P3 UK→Canada reported as 0.665 (three decimals, both sides of each comparison) | Approved by the author | Removes the rounding ambiguity |
| 47 | B7 described as "consistent with" base-rate drift, not proof | Approved by the author | Wording only |
| 48 | Predictor sets renamed F1–F4 and T-F2 in the manuscript; code keeps S1–S4 / T-S2 | Wording (A22) | Notes in Table S2 caption and Appendix B |
| 49 | 223-case table: no author name in figures, "published" not "public", source cited in captions; labelled file not redistributed | Wording (A31) and data handling | Figs. 1–3 relabelled |
| 50 | Editorial corrections after the co-author pre-review: Section 2.2 sentence; "open data" wording (labelled 223-case dataset is not public); terminology "Published-study dataset (223 cases)" in figures and tables and "223-case dataset" in text; Fig. 1 labels and double-column layout; Fig. 5 "S2-style" → "T-F2"; TRIPOD+AI reference number | Approved by the author (29 Oct 2026); wording and figures only | No value changed; number check 196 of 202 |
