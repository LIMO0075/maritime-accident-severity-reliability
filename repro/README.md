# Paper 1 reproducibility package

Rebuilds every table, figure and numerical check of the Paper 1 manuscript (Version 4) from the raw public data.

## How to run
```
./run_all.sh
```
Python 3.13, pandas, numpy, scikit-learn 1.9.1, imbalanced-learn, matplotlib, openpyxl, statsmodels; for the model-development extension also interpret 0.7.8 (EBM), lightgbm 4.7.0 and catboost 1.2.10. A full run takes about 60–70 minutes on 2 CPU cores. Exact versions are in `ENVIRONMENT.txt` and `ENVIRONMENT_pip_freeze.txt`. 

## Raw data (not redistributed; paths set in `common.py`)
| Source | Files | Licence |
|---|---|---|
| Transportation Safety Board of Canada, marine occurrence data | occurrence and vessel tables (MARSISdb) | Open Government Licence – Canada |
| UK Marine Accident Investigation Branch data portal | occurrences, vessels (semicolon-separated) | Open Government Licence v3.0 |
| 223-case table (Korkmaz et al.) | Data_Used_HuseyinKorkmaz.xlsx, sheet data_v3_matlab | Shared by the authors; public workbook on Zenodo (record 5592999) |

## Scripts
| Script | Produces |
|---|---|
| `01_build_canada.py` | `data/canada.pkl`, `results/counts_canada.csv` |
| `02_build_uk.py` | `data/uk.pkl`, `results/counts_uk.csv` |
| `03_ladder.py` | `results/table2_ladder_all.csv` (Canada, UK and label/subset variants; LR and GB; Brier of a constant model) |
| `04_oversampling.py` | `results/table3_oversampling.csv` |
| `05_korkmaz.py` | `results/table_korkmaz.csv` (ladder under repeated CV; 22-case test spread) |
| `06_transfer.py` | `results/table5_transfer_external.csv`, `transfer_local_baselines.csv`, `transfer_recalibration.csv`, `transfer_adaptation.csv` (kept as three separate experiments) |
| `07_sensitivity_canada.py` | `results/table4_canada_sensitivity.csv`, `canada_imo_fill_by_year.csv`, `hidden_leak_check.csv` |
| `08_dca_conformal.py` | `results/decision_curve.csv`, `results/conformal.csv` |
| `09a_fig_design.py`, `09_figures.py` | `figures/fig1`–`fig6` |
| `10_verify.py` | `verification_table.csv` (draft value vs corrected vs final for each numerical claim) |
| `11_cleaning_ablation.py` | `results/canada_cleaning_ablation.csv` (effect of each Canadian cleaning rule) |
| `13_availability.py` | `results/table_s1_predictor_availability.csv` (timing judgement and missingness-by-severity check per predictor) |
| `14_strict_models.py` | `results/table_s2_strict_models.csv` (facts-only models by predictor group) |
| `06b_transfer_matched.py`, `17_paired_difference.py` | matched-destination transfer (retrospective geographical) and paired AUROC differences |
| `06c_transfer_chronological.py` | `results/transfer_chronological.csv` (source restricted to years before the destination test) |
| `16_calibration.py` | `results/table_calibration.csv`, `figures/fig4_calibration.png` |
| `18_check_manuscript.py` | `manuscript_v1_number_check.csv` (every key number in Manuscript Version 1 compared with results) |
| `11_cleaning_ablation.py`, `12_transfer_attribution.py` | Table S6 (cleaning rules) and the B0 transfer attribution |
| `19_vessel_feasibility.py` | `feasibility/` counts for Table S8 (post hoc, Version 2) |
| `20_mapping_sensitivity.py` | `feasibility/mapping_sensitivity_*.csv`, Table S9 (post hoc, Version 2) |
| `ext_common.py`, `21_ext_select.py`, `22_ext_evaluate.py`, `23_ext_transfer.py` | `extension/`: model-development extension, Table 7, Tables S10–S11 (post hoc, Version 3; selection on training years, locked with checksums before the one test evaluation; protocol in `extension/PROTOCOL.md`) |
| `25_v4_calcs.py` | `v4_calcs/`: exploratory Brier-skill and net-benefit intervals (B1), development-period explanation agreement (B2, Table S11), missingness check on training years (B3, Table S1), Table S6 (B4), P3 matched rows (B5, Table S4), coefficients and record flow (B6, Tables S12–S13), base-rate check (B7). Criteria for a material change were fixed beforehand in `v4_calcs/MATERIAL_CHANGE_CRITERIA.md`; no model is selected or modified |
| `18b_check_manuscript_v2.py`, `18c_check_manuscript_v3.py`, `18d_check_manuscript_v4.py` | number checks for Versions 2, 3 and 4 |
| `harmonise.py` | rules mapping Canadian and UK fields to shared variables |

## Records kept
- `results_stage2_corrected_before_cleaning/`: results after the audit corrections, before Canadian plausibility cleaning.
- `results_stage3_with_crew_rule/`: results with the crew = 0 rule, later withdrawn.
- `results/`: final results.
- Draft values are taken from the manuscript (revision 68) and are labelled "recovered from records" in the verification report.
- `DECISIONS_LOG.md`: which choices were made before or after viewing test results.
- `../verify_indep/`: the independent rebuild (definitions document and the verifier's code).

## Names used in the code
The paper calls the predictor sets F1–F4 and the transfer specification T-F2; the code, result files and decision log use S1–S4 and T-S2.

## Data provenance and access
See `DATA_PROVENANCE.md` for source URLs, licences, retrieval dates, coverage and SHA-256 checksums of the raw files.
- **Canadian and UK files.** Open government licences that allow redistribution with attribution.
- **Labelled 223-case file.** Shared privately by the author of the original study. It is **not** included and must not be redistributed. `run_all.sh` needs it: `04_oversampling.py`, `05_korkmaz.py` and `09_figures.py` read it, directly or through their outputs. Without it, run the other scripts individually; every Canadian and UK result can be rebuilt from the open files.
- **Newer downloads.** Both agencies update their data. A newer download will not reproduce the published numbers exactly; use the checksums to confirm the files.
- **Paper 2 material.** `24_enrichment_audit.py` (the enrichment feasibility audit) belongs to a separate study and is not part of this package.
