# Written definitions for independent verification (Paper 1)
Written 2026-10-27. These describe what the main analysis INTENDS to do. Build everything from the raw files below.

## Raw files (read-only)
- Canada TSB occurrences: /mnt/user-data/uploads/MARSISdb_MDOTW_VW_OCCURRENCE_PUBLIC.csv
- Canada TSB vessels:     /mnt/user-data/uploads/MARSISdb_MDOTW_VW_OCCURRENCE_VESSEL_PUBLIC.csv
- Canada data dictionary: /mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/4782453d-MDOTW_-_MARSIS_Master_dataset_inventory_and_dictionary_-_English.csv
- UK MAIB occurrences: /mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/c46d4314-occurrences_1.csv  (semicolon separated; some numbers use decimal commas)
- UK MAIB vessels:     /mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/f37ecfdf-vessels_1.csv      (same format)
- 223-case table: /mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/8230f68b-Data_Used_HuseyinKorkmaz.xlsx, sheet "data_v3_matlab"

## A. Canada
1. Unit = one occurrence (OccID). Remove duplicate OccID rows in the occurrence file.
2. Main window: occurrence year (from OccDate) 2014 or later.
3. Vessel fields come from one "primary" vessel per occurrence: the vessel row with OccurrencePrimaryAccIncIND == 1; if none, any one vessel row of that occurrence.
4. Severe (main label) = 1 if ANY of:
   - ImoClasslevelDisplayEng == "VERY SERIOUS MARINE CASUALTY"
   - TotalDeaths > 0 (occurrence level)
   - any vessel of the occurrence (not only the primary) has VesselDamageDegreeDisplayEng in {"TOTAL LOSS", "CONSTRUCTIVE TOTAL LOSS"}
5. Common (harmonised) label = 1 if TotalDeaths > 0 OR the total-loss condition above.
6. Temporal split: train = 2014-2021, test = 2022 onward.
7. Facts-only predictors:
   - categorical: ProvinceDisplayEng, AreaTypeDisplayEng, RoutingDisplayEng, LightConditionDisplayEng, WeatherConditionDisplayEng, SeaStateDisplayEng, VesselTypeDisplayEng, PropulsionTypeDisplayEng, HullMaterialDisplayEng, CargoCategoryDisplayEng
   - numeric: VisibilityDistance_Nm, WindSpeed_Knots, AirTemp_Celsius, month of occurrence, hour of day of occurrence (from OccTime), foreign flag (1 if VesselFlagDisplayEng is not CANADA), log(1+Length_Meters), log(1+GrossTonnage), vessel age = occurrence year - YearBuilt (YearBuilt <= 1800 treated as missing), NumberOfCrew, NumberOfPass
8. Model: logistic regression, C = 0.3, max_iter 3000. Preprocessing fitted on training data only:
   categorical -> fill missing with a "MISSING" category, one-hot encode, categories seen fewer than 20 times grouped as infrequent, unknown categories ignored;
   numeric -> median imputation plus missing-value indicators, then standardisation.
9. Report: test AUROC on 2022+ data, plus 95% bootstrap interval (500 resamples of the test set).

## B. UK (MAIB)
1. Unit = one occurrence (Occurrence_Id).
2. Primary vessel = vessel with the highest Vessel_Severity (Very Serious > Serious > Less Serious > Marine Incident); ties broken by largest GT_Gross_Tonnage.
3. Exclude occurrences whose primary vessel's Vessel_Category_L1 is recreational.
4. Severe (main label) = Occurrence_Severity == "Very Serious".
5. Common (harmonised) label = 1 if total deaths over all vessels (Deaths_Total) > 0 OR any vessel's Loss_Of_Vessel_Damage starts with "Loss" (actual or constructive loss of ship).
6. Ship length (Registered_Length_In_Metres) or gross tonnage recorded as 0 is treated as missing.
7. Temporal split: train = Year_Reported <= 2023, test = 2024 onward.

## C. 223-case table
- Outcome column "Occurrence severity": 1 = very serious, 0 = serious. Expected 223 rows.

## What to report (counts first, then one model result)
Canada: occurrences 2014+, severe (main), of which IMO very serious, deaths>0, total loss; common-label count; train n and severe; test n and severe.
UK: occurrences before exclusion; after excluding recreational; severe (main) before/after; common-label count after exclusion; test n and severe after exclusion; share of zero lengths and zero tonnages among kept occurrences.
223-case: rows, very serious count.
Model: Canada facts-only logistic regression test AUROC with 95% interval.
Also list any place where these definitions were ambiguous and how you resolved it.
