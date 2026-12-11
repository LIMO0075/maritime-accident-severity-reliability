#!/usr/bin/env bash
# Rebuilds every table, figure and check for Paper 1 (Manuscript Version 4) from the raw files listed in common.py.
set -e
cd "$(dirname "$0")"
mkdir -p data results figures
# data
python3 01_build_canada.py
python3 02_build_uk.py
# main analyses (Version 1 core)
python3 03_ladder.py
python3 04_oversampling.py
python3 05_korkmaz.py
python3 06_transfer.py
python3 06b_transfer_matched.py
python3 17_paired_difference.py
python3 06c_transfer_chronological.py
python3 07_sensitivity_canada.py
python3 08_dca_conformal.py
python3 11_cleaning_ablation.py
python3 12_transfer_attribution.py
python3 09a_fig_design.py
python3 09_figures.py
python3 16_calibration.py
python3 13_availability.py
python3 14_strict_models.py
python3 10_verify.py > verification_stdout.txt
# Version 2 additions (post hoc): restricted vessel populations and UK inland-waterway mapping
python3 19_vessel_feasibility.py
python3 20_mapping_sensitivity.py
# Version 3 addition (post hoc): model-development extension (selection on training years, locked, then one test evaluation)
python3 21_ext_select.py UK
python3 21_ext_select.py Canada
python3 22_ext_evaluate.py
python3 23_ext_transfer.py
# Version 4 additions (post hoc; criteria for a material change fixed beforehand in v4_calcs/MATERIAL_CHANGE_CRITERIA.md)
python3 25_v4_calcs.py
# numerical consistency checks against each manuscript version
python3 18_check_manuscript.py
python3 18b_check_manuscript_v2.py
python3 18c_check_manuscript_v3.py
python3 18d_check_manuscript_v4.py
