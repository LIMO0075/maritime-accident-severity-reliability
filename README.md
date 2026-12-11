# Maritime Accident Severity Prediction: Reliability and Reproducibility

## Overview

This repository provides the analysis code and supporting materials for the manuscript:

*Beyond Predictive Accuracy: Information Availability, Evaluation Leakage, Calibration and Cross-Country Transfer in Maritime Accident Severity Prediction.*

The study evaluates how information availability, evaluation leakage, validation design, probability calibration and cross-country transfer affect the reliability of maritime accident severity prediction models.

## Data Sources

The study uses three datasets:

- Marine occurrence data from the Transportation Safety Board of Canada (TSB).
- Marine accident data from the United Kingdom Marine Accident Investigation Branch (MAIB).
- A published-study dataset containing 223 maritime accidents.

The Canadian and UK datasets are publicly available from their original providers. The labelled 223-case dataset was obtained privately and is not redistributed.

## Repository Contents

- `repro/`: Analysis scripts, computational environment, figures, results and reproducibility documentation.
- `verify_indep/`: Independent re-implementation of the analysis from written methodological definitions.
- `papers/`: Supporting file required by the analysis.

## Reproducibility

The analysis workflow and software requirements are described in `repro/README.md`. Data provenance, verification findings and methodological decisions are documented in the corresponding files.

Reproduction of analyses involving the privately shared 223-case dataset requires authorised access to that dataset.

## Citation

Please cite the associated manuscript when using materials from this repository. Full publication details will be added once available.
