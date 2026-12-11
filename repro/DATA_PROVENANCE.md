# Raw data provenance (Paper 1, Manuscript Version 4)

The raw files are not changed by the code. Paths are set in `common.py` (`RAW`). Checksums are SHA-256 of the files exactly as used.

| Key | File | Source and URL | Licence | Retrieval date | Coverage | Size (bytes) | SHA-256 |
|---|---|---|---|---|---|---|---|
| `ca_occ` | MARSISdb_MDOTW_VW_OCCURRENCE_PUBLIC.csv | Transportation Safety Board of Canada, marine occurrence data: https://open.canada.ca/data/en/dataset/ad8d1b73-df09-4521-9bdb-61c529328218 | Open Government Licence – Canada 2.0 | Received for this study on 21 Oct 2026 (download date to be confirmed by the authors) | Occurrences 1975 to 13 Sep 2026 | 97,172,545 | a64d21d625ab3d5dc10de10cbe3dfd9b19fb3e9c66ac53a7e444cf2a407002ff |
| `ca_ves` | MARSISdb_MDOTW_VW_OCCURRENCE_VESSEL_PUBLIC.csv | Same dataset | Open Government Licence – Canada 2.0 | As above | As above | 78,143,448 | 0b6f53109825db6d4e676a069e4dfa8f7d00795bc7921618e1314d4cd1ebc6c7 |
| `uk_occ` | occurrences_1.csv | Marine Accident Investigation Branch data portal: https://maps.dft.gov.uk/maib-data-portal/web-pages/index.html | Open Government Licence v3.0 (portal statement: "All content is available under the Open Government Licence v3.0, except where otherwise stated") | Received for this study on 26 Oct 2026 (download date to be confirmed) | Occurrences reported 2020 to 14 May 2026 | 6,929,654 | 029b2b655831ba33314300c0d730efc03a9731a505499f908254b5b787bd5833 |
| `uk_ves` | vessels_1.csv | Same portal | Open Government Licence v3.0 | As above | As above | 9,030,948 | a88eaf0cf007bdd7ac9361dc505f5c22c2cbfb112f2c17227d029e702e146954 |
| `kork` | Data_Used_HuseyinKorkmaz.xlsx (sheet data_v3_matlab) | Labelled 223-case file shared privately by the author of reference [4]; derived from the public Zenodo workbook, record 5592999 (https://zenodo.org/records/5592999) | **Private copy; not to be redistributed.** The Zenodo workbook's own licence could not be checked automatically and should be confirmed before linking | Received 27 Oct 2026 | 223 accidents, 2015–2020 | 76,039 | e3f8c0621d928f0f547531488c8aeddadff13a54ebb2cbfa86747b468b29b0fb |
| — | papers/dict.pkl | Column descriptions taken from the TSB data dictionary, used for Table S1 | Open Government Licence – Canada 2.0 | — | — | — | (see package) |

## Redistribution

- **Canadian files.** OGL – Canada 2.0 allows copying, publishing and distributing the information with attribution ("Contains information licensed under the Open Government Licence – Canada"). It excludes personal information and third-party rights. Before public deposit, the authors should confirm that the occurrence and vessel tables contain no personal information beyond what the TSB itself publishes.
- **UK files.** OGL v3.0 allows the same with attribution ("Contains public sector information licensed under the Open Government Licence v3.0").
- **223-case file.** Shared privately. It must **not** be deposited publicly. Users can rebuild the 223-case analyses only with their own copy from the original authors; all other results rebuild from the open files.

## Reproducing with newer downloads

Both agencies update their tables over time. A newer download will not reproduce the published numbers exactly; use the checksums above to confirm the files.
