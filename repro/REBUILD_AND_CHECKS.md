## E. Verification

- **Automatic number check** (`18d_check_manuscript_v4.py`): 196 of 202 checked values matched as printed. The other 6 are all-records totals that Table S8 does not print (expected).
- **Clean rebuild** (`run_all.sh` in an empty folder, about 50 minutes on 2 CPU cores): 58 of 63 result files were byte-identical to the original run. The two locked model files and their selection records differ only in lock time and file checksum (same selected configurations; all predictions and metrics identical). The Table S6 source file was out of date in the original run; the rebuilt file matches the regenerated Table S6 (B4). The number check in the rebuilt package also gave 196 of 202. Analysis scripts in the package are identical to the working copies.
- **Independent re-read** (separate reviewer agent, before finalising): no result that changes a conclusion. Its wording and labelling points were adopted (sections A–C), except those listed in section D.
- **Earlier versions unchanged:** the Version 3 manuscript and supplement are byte-identical to the saved Version 3 snapshot; the frozen Version 2 files pass their stored checksums.

## F. Editorial corrections after the co-author pre-review (29 Oct 2026)

Approved by the author. Text and figure labels only: no model, result or statistical analysis changed. A count of every number in the manuscript and supplement before and after these corrections showed no value removed or altered. Script: `v4/make_v4_stage3.py` (input: the stage-2 text, kept unchanged).

| Item | Correction | Where |
|---|---|---|
| R1 | Broken sentence repaired: "Recreational craft account for 63% of UK very-serious occurrences (197 of 312)" | Section 2.2 |
| R2 | "Open data" wording corrected, because the labelled 223-case dataset is not public: now "two open national datasets" plus "a published-study dataset" | Abstract; Section 1; Fig. 1 caption; Section 5.5. Also Section 3.7, the supplement header and Appendix A ("raw public files" → "raw data files") |
| R3 | Terminology: "Published-study dataset (223 cases)" in figures and tables; "223-case dataset" in running text. Section 2.3 keeps the distinction between the public 249-case Zenodo workbook and the privately shared labelled 223-case dataset, and now introduces the short name | Abstract; Contributions; Table 1; Section 2.3 heading and text; Sections 2.4, 3, 3.1–3.3, 4.2, 4.3, 5.1, 6, 7; Tables 3–4 and captions; Figs. 1–3 and captions; Tables S7c–d, S13; Appendices A–B |
| R4 | Fig. 1 rung labels now match the text ("3 + Damage and investigation findings"; "4 + Deaths, injuries and pollution"; "1 Facts at initial report"). Fig. 1 redrawn at double-column width (190 mm), all text 7.5 pt at final size | Fig. 1 (`09a_fig_design.py`) |
| R5 | Fig. 5 footnote still used the code name "S2-style"; now "T-F2" (left over from A22). Fig. 3 axis labels split over three lines to stop them overlapping | Figs. 3 and 5 (`09_figures.py`) |
| R6 | TRIPOD+AI checklist cited the guideline as reference 15; it is reference 17 after renumbering. The abstract word count in the checklist is updated (249) | `TRIPOD_AI_checklist_v4.md` |
| R7 | Abstract kept within 250 words after R2/R3 (249): "when done inside folds" → "inside folds"; "On the same destination records" → "On identical destination records" | Abstract |

**Checks after these corrections:** number check 196 of 202 (unchanged; the 6 are the unprinted all-records totals of Table S8). The check script was updated only to recognise the new table label. Version 4 remains labelled for co-author review.
