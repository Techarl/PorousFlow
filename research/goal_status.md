# Unified 2D geometry-generalization study

G6 has status `pilot_completed` on its fixed coarse grid. The subsequent G7 study uses new native-geometry references and new confirmation groups. [Current G7 status](g7_status.md) · [G7 findings](../reports/g7_research.md)

The study ran from the reviewed clean baseline `c31e20c` on 29 November 2026, starting 12:58:57 +08:00. The selection seal `19b4c71` was published before scoring. The checkable release of geometries, references, weights and results is `da19606`. [Main findings](../reports/g6_generalization_study.md) · [Reproduction](g6_reproduction.md) · [Live resource snapshot with timestamp](../reports/g6_resources.json)

| Deliverable | Verified result |
|---|---|
| Historical evidence | Offline verification of 58 Adam files and six Smooth checkpoint binaries. Rebuilt 16 native reference joins. The prior cross-solver slit failed its 5% gate. |
| Unified numerical reference | 9/9 controls and 251/251 production labels passed the registered numerical gates. Drift after halving the drive stayed below 0.1%. Double-grid pressure drops differed by 46–54%, restricting physical conclusions to the registered grid. |
| Data and independence | 496 candidate images, 361 native/coarse spanning geometries. The frozen panel covers 203 conservative geometry groups. Training/development had 126/17 cases; the three locked populations had 35/35/22 cases. Sixteen real material development cases came from two parents. |
| Models | 12 paired FNO fits, three final CNN fits after two learning-rate screens, one rank-8 and one scalar fit. Two historical Smooth ridge fits bring the distinct configuration count to 10/12. Three seeds for every primary neural comparison. |
| Scientific finding | Fill-only engineering supervision lowered Voronoi core RMSE/drop MAE by 11.2%/30.5%, but raised high-porosity error by 93.3%/112.6%. With full-grid supervision, SDF lowered both high-porosity errors by 10.2%/13.7%. A development-set spread threshold missed 18/22 high Voronoi drop errors. |
| Software and integrity | 2,125 member-case records, 625 ensemble-case records. All 251 references passed separate verification. On a clean checkout, 28,875 numerical member metrics and 12 complete derived tables matched. All 17 checkpoints replayed on CPU; the HDF5, CSV, workbench and local experiment tracking were exercised. |
| Resource use | New acquisition 16,622,758 bytes. Two CPU solver lanes summed to 3,969.592 seconds (1.103 h) across production, controls, probe and the retained compiler failure. Two serial GPU stages totaled 416.34 seconds (0.116 h). The clean software replay used zero new solver or GPU jobs. |

At the 13:47:40 +08:00 resource snapshot, 48 min 44 s elapsed, leaving about 11 h 11 min of the elapsed allowance. Remaining allowances were 7.884 GPU job-hours, 22.897 of the 24 CPU solver-hours (10.897 under the conservative 12-hour example), 5.951 feasibility hours, 16 geometry candidates and 2 distinct short configurations. Recorded acquisition and local result paths left 19.985 and 19.893 GiB respectively of their 20 GiB limits. The separately measured fresh QA working tree occupied 118,047,309 bytes including its historical files and restored data. Volume free space at the snapshot was 74.66 GiB. [Resources](../reports/g6_resources.json) · [Independent replay](../reports/g6_clean_replay.json)

The reference is suitable for fixed-grid pressure and drop comparisons at these prescribed flow conditions. Engineering routing, continuum accuracy and population-level cross-material claims remain open. Separating the two engineering loss terms on fresh geometry groups would address the observed reversal between Voronoi and high-porosity cases.
