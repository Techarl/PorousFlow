# Adam v2 permeability label audit

Andre Adam, Silven Stallard, Huazhen Fang and Xianglin Li publish version 2 under CC BY 4.0. The release contains 4,500 synthetic geometry–permeability pairs in 15 batches, 300 per batch and 1,500 for each generator family. We restored all 15,625 files in the synthetic and external sample folders. They comprise 5,200 JPEGs, 5,200 PUV fields, 5,200 convergence histories, 18 summary CSVs and seven carbon method files. All 3,779,457,037 uncompressed bytes matched publisher lengths and SHA-256 digests. We reused 1,538 previously cached files, then extracted the remaining 14,087 files from byte ranges of the compressed release. HTTP response bodies, including redirects and incomplete requests logged by the downloader, totalled 626,548,760 bytes. Its conservative budget charge including full reservations on retries and preflight was 649,983,628 bytes. [Publisher release](https://data.mendeley.com/datasets/576dvrrsdx/2) · [File inventory](../data/metadata/dual_b_files.tsv)

All 4,500 synthetic K values are positive and finite. All 15 synthetic folders lack a run deck that identifies their individual residual tolerances and K calibrations. This makes the verified primary training cohort empty. A separate sensitivity cohort contains 4,497 published synthetic labels. Three records have inconsistent provenance within the released files.

| Synthetic sample | Summary iteration count | Active trace rows | Other evidence |
|---|---:|---:|---|
| QSGS3/00091 | 5,000 | 3,101 | Six-column trace ends at the reported K and residual. |
| RSPM2/00060 | 3,600 | 3,601 | Six-column trace. A zero-based final iteration could explain the difference, but the batch lacks a documented convention. |
| RSPM5/00196 | 3,101 | 5,000 | Final K, residual and geometry porosity also disagree with the batch row. |

The independent sources for the 700 external slices are one foam CT specimen and one electrode reconstruction. We retained the prior 16 pilot records as seen development cases. Reading their publisher IDs, summary line numbers, final K, final residual and image porosity reproduces the frozen pilot audit. The other 684 slices share those two previously seen material parents. [Frozen pilot](adam_fvm_numerics.json)

## Decoder replay and final external counts

The initial PIL decode produced phase disagreements on 49 external JPEGs. We compiled the SHA-256-verified stb_image.h co-released with the carbon run. Its readImage requests one grayscale channel and treats intensity below 150 as fluid. We decoded the original bytes in native row/column orientation and compared both binary masks on all 5,200 images. Every synthetic mask and all 16 pilot masks agreed. Differences on the remaining 49 external slices involved 51 pixels, at most two per slice. Replaying the native-field checks resolved every external geometry/PUV disagreement. Foam JPEGs carry three source channels, whereas carbon source files have one. The attributed carbon executable requires single-channel input. The exact foam executable remains undocumented even though the reconstructed masks agree. [Final row manifest](../data/metadata/dual_b_rows_stb.tsv) · [Decoder replay counts](dual_b_data_stb.json)

| Source | Original rows | Tier 1 | Tier 2 | Tier 3 | Previously seen |
|---|---:|---:|---:|---:|---:|
| Synthetic | 4,500 | 0 | 4,497 | 3 | — |
| Foam CT | 400 | 0 | 400 | 0 | 8 |
| Carbon reconstruction | 300 | 0 | 0 | 300 | 8 |

For environment-independent storage of the observed corrections, the 51-row coordinate table records the sample ID, publisher file ID, JPEG SHA-256, native y/x coordinate, original PIL phase, STB phase, and reconstructed mask digest. With the recorded Pillow build, applying those changes to the unrotated JPEG masks reproduces every pixel of all 5,200 STB masks. The lightweight inference helper needs Pillow and NumPy. [Correction coordinates](../data/metadata/dual_b_pixel_corrections.csv) · [Complete replay check](dual_b_data_pixel_replay.json)

The previously unseen slice panel contains 392 foam and 292 carbon images. Carbon evaluation against the original K can measure agreement with the published solver output despite its documented continuity failures. [Final per-folder evidence](dual_b_data_groups_stb.tsv)

## Trace and label checks

The sample table joins each geometry, PUV and trace on folder and five-digit filename stem and its batch row by integer imgNum. The reported CSV line number includes the header. Join the filenames with the inventory by folder and filename to recover publisher file IDs, digests and byte counts. The fields in the sample table preserve the published K, residual and iteration count alongside their measured counterparts. [Initial PIL audit](../data/metadata/dual_b_rows.tsv)

The 4,497 four-column synthetic histories include the previous update to Kchange. For each trace we verified the ordered active iteration sequence and padding, checked the final K and residual against the batch summary at the precision of both exports, and calculated the last 100-iteration change. Of these histories, 391 fill all 5,000 rows and 4,106 exhibit a plateau signature. Three six-column histories give relaxation, mesh, and rounded mean flow in place of Kchange. A full trace buffer and a K plateau each give partial evidence about termination. The precise configured stopping conditions remain unknown for the synthetic and foam releases.

We validated native coordinates, finite PUV fields, image porosity, phase agreement, zero solid velocity and boundary-face flow. Solid anchors and the cell-centred U field permit reconstruction of the summed streamwise face velocity. A row containing fluid across its entire width leaves a free alternating component. The release has an even number of columns, so the outlet-minus-inlet difference still has a bound. The comparison applies the staggered-exporter interpretation established for carbon as a hypothesis for synthetic and foam cases. In 1,412 synthetic simulations the inlet/outlet difference exceeds its conservative print-precision bound. A formal acceptance tolerance for the other folders is unavailable. [Face reconstruction](adam_fvm_numerical_audit.md)

Tier 1 requires a folder-attributed configuration, a passing documented continuity check, consistent reconstructed K within print precision and a boundary imbalance compatible with zero at that precision. Tier 2 retains positive finite labels whose physical configuration or numerical verification is incomplete. Tier 3 records a documented failure or a contradictory file or trace. Read the per-row reasons when studying original published labels. Carbon's released deck specifies a continuity tolerance of 1e-11. All 300 carbon rows exceed it. The published loop could terminate on a K plateau before meeting continuity. We used the carbon K formula only for that folder. Each of the 15 synthetic folders contains 901 files and no run deck. Neither the common training folder nor the release root adds a global run deck.

## Numerical K scale

The reconstructed mean face sum is identifiable in 3,840 synthetic rows. For each of the 15 folders we measured the ratio of published K to that sum. Folder medians range from 0.007810642 to 0.007810967. One contradictory record, RSPM5/00196, has a negative ratio and remains separately visible in the table. This agreement, alongside the publisher's common training target and positive finite labels, supports an experimental log transform of the published numerical K within the screened sensitivity cohort. The physical scale, stopping tolerance, and absolute calibration of each synthetic run remain unverified. The setting does not support claims of intrinsic material K in square metres. [Folder distributions including extrema](dual_b_data_groups.tsv) · [Original publication](https://doi.org/10.1007/s11242-025-02239-4)

## Reproduction

From the independent checkout in the porousflow environment, run the following commands in order. Passing the prior checkout to the restore command reuses its verified raw files. A fresh checkout can omit this option and restore from the tracked release inventory.

    python scripts/dual_b_data_restore.py --source-root ../repo
    python scripts/dual_b_data_audit.py
    python scripts/dual_b_data_report.py
    python scripts/dual_b_data_decoder.py
    python scripts/dual_b_data_report.py --stb
    python scripts/dual_b_pixels.py --generate

The decoder replay additionally requires GCC or Clang. The compressed ranges, raw publisher files and locally compiled image decoder are stored under artifacts/dual_b.
