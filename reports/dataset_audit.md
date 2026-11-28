# Sandstone dataset audit

Accessed 2026-11-28 in Asia/Shanghai. Lukas Schröder, *Collection of Porous Media Datasets for Permeability Prediction (with Deep Learning)*, version 2, published 2025-07-02. DOI 10.17632/29m6gyhy2r.2. The release is licensed under CC BY 4.0. The underlying 2D source is attributed to Geng, Zhai and Li (2024). [Mendeley release](https://data.mendeley.com/datasets/29m6gyhy2r/2) · [License](https://creativecommons.org/licenses/by/4.0/)

## Transfer scope and integrity

The publisher lists a 3,335,712,276-byte full ZIP and 10 individually accessible HDF5 files totaling 7,943,830,144 bytes. The root has three folders. Only smooth and rough Sandstone train/validation pairs were retained (962,220,640 bytes). The entire 2D folder also contains a separate rocks pair. The Git manifest records file IDs in the URLs, sizes and publisher SHA-256 checksums. The scanner matched all four local files by size and SHA-256 before reading them. Raw files are excluded from Git. [ZIP metadata](https://data.mendeley.com/api/datasets-v2/datasets/29m6gyhy2r/zip?version=2)

| Folder | File | Released bytes | Local disposition |
|---|---|---:|---|
| 2D | rocks_train.h5 | 117,988,584 | Excluded |
| 2D | rocks_validation.h5 | 13,116,136 | Excluded |
| 2D | rough_train_2D.h5 | 336,245,176 | Verified |
| 2D | rough_validation_2D.h5 | 37,365,048 | Verified |
| 2D | smooth_train_2D.h5 | 523,060,104 | Verified |
| 2D | smooth_validation_2D.h5 | 65,550,312 | Verified |
| DRP | std_train_DRP.h5 | 2,264,972,968 | Excluded |
| DRP | std_validation_DRP.h5 | 72,360,728 | Excluded |
| Spheres | std_train_spheres.h5 | 4,026,617,256 | Excluded |
| Spheres | std_validation_spheres.h5 | 486,553,832 | Excluded |

A HEAD request on the bulk ZIP redirected to HTTP 403. The ZIP size above comes from the publisher's metadata. An initial serial transfer stalled; parallel HTTP range requests with Content-Range validation completed the selected files. One diagnostic range request retrieved 1,048,576 bytes from rocks_validation before selection was corrected. No complete rocks file or 3D payload was retrieved. The figures above describe final payloads. Retries and transfer probes add network traffic.

## HDF5 schema and findings

Each row has one geometry and one corresponding pressure field. `/input` and `/output` are groups. Both `/input/fill` and `/output/p` have shape [N, 1, 320, 256] and dtype float32. The axes are row, channel, flow direction x, transverse y. `/name` is a length-N variable-length ASCII string dataset and `/bounds` is a length-5 float64 vector. Geometry and target share the row's simulation filename. The reference reader maps its third underscore-separated token to the source geometry. There is no independent registration fiducial in these files.

| File | Rows | Distinct geometry IDs | Fill range | Pressure range (encoded) | Rows with fractional fill |
|---|---:|---:|---|---|---:|
| rough_train_2D.h5 | 513 | 513 | 0 to 1 | 0 to 1 | 513 |
| rough_validation_2D.h5 | 57 | 57 | 0 to 1 | 0.082379676 to 0.83199733 | 57 |
| smooth_train_2D.h5 | 798 | 797 | 0 to 1 | 0 to 1 | 0 |
| smooth_validation_2D.h5 | 100 | 100 | 0 to 1 | 0.016945768 to 0.96806943 | 0 |

The scanner checked every cell and row.

| File | NaN cells (fill/p) | Infinite cells (fill/p) | Constant rows (fill/p) | Field counts per ID |
|---|---|---|---|---|
| rough_train_2D.h5 | 0 / 0 | 0 / 0 | 0 / 0 | 1 each for 513 IDs |
| rough_validation_2D.h5 | 0 / 0 | 0 / 0 | 0 / 0 | 1 each for 57 IDs |
| smooth_train_2D.h5 | 0 / 0 | 0 / 0 | 0 / 0 | 1 each for 796 IDs, 2 for ID 188 |
| smooth_validation_2D.h5 | 0 / 0 | 0 / 0 | 0 / 0 | 1 each for 100 IDs |

Smooth training rows 445 and 552 (zero-based) both contain geometry ID 188. The fill arrays are byte-identical. Their source names end in 00356032.vti and 00415000.vti. Their maximum absolute encoded pressure difference is 0.039415926. Keep both rows together when grouping by geometry. In total the four files contain 1,468 pressure fields and 1,467 distinct numeric geometry IDs.

All four files contain the required keys, and every row has a parseable source name. `reports/audit_counts.json` holds the machine-readable schema, measurements, and stored bounds by file.

## Encoding and physical conventions

Fill comes from scaled NoSlip geometry. Zero denotes fluid, one denotes solid, and values between them represent the rasterized interface. Preserve those values for the FNO. The label named p comes from simulated lattice density. The supplied geometry and pressure arrays already include spatial scaling and the flow buffers. The source describes a 512-square geometry with 64 lattice cells on each side along x. Upstream resizes the buffered grid to the stored resolution. No additional resampling was applied here.

The five bounds are offset, scale, exponent, density minimum and density maximum. For these files the stored transform is square root of min-max normalized density. The inverse to lattice density is density_min + (density_max - density_min) * p² for p in [0,1]. The reference evaluation only undoes the exponent. The two collections have different extrema. The paired files use identical bounds within each collection. Whether the author fitted those extrema exclusively on train is unverified. No new normalizer was fitted.

- rough_train_2D.h5: [0.0, 1.0, 0.5, 0.9995691180229187, 1.0525214672088623]
- rough_validation_2D.h5: [0.0, 1.0, 0.5, 0.9995691180229187, 1.0525214672088623]
- smooth_train_2D.h5: [0.0, 1.0, 0.5, 0.9999266266822815, 1.106823444366455]
- smooth_validation_2D.h5: [0.0, 1.0, 0.5, 0.9999266266822815, 1.106823444366455]

The simulation uses a velocity inlet at x-min, fixed density 1 at x-max, no-slip obstacles and side walls. The reference uses the first 12 stored x-planes for the inlet observable. The HDF5 files have no scalar permeability array, external calibration CSV, or SI pressure labels. Deriving permeability would require verified physical units and a pressure-drop conversion. [Reference simulation and preprocessing](https://github.com/NuxNux7/Permeability-from-FNO/tree/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085)

## Split and leakage

The release defines train and validation by file membership, with no independent test file. We preserved all rows and their ordering. The author describes grouping rotations and reverse-flow variants. The reference code has several split modes, and the generating call and original unsplit order are unavailable. We checked the union of both sandstone training files against the union of both validation files.

| Shared identity across train and validation | Distinct matches |
|---|---:|
| name | 0 |
| geometry_id | 0 |
| exact | 0 |
| rot_flip | 0 |
| core_rot_flip | 0 |
| threshold_core_rot_flip | 0 |

Exact hashes compare float32 fill arrays. The rot_flip keys take the minimum hash over four rotations and their reflections, also covering flow-direction flips. We separately checked the central 256-square geometry and its thresholded (fill ≥ 0.5) mask to reduce buffer and rasterization effects. These checks detect exact transformed copies under the stated representations. A perturbed or re-simulated relative can escape them. Parent-image lineage across smooth and rough families is undocumented. Treat validation as the released split until lineage is established.

## Reproduce

From the repository root in the porousflow environment, run `python scripts/fetch_sandstone.py` followed by `python scripts/audit.py`. The downloader checks existing files before reuse. The audit opens HDF5 read-only and checks one geometry/field pair at a time.
