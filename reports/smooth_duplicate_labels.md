# Smooth duplicate geometry and target audit

The 898 released inputs contain 896 distinct stored grids. Two pairs occur within training. All 100 official development grids are distinct from training by exact float32 bytes. The three historical group holdouts kept both members of each pair on the training side. The split manifests already recognized both groups. The new measurement is how much each pair's target differs. [Pair metrics, hashes and split checks](smooth_duplicate_labels.json)

| Training rows (zero-based) | VTI identifiers | Encoded field RMSE between rows | Maximum absolute difference | Difference in lattice domain drop |
|---|---|---:|---:|---:|
| 445, 552 | 188 / 00356032 and 188 / 00415000 | 0.00154123 | 0.03941593 | +0.0000020270 |
| 467, 479 | 632 / 00110000 and 631 / 00110000 | 0 | 0 | 0 |

## Where the conflict occurs

For ID 188, the second label minus the first reaches −0.039416 at stored (x=82, y=244), inside a fully solid core cell. The encoded RMSE over 46,052 solid core cells is 0.002038. Over 19,484 open core cells it is 0.00004432, and over 16,384 upstream/downstream buffer cells it is 0.0004520. The two domain drops are 0.00925051 and 0.00925253 in lattice pressure units, a relative difference of 0.0219% of the first. The largest decoded local pressure difference is 0.0011284 in lattice units, also in the solid core. These observations locate the release discrepancy and distinguish its effects on whole-grid loss and fluid-weighted readouts. The values stored inside solids are part of the published supervision. Their physical meaning there is unverified. [Regions, transforms and both tap definitions](../data/metadata/s4_readouts.json)

![Released fields on a common scale and their signed difference](figures/smooth_duplicate_188.png)

Both rows use the same file-wide density bounds [0.9999266266822815, 1.106823444366455] and the same square-root encoding. We verified the two source-file hashes, compared every stored field cell, and used the existing inverse and tap definitions. The HDF5 contains bounds, names, fill and encoded targets. The two named native VTI files were absent from the local project tree. The HDF5 datasets supply no run UUID, initialization, VTI headers, native density snapshots or convergence histories. The stored, resized density can be decoded, while reconstruction of the original native field and determination of run identity or termination remain open. [Source-recovery evidence](../research/source_artifact_recovery.md)

The historical public 2D driver checks the absolute change in the sum of squared density deviations from one after every 5,000 steps, stopping below 0.001. Its public entry point uses noisy media. One ID 188 suffix is divisible by 5,000 and the other is not. Filename suffixes and this driver cannot authenticate a pair of time steps from one converged Smooth run. The two rows remain in the release and in all archived training results. [Historical driver](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f6/lbmpy/LBM2D.py)

For a deterministic predictor of these two equally weighted fields, the mean of their encoded targets minimizes their pair-average squared error. Its pair-only RMSE is half the observed discrepancy, 0.00077062. This bound applies to these two rows. Report separate fluid, solid and engineering readouts in future ablations and keep duplicate geometries grouped. A decision to choose one row would require run-level evidence.

## Reproduce

From the project root in the porousflow environment, run `python scripts/audit_duplicate_labels.py`. The script verifies both Smooth files against the publisher manifest before analysis. `python scripts/fetch_sandstone.py` restores the pinned source files on a new machine.
