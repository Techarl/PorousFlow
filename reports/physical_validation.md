# Physical validation on the released Smooth fields

On all 100 official Smooth validation rows, the frozen standard FNO's mean absolute band-to-band pressure-drop error was **0.0007333 in lattice pressure units**. Under a shared fixed-flux inverse-drop interpretation, the median relative error was **7.79%** and the 90th percentile **25.02%**. These compare model readouts to the same simulation fields. No independent permeability measurement or physical-unit calibration enters either result.

## Protocol

Used final seed-42 checkpoints for standard and compact FNO-C and the original U-Net, plus the archived final POD coefficient MLP. The CNN/FNO fits ran for 50 epochs and POD for 30. The official validation rows previously informed checkpoint selection. All four were evaluated with the same geometry order, forward batch size four, FP32 with TF32 disabled, then double precision for the pressure readouts. Historical training, targets and benchmark metrics were preserved. Source SHA-256, checkpoint hashes, software revisions, timings and allocation peaks are in the [run record](runs/physical-cab9f66fd6/result.json).

1. Invert each pixel to lattice density using the release bounds and compute gauge pressure (ρ−1)/3. Clip negative encoded model outputs at zero before inversion. For standard FNO, 0.1202% of evaluated pixels required that treatment. The encoded relative L2 still uses the unmodified output.
2. Take full-width means over x=0…11 and 308…319 as inlet/outlet **buffer** readouts. Subtract outlet from inlet. The reference drops ranged from 0.0014063 to 0.0333486. The reference outlet-band mean across cases was 2.11 × 10⁻⁸. The outlet band is a region near a fixed-density boundary, not its ghost cell.
3. For each row compute |Δp_ref/Δp_pred − 1| if both drops are positive, then summarize the distribution. All 400 model/row pairs passed. No epsilon, fitted constant, mD label or application acceptance threshold was used. This is the relative error one would obtain on a shared reciprocal-drop proxy.
4. In the 256-pixel rock core remove the two outer y rows (one per side). Separately in x and y, take first forward differences only when **both** neighboring stored pixels have fill exactly zero. Compute RMSE over those edges for each geometry, then average rows equally. Numerically the unit is lattice pressure per stored pixel. This estimates resolved fluid variation and deliberately excludes buffer gradients and interface-crossing differences.

| Model | Encoded relative L2 | Inlet MAE | Outlet MAE | Drop MAE | Reciprocal-drop median / P90 | x gradient RMSE | y gradient RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard FNO | 0.06802 | 7.295e−4 | 2.672e−5 | 7.333e−4 | 7.79% / 25.02% | 2.299e−5 | 1.780e−5 |
| Compact FNO | 0.11714 | 1.207e−3 | 2.525e−5 | 1.208e−3 | 16.91% / 41.71% | 2.438e−5 | 1.730e−5 |
| U-Net | 0.27780 | 3.568e−3 | 1.130e−6 | 3.569e−3 | 45.50% / 119.42% | 3.063e−4 | 2.097e−4 |
| POD + MLP | 0.15049 | 1.564e−3 | 3.427e−9 | 1.564e−3 | 17.97% / 52.78% | 2.313e−5 | 1.172e−5 |

POD reproduced the nearly fixed outlet closely, while its drop error was over twice that of standard FNO. A small outlet error alone gives little assurance about the pressure loss through the sample. Standard FNO's worst reciprocal-drop error was 49.14%, on validation row 59 (geometry 4). It predicted a drop of 0.02236 against 0.03335. A median alone would hide this case.

## Scope of evidence

The released target supports buffer differences and resolved gradients in lattice coordinates. Native pressure in Pa, gradient in Pa/m, an independently validated permeability in mD, per-pixel velocity and a mass-flux residual each require additional measurements or calibration. The author used native-plane density excess and a fitted coefficient against source mD labels. Copying that coefficient onto this band estimator would introduce an unmeasured bias. Uniform inlet velocity and knowledge of obstacle shape alone do not supply an interior velocity field. No physical loss was added. [Semantics and source comparison](../research/physical_semantics.md)

The four frozen models took 2.67, 0.75, 0.65 and 0.47 s respectively for this per-model measurement, including load, readout, export and checkpoint hashing. Peak allocated CUDA memory was 469.2, 311.2, 134.9 and 14.0 MiB. These are audit timings on the RTX 3070 Ti Laptop GPU. Warm inference latency is reported separately in the [model comparison](repeated_seed_summary.md). An initial run computed the rows but failed to write its JSON summary because NumPy float32 was not serializable. The scalar conversion was fixed and all four models were rerun to a new directory.

Reproduce with `python scripts/validate_physical.py --device cuda` in the pinned environment. A new local run contains one Parquet table per checkpoint with signed band means, drop, mask counts, gradient errors, row identifiers and out-of-range fractions. [Archived per-row evidence](runs/physical-cab9f66fd6)
