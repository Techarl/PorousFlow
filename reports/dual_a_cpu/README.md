# Sandstone pressure-field experiment

All four published files (962,220,640 bytes) were already on disk and passed their publisher SHA-256 checks. Every geometry and encoded solution is finite, nonconstant and in the released [0,1] range. They share float32 [N,1,320,256] fields with flow along x, a 256-square material core at x=[32,288), and 32-cell inlet and outlet buffers. Smooth has 798 training plus 100 validation rows. Rough has 513 plus 57. All 570 Rough inputs have fractional solid fill, retained throughout training and scoring. The combined models fitted all 1,311 released training pairs. [Version 2](https://data.mendeley.com/datasets/29m6gyhy2r/2) · [File-level audit](run.json) · [Row manifest](manifest.csv)

The publisher assigns both sandstone domains to lbmpy TRT with a velocity inlet and fixed-density outlet. The documented nominal 2D setup uses D2Q9, inlet velocity 0.00008, outlet density one, no-slip solids and transverse walls. For each file the stored pressure channel z encodes lattice density as a square-root min-max transform. We used the file's own minimum a and maximum b to decode each cell into lattice gauge pressure p=((a-1)+(b-a) z²)/3. The Smooth range in density is [0.9999266267, 1.1068234444] and the Rough range is [0.9995691180, 1.0525214672]. Each family has matching train and validation bounds. This supports pooling as a predictor of the released numerical fields in common coordinates. Individual CFD input decks, exact historical normalization fit set, physical pressure calibration and per-row convergence histories remain unknown. [Simulation driver](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/lbmpy/LBM2D.py) · [Physical semantics](../../research/physical_semantics.md)

## How many distinct geometries?

The release provides 1,311 training fields on 1,309 unique stored grids. Two further pairs have nearly the same geometry. Joining all evidence gives 1,307 identifiable training groups (794 Smooth and 513 Rough). The 157 official validation rows belong to 157 distinct groups. Each row keeps its original simulation name and weight. The prior duplicate analysis documents differing pressure targets for the two archived time suffixes of ID 188. [Prior duplicate-label analysis](../smooth_duplicate_labels.md)

The audit compared simulation names, numeric geometry IDs, exact fill, rotations and reflections (D4) of full grids, D4 of the central core, and D4 of the thresholded core. It additionally tested soft pore intersection-over-union ≥0.90 across all 1,076,778 distinct row pairs and eight orientations. Block averaging gives a lower bound on pixelwise L1 distance by the triangle inequality, allowing safe pruning before evaluating the exact 256×256 core. The two further pairs at Smooth rows (13,104) and (491,517) have IoU 0.995835 and 0.995000. All four matching pairs reside in training. All identified relatives stay together in the internal split. Spatial translations, crops and more distant relatives may escape these tests. The Geng collection describes distinct generated sets but does not provide a family tree linking each released simulation row to a parent realization. These data support a released-file and geometric-group validation claim. They do not establish specimen-level independence. [Pair details](near_duplicates.json) · [Original image repository](https://github.com/gengshaoyang/2D-porous-media-images)

## Actual CPU fits

The pressure basis is an eight-mode randomized SVD of centered training fields on the complete stored grid. Ridge predicts its coefficients from an 8×8 solid-fraction map plus directional pore fraction and interface variation statistics. Each fit learned the field mean, basis, geometry feature scaling and ridge coefficients exclusively on its training rows. Rank 8, seed 42 and ridge penalty 100 were fixed in the script. The projected-input comparison computes the same features after 4×4 area averaging. Both arms predict on the complete stored grid; this compares two input representations. Original solver-grid VTIs were unavailable.

The official files were used only for scoring these CPU models. One further check assigns the first one-eighth of stable, sorted geometry-group hashes in each domain to internal development. It trained on 1,146 rows (697 Smooth, 449 Rough) and scored 165 (101 Smooth, 64 Rough). The remaining 157 official rows were outside this internal experiment. No hyperparameters were selected on either set. The official files have been used in historical development. A new external pressure test is unavailable here.

| Training rows | Predictor | Smooth fluid RMSE | Rough fluid RMSE | Smooth drop MAE | Rough drop MAE |
|---|---|---:|---:|---:|---:|
| Smooth 798 | POD Ridge | 0.001186 | 0.003528 | 0.001822 | 0.005556 |
| Rough 513 | POD Ridge | 0.002216 | 0.000950 | 0.003540 | 0.001344 |
| Combined 1,311 | Mean training field | 0.002238 | 0.001946 | 0.003476 | 0.002953 |
| Combined 1,311 | POD Ridge | 0.001183 | 0.001452 | 0.001826 | 0.002171 |
| Combined 1,311 | POD Ridge, projected inputs | 0.001431 | 0.001492 | 0.002212 | 0.002220 |

Averaging is per row. Fluid RMSE and relative L2 use open-fraction weights (1−fill) throughout each field. Drop uses weighted mean pressure at x=[0,12) minus the mean at [308,320). Combined POD Ridge improves both domains' pressure and drop over the combined mean predictor. Its Rough field RMSE is 53% higher than the Rough-only fit. The mean relative L2 on Rough is 2.515 (Smooth 0.422). On this metric the zero predictor attains 1.0 by construction. Lower absolute error coexists with large fractional error on small-amplitude fields. Rough/Smooth 90th-percentile drop errors for combined POD are 0.004150/0.003102. Model latency for a single geometry is about 1 ms with one CPU thread on this host, including feature generation and full-field reconstruction, excluding file reads and scoring. Combined POD fitting takes about 1.5 s. The native-input model requires 2,956,064 parameter and scaler bytes. The archive also includes the projected-input fit. [All metrics including zero, projected and transfer results](summary.csv) · [Per-row errors](scores.csv) · [Per-group errors](group_scores.csv)

## Reproduce

From the root of this worktree, in the project's porousflow environment:

```powershell
python scripts/dual_a_cpu.py --data ../repo/data/raw
```

For a fresh checkout, run the project's sandstone downloader and omit the data argument. The experiment verifies the publisher hashes before training and writes four reloadable NumPy archives, the split manifest, the nearest-pair audit, every model's predictions of pressure drop and field-relative metrics, and wall times under this directory. The script's predict(state, fill, "pod_ridge") accepts the arrays in combined.npz and a float32 [320,256] stored-grid geometry. It returns lattice gauge pressure. The encoded metrics re-encode physical predictions with each reference file's local bounds, with below-minimum excursions counted and clipped at zero for that readout. [Training code](../../scripts/dual_a_cpu.py) · [Combined checkpoint](combined.npz)
