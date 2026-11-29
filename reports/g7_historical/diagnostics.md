# Absolute ability of the archived G6 models

All 17 G6 predictors used the published best checkpoint on both the 126 training and 17 development geometries. The split, features, gauge and fixed taps were the same on both sides. Training and development had 97 and 12 geometry groups. Rows below average per-geometry errors, then the three separately measured FNO seeds. The first three numerical columns show relative core L2, mean absolute relative drop error and absolute drop MAE in units of 10⁻⁶ lattice pressure. Relative denominators use a training-only drop floor of 3.691 × 10⁻⁷. [All 5,522 member–geometry predictions and metrics](rows.parquet) · [Per-seed metrics, bins, tails, sign and baseline skill](summary.csv)

| Predictor | Population | Core relative L2 | Relative drop error | Drop MAE × 10⁶ |
|---|---|---:|---:|---:|
| Zero pressure | Train / dev | 100% / 100% | 100% / 100% | 61.9 / 88.4 |
| Training mean field | Train / dev | 355% / 300% | 334% / 330% | 50.3 / 77.8 |
| Five geometry descriptors + linear pressure profile | Train / dev | 52.7% / 43.7% | 34.8% / 26.1% | 24.1 / 27.8 |
| Fill FNO, full-grid loss | Train / dev | 55.2% / 99.5% | 17.4% / 52.9% | 3.69 / 41.7 |
| Fill FNO, core + drop loss | Train / dev | 90.9% / 167.1% | 7.3% / 90.3% | 0.887 / 46.1 |
| Tuned CNN, core + drop loss | Train / dev | 96.6% / 116.9% | 29.4% / 46.4% | 9.21 / 30.6 |

For the baseline FNO, the five weakest development responses had mean core relative L2 196% and drop-relative error 86.5%. The middle five gave 63.2% and 35.4%; the strongest seven gave 56.7% and 41.3%. The geometry log-ridge baseline gave weak-bin errors 49.9% and 41.5%. On the previously read 22 high-porosity cases, the FNO achieved 220% relative field L2 and 78.4% relative drop error, versus 45.7% and 36.6% for the simple profile. The engineering-loss FNO predicted negative drop in 39.4% of high-porosity member–geometry predictions. The weak-response failure is visible even on the training set, and the train-to-development gap adds a separate generalization problem. On 35 old Voronoi cases the engineering FNO achieved lower absolute drop MAE than the geometry ridge (36.4 versus 68.7 × 10⁻⁶), with mean relative drop error still 79.4%. All old held-out populations now serve as historical diagnostics.

The 126 training drops span a factor of 254; the largest 13 supply 67.9% of the squared drop sum. This is a property of the targets. Actual optimizer gradients depend on errors and model sensitivities. The training-defined interval bins and per-geometry data allow independent recomputation. The predicted spread and a linear pressure-profile fit are distinct quantities from physical accuracy.

A secondary fixed comparator keeps exactly the same positive geometry-predicted amplitude and learns a rank-8 unit-drop residual shape. Its development relative core L2 is 41.9% versus 43.7% for the linear shape; absolute core RMSE increases slightly from 20.57 to 20.76 × 10⁻⁶. Drop errors match by construction. Its relative field L2 on old seen-family cases is 69.6% versus 78.5% and on old Voronoi cases 98.8% versus 102.1%. This separates the shape contribution under the same estimated amplitude. [Shape fit and inference rule](../../research/g7_amplitude_shape.md)

For the historical fixture, actual volumetric Q is the mean upstream tap-section integral of uₓ at unit depth. The observed ratio to the prescribed Q ranges from 0.98939 to 0.98959 across all 251 geometries. Each engineering row archives Δp, actual Q and R=Δp/Q; pressure-only prediction divides its own tap drop by the prescribed Q. The MAC branch has its own directly integrated staggered-face flux in common units. [Hydraulic readouts](hydraulic_readouts.csv) · [Fit parameters and exact input hashes](receipt.json)

Run `python scripts/g7_historical_models.py` in the restored G6 environment; this command does not retrain neural weights. A separate new 2× optimization trial tests whether the duration of the original schedule materially contributed to the observed gap.
