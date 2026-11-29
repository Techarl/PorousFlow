# Unified pressure model fitting and development measurements

The selection seal covers 17 predictors fit on 126 qualified training geometries and selected on 17 development geometries. All FNO pairs at a given seed started from exactly the same parameter bytes. The full checkpoints, fit data contract, selection history and timing definitions are linked below.

## CNN learning-rate screening

| Learning rate | Chosen epoch / 35 | Dev score (lattice pressure) | GPU job wall time (s) |
|---:|---:|---:|---:|
| 0.0005 | 35 | 8.91115e-05 | 9.28 |
| 0.002 | 35 | 6.91096e-05 | 5.05 |

The final CNN uses learning rate 0.002. The score sums average per-geometry active core RMSE and tap-drop MAE. Each is in the same pressure units.

## Final fits

| Variant | Seed | Selected epoch | Fit wall time (s) | Parameters / stored coefficients | GPU inference (ms) | Dev predicted/true drop SD | Dev drop Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| fno_fill_base | 42 | 100 | 20.34 | 252,001 | 6.3125 | 0.5011 | 0.939 |
| fno_fill_base | 43 | 95 | 16.93 | 252,001 | 4.7418 | 0.4757 | 0.958 |
| fno_fill_base | 44 | 100 | 19.09 | 252,001 | 4.2541 | 0.4645 | 0.939 |
| fno_fill_engineering | 42 | 100 | 24.31 | 252,001 | 4.8802 | 0.3948 | 0.939 |
| fno_fill_engineering | 43 | 100 | 31.51 | 252,001 | 4.6775 | 0.3826 | 0.924 |
| fno_fill_engineering | 44 | 100 | 28.96 | 252,001 | 5.6597 | 0.3619 | 0.912 |
| fno_sdf_base | 42 | 60 | 29.48 | 252,001 | 5.6891 | 0.4567 | 0.931 |
| fno_sdf_base | 43 | 95 | 29.47 | 252,001 | 5.5634 | 0.4940 | 0.958 |
| fno_sdf_base | 44 | 100 | 28.89 | 252,001 | 4.6768 | 0.4746 | 0.944 |
| fno_sdf_engineering | 42 | 100 | 32.00 | 252,001 | 5.8320 | 0.3988 | 0.939 |
| fno_sdf_engineering | 43 | 100 | 31.34 | 252,001 | 4.3255 | 0.4164 | 0.936 |
| fno_sdf_engineering | 44 | 100 | 31.45 | 252,001 | 4.4675 | 0.3863 | 0.917 |
| cnn | 42 | 35 | 20.70 | 117,185 | 3.2079 | 0.5475 | 0.904 |
| cnn | 43 | 70 | 20.64 | 117,185 | 2.6732 | 0.5957 | 0.968 |
| cnn | 44 | 70 | 20.04 | 117,185 | 3.0013 | 0.5842 | 0.968 |
| low_rank | 0 | — | 0.08 | 14,088 | 1.1502 | 0.4325 | 0.650 |
| scalar | 0 | — | 0.04 | 769 | 0.5219 | 0.4321 | 0.645 |

Geometry-only variation in the development predictions checks for collapse to a constant. A high variation ratio alone does not establish accurate drops. Neural fits used one GPU. Ridge and low-rank fits used CPU. All inference entries used the same GPU, synchronized protocol and precomputed features.

## Pressure amplitude and residual shape

The observed-fluid fits use the 74,970 active core observations in training; 0 core sites are active in every training geometry. Missing cells carry zero statistical weight. Centering and rank-k bases use training data. True drops define the linear trend between the two fixed taps. The detrended development projection and the fitted coefficients below use observed development labels and are oracle diagnostics.

| Target | Training observed variance explained, ranks 1 / 2 / 4 / 8 | Rank-1 absolute Spearman with train drop | Rank-8 dev oracle pressure RMSE |
|---|---:|---:|---:|
| fluid | 85.36% / 90.23% / 95.83% / 98.36% | 0.9846 | 1.56813e-05 |
| detrended | 39.58% / 64.68% / 83.36% / 94.02% | 0.1486 | 1.5041e-05 |

The detrended centered energy is 20.15% of the centered fluid pressure energy on the same training observations. Because the line is fixed by the two taps, it can underfit or overcorrect local shape. These variance results describe label structure; the low-rank predictor in the table above infers coefficients from geometry.

The full numerical arrays and run contracts are in [pressure modes](train_pressure_modes.json), [selection and epoch traces](selection.json), [training references](train_contract.json), [evaluation receipt](evaluation.json) and [inference timing](inference_cost.csv). [Input, objective and inference definitions](../../research/g6_model_comparison.md).

Regenerate this report after evaluation with `python scripts/g6_models_modes.py` followed by `python scripts/g6_models_report.py`.

The [GPU stage meter](worker_cost.json) recorded 416.34 wall seconds across 2 train/evaluation attempts including setup within these workers.
