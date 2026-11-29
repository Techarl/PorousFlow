# Results on the frozen numerical geometries

Pressure and drop are in lattice units. Absolute errors below are multiplied by 100,000 to make the displayed figures easier to read. Each geometry has equal weight. Neural model rows average the three separately scored seed results. The p90 column is the mean of the three within-seed 90th percentiles. The two ridge baselines are deterministic. The CNN has two screened learning rates. All model choices used the development split.

## Unseen QSGS/RSPM (35 geometries)

| Predictor | Core RMSE | Core rel. L2 (%) | Near-wall RMSE | Buffer RMSE | Full RMSE | Drop MAE | Drop bias | Drop p90 abs. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FNO fill / full grid | 3.78 | 104 | 3.87 | 3.67 | 2.97 | 4.66 | -1.45 | 12.9 |
| FNO fill + SDF / full grid | 3.79 | 103 | 3.89 | 3.68 | 2.98 | 4.67 | -1.63 | 13.1 |
| FNO fill / core + drop | 4.11 | 145 | 4.18 | 4.76 | 5.07 | 5.09 | -1.5 | 12.8 |
| FNO fill + SDF / core + drop | 4.09 | 139 | 4.16 | 4.66 | 5.12 | 5.02 | -1.51 | 12.8 |
| Multi-scale CNN / core + drop | 3.89 | 122 | 3.96 | 5.05 | 5.05 | 4.97 | -1.67 | 12.3 |
| Predicted rank-8 field | 5.14 | 240 | 5.21 | 4.81 | 5.01 | 6.8 | 0.172 | 12.6 |
| Direct drop ridge | — | — | — | — | — | 6.86 | 0.292 | 12.1 |

## Held-out Voronoi (35 geometries)

| Predictor | Core RMSE | Core rel. L2 (%) | Near-wall RMSE | Buffer RMSE | Full RMSE | Drop MAE | Drop bias | Drop p90 abs. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FNO fill / full grid | 3.18 | 111 | 3.19 | 3.81 | 2.66 | 5.23 | 5.22 | 9.36 |
| FNO fill + SDF / full grid | 3.17 | 110 | 3.18 | 3.73 | 2.63 | 5.09 | 5.07 | 8.88 |
| FNO fill / core + drop | 2.82 | 108 | 2.85 | 3.5 | 4.98 | 3.64 | 3.47 | 7.74 |
| FNO fill + SDF / core + drop | 2.93 | 111 | 2.96 | 3.63 | 5.24 | 3.88 | 3.81 | 8.19 |
| Multi-scale CNN / core + drop | 5.92 | 153 | 5.97 | 7.25 | 8.17 | 9.98 | 9.93 | 19.2 |
| Predicted rank-8 field | 2.73 | 104 | 2.73 | 3.11 | 3.43 | 4.39 | 1.63 | 8 |
| Direct drop ridge | — | — | — | — | — | 4.41 | 1.67 | 7.97 |

## Higher-porosity QSGS/RSPM (22 geometries)

| Predictor | Core RMSE | Core rel. L2 (%) | Near-wall RMSE | Buffer RMSE | Full RMSE | Drop MAE | Drop bias | Drop p90 abs. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FNO fill / full grid | 0.31 | 220 | 0.312 | 0.253 | 0.285 | 0.205 | 0.148 | 0.479 |
| FNO fill + SDF / full grid | 0.278 | 201 | 0.28 | 0.24 | 0.26 | 0.177 | 0.0953 | 0.405 |
| FNO fill / core + drop | 0.599 | 484 | 0.657 | 0.588 | 0.655 | 0.435 | 0.0255 | 0.905 |
| FNO fill + SDF / core + drop | 0.526 | 428 | 0.585 | 0.54 | 0.589 | 0.398 | -0.0484 | 0.808 |
| Multi-scale CNN / core + drop | 0.45 | 381 | 0.454 | 0.9 | 0.621 | 0.421 | -0.365 | 0.751 |
| Predicted rank-8 field | 2.21 | 2.1e+03 | 2.19 | 4.74 | 3.07 | 6.7 | -6.16 | 14.6 |
| Direct drop ridge | — | — | — | — | — | 6.53 | -5.91 | 14.4 |

## Paired changes

Entries give the percent change in geometry-averaged error and the descriptive 95% paired group-bootstrap interval, scaled by the observed baseline mean. Negative values indicate a lower error. A star marks a reduction at all three seeds with an upper interval below zero. Intervals apply within a particular population. They have no adjustment for multiple comparisons.

| Contrast | Metric | Unseen QSGS/RSPM | Held-out Voronoi | Higher-porosity QSGS/RSPM |
|---|---|---:|---:|---:|
| SDF at base loss | Core RMSE | +0.4% [-0.5, +1.4] | -0.2% [-1.6, +1.3] | -10.2% [-14.5, -6.2] ★ |
| SDF at base loss | Drop MAE | +0.2% [-2.3, +2.5] | -2.8% [-4.8, -1.1] | -13.7% [-24.1, -3.0] ★ |
| SDF at engineering loss | Core RMSE | -0.4% [-1.3, +0.5] | +3.8% [+2.4, +5.2] | -12.1% [-16.1, -8.3] ★ |
| SDF at engineering loss | Drop MAE | -1.3% [-2.9, +0.2] | +6.7% [+3.9, +9.3] | -8.5% [-19.0, +1.2] |
| Engineering loss at fill | Core RMSE | +8.7% [+3.2, +14.3] | -11.2% [-17.9, -4.1] ★ | +93.3% [+73.8, +112.9] |
| Engineering loss at fill | Drop MAE | +9.2% [-2.8, +21.0] | -30.5% [-39.4, -21.2] ★ | +112.6% [+62.6, +168.9] |
| Engineering loss at SDF | Core RMSE | +7.9% [+2.8, +13.0] | -7.7% [-13.8, -1.2] | +89.2% [+73.2, +105.9] |
| Engineering loss at SDF | Drop MAE | +7.6% [-3.5, +18.7] | -23.7% [-32.0, -15.2] ★ | +125.2% [+74.6, +179.5] |

The machine-readable tables include development and individual material parents, weak-drop counts, all seed means, and the actual three-member ensemble readouts. Confidence limits for the two material case series are left empty. [Member summaries](model_summary.csv) · [Per-seed results](per_seed.csv) · [Paired differences](paired_effects.csv) · [Actual ensembles](ensembles.parquet) · [Full-grid metrics](full_field.parquet)
