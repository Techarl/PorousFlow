# How pressure-prediction findings change with the numerical reference

The x2 and x4 comparisons score each fixed archived prediction twice on common physics-qualified geometries. The final sensitivity population also requires the finest attempted consecutive pair to pass physics at both levels and agree within 5% in both R and the active-core field. It is scored against the finer field of that pair. All relative drop denominators use the original training floor. [Per-geometry eligibility](eligibility.csv) · [Numerical sensitivity protocol](../../../research/g7_reference_sensitivity.md)

| Population | Assigned | Paired x2/x4 | Finest supported | Scored x4 | Scored x8 | Scored x16 |
|---|---|---|---|---|---|---|
| dev | 27 | 21 | 21 | 13 | 8 | 0 |
| real_dev | 14 | 14 | 14 | 14 | 0 | 0 |
| New Voronoi | 21 | 21 | 21 | 21 | 0 | 0 |
| New QSGS/RSPM | 21 | 16 | 14 | 11 | 3 | 0 |
| High porosity | 18 | 18 | 18 | 18 | 0 | 0 |
| Coarse-severed | 8 | 8 | 8 | 8 | 0 | 0 |
| train | 121 | 108 | 105 | 86 | 19 | 0 |

## Two primary contrasts

Entries give percentage change in mean absolute error relative to the ordinary core-plus-drop FNO. The two paired-grid columns use identical geometries. The finest-supported column can use a different subset. Its interval gives the raw pressure-unit change from 5,000 whole-group bootstrap draws. A supported beneficial effect requires all three paired seed estimates below zero and an interval entirely below zero.

| New population | Contrast | Endpoint | Paired x2 Δ % | Paired x4 Δ % | Finest n | Finest Δ % | Low 95% | High 95% | Consistent gain |
|---|---|---|---|---|---|---|---|---|---|
| New Voronoi | Balance amplitude | Core RMSE | 19.9 | 20 | 21 | 20 | -1.17e-05 | 0.000148 | No |
| New Voronoi | Balance amplitude | Drop MAE | 33.9 | 34 | 21 | 34 | 4.68e-05 | 0.000304 | No |
| New Voronoi | Add SDF | Core RMSE | -1.19 | -1.19 | 21 | -1.19 | -1.47e-05 | 6.72e-06 | No |
| New Voronoi | Add SDF | Drop MAE | -2.98 | -2.99 | 21 | -2.99 | -2.49e-05 | -3.93e-06 | No |
| New QSGS/RSPM | Balance amplitude | Core RMSE | -6.84 | -6.22 | 14 | -14.2 | -6.24e-05 | 8.46e-06 | No |
| New QSGS/RSPM | Balance amplitude | Drop MAE | 4.53 | 4.02 | 14 | 3.66 | -7.48e-05 | 0.000101 | No |
| New QSGS/RSPM | Add SDF | Core RMSE | -1.57 | -1.46 | 14 | -1.94 | -8.74e-06 | 8.45e-07 | No |
| New QSGS/RSPM | Add SDF | Drop MAE | 0.561 | 0.494 | 14 | 0.865 | -1.51e-05 | 1.87e-05 | No |
| High porosity | Balance amplitude | Core RMSE | -84 | -84 | 18 | -84 | -6.03e-05 | -4.15e-05 | Yes |
| High porosity | Balance amplitude | Drop MAE | -84.4 | -84.4 | 18 | -84.4 | -4.16e-05 | -1.85e-05 | Yes |
| High porosity | Add SDF | Core RMSE | -4.43 | -4.43 | 18 | -4.43 | -9.17e-06 | 2.16e-06 | No |
| High porosity | Add SDF | Drop MAE | -17.8 | -17.9 | 18 | -17.9 | -1.36e-05 | 1.69e-08 | No |
| Coarse-severed | Balance amplitude | Core RMSE | 36.4 | 36.9 | 8 | 36.9 | 0.000115 | 0.000508 | No |
| Coarse-severed | Balance amplitude | Drop MAE | 94 | 99.1 | 8 | 99.1 | 0.000626 | 0.00124 | No |
| Coarse-severed | Add SDF | Core RMSE | -1.86 | -2.1 | 8 | -2.1 | -3.41e-05 | 1.92e-07 | No |
| Coarse-severed | Add SDF | Drop MAE | -2.66 | -2.81 | 8 | -2.81 | -7.7e-05 | 2.18e-05 | No |

[All paired effects](paired_effects.csv) · [Change of effect between meshes](paired_effect_mesh_interaction.csv) · [Finest supported effects](finest_supported_effects.csv)

## Absolute ability and numerical scale

Errors are per-geometry averages across fitted seeds. Relative core error is ordinary nonfloored L2. The last two columns show how often the mixed FNO's absolute error against x4 exceeds the x2→x4 difference, and the median of their per-case ratio on the paired population. This ratio compares two measured errors and carries no continuum error bound.

| New population | Metric | Lowest at x2¹ | Lowest at x4¹ | Finest mixed FNO error | Finest ridge error | Fraction above mesh difference | Median ratio |
|---|---|---|---|---|---|---|---|
| New QSGS/RSPM | Core RMSE | Geometry POD | Geometry POD | 0.000173 | 0.000115 | 1 | 47.2 |
| New QSGS/RSPM | Drop MAE | Geometry POD / Geometry ridge | Geometry POD / Geometry ridge | 0.000291 | 0.000186 | 1 | 35.6 |
| New Voronoi | Core RMSE | Geometry POD | Geometry POD | 0.000369 | 2.85e-05 | 1 | 408 |
| New Voronoi | Drop MAE | Geometry POD / Geometry ridge | Geometry POD / Geometry ridge | 0.000634 | 4.95e-05 | 1 | 374 |
| High porosity | Core RMSE | Geometry POD | Geometry POD | 9.52e-06 | 1.88e-06 | 1 | 546 |
| High porosity | Drop MAE | Geometry POD / Geometry ridge | Geometry POD / Geometry ridge | 5.38e-06 | 2.39e-06 | 1 | 224 |
| Coarse-severed | Core RMSE | Geometry ridge | Geometry ridge | 0.00121 | 0.000278 | 1 | 55.2 |
| Coarse-severed | Drop MAE | Geometry POD / Geometry ridge | Geometry POD / Geometry ridge | 0.00191 | 0.00042 | 1 | 48.5 |

¹ Lowest among the four specified neural comparators and two geometry predictors. The two geometry predictors share the same tap amplitude. Ties within relative tolerance 10⁻¹² share a cell. The full files also include zero and training statistics, all other neural recipes, and geometric comparators refitted at x2 and x4 on identical training cases. [Fixed model and refitted baseline means](paired_means.csv) · [Ratios by endpoint](model_vs_numerical_difference.csv) · [Supported absolute, relative and resistance errors](finest_supported_means.csv)

[Return to main findings](../../g7_research.md)
