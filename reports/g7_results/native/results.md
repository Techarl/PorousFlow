# Native-resolution geometry — matched model comparisons

Each neural member received 3,200 updates on 111 qualified training geometries. Checkpoint selection used 22 qualified development cases. In member tables, compute per-case errors first, then take the mean over cases and seeds. Ensemble tables average pressure fields first. Positive skill means a lower error than the named baseline on the same geometries.

Pressure errors use this fixture's common numerical pressure units. R is fixed-tap pressure difference divided by actual integrated flow for the reference, and by prescribed flow for predictions. The zero predictor gives unit ordinary relative core L2. A single material parent has no across-parent interval. The group bootstrap averages the three paired seed differences within each case and draws whole geometry groups 5,000 times.

[Per-seed, tail and binned results](skill_by_member_and_bin.csv) · [Full field and flow](field_and_flow_summary.csv) · [Paired baseline skill and intervals](paired_baseline_skill.csv) · [Amplitude/shape error decomposition](amplitude_and_shape_mse.csv)

## Registered ablations

Negative differences favor the candidate. Both primary endpoints are shown for every synthetic held-out population. The complete table retains secondary effects, relative endpoints and development parents. A reported interval applies within that population, without multiplicity correction.

| Population | Change | Endpoint | Cases | Base | Candidate | Δ % | Δ low 95% | Δ high 95% | All seeds lower |
|---|---|---|---|---|---|---|---|---|---|
| test_family | SDF at core plus drop | core_rmse | 21 | 0.000308 | 0.000305 | -1.19 | -1.47e-05 | 6.73e-06 | 0 |
| test_family | SDF at core plus drop | drop_abs | 21 | 0.000475 | 0.000461 | -2.98 | -2.49e-05 | -3.94e-06 | 0 |
| test_family | Amplitude balance at core plus drop | core_rmse | 21 | 0.000308 | 0.00037 | 19.9 | -1.17e-05 | 0.000148 | 0 |
| test_family | Amplitude balance at core plus drop | drop_abs | 21 | 0.000475 | 0.000636 | 33.9 | 4.67e-05 | 0.000304 | 0 |
| test_id | SDF at core plus drop | core_rmse | 16 | 0.000332 | 0.000327 | -1.57 | -1.02e-05 | -4.72e-07 | 1 |
| test_id | SDF at core plus drop | drop_abs | 16 | 0.000477 | 0.00048 | 0.561 | -1.33e-05 | 1.76e-05 | 0 |
| test_id | Amplitude balance at core plus drop | core_rmse | 16 | 0.000332 | 0.000309 | -6.84 | -5.46e-05 | 1.13e-05 | 1 |
| test_id | Amplitude balance at core plus drop | drop_abs | 16 | 0.000477 | 0.000499 | 4.53 | -5.55e-05 | 0.000102 | 0 |
| test_porosity | SDF at core plus drop | core_rmse | 18 | 5.95e-05 | 5.69e-05 | -4.43 | -9.17e-06 | 2.16e-06 | 1 |
| test_porosity | SDF at core plus drop | drop_abs | 18 | 3.45e-05 | 2.84e-05 | -17.8 | -1.35e-05 | 5.15e-08 | 1 |
| test_porosity | Amplitude balance at core plus drop | core_rmse | 18 | 5.95e-05 | 9.53e-06 | -84 | -6.03e-05 | -4.15e-05 | 1 |
| test_porosity | Amplitude balance at core plus drop | drop_abs | 18 | 3.45e-05 | 5.4e-06 | -84.4 | -4.16e-05 | -1.85e-05 | 1 |
| test_topology | SDF at core plus drop | core_rmse | 8 | 0.000903 | 0.000886 | -1.86 | -3.2e-05 | 1.11e-06 | 0 |
| test_topology | SDF at core plus drop | drop_abs | 8 | 0.00101 | 0.000983 | -2.66 | -7.7e-05 | 2.18e-05 | 0 |
| test_topology | Amplitude balance at core plus drop | core_rmse | 8 | 0.000903 | 0.00123 | 36.4 | 0.000115 | 0.000514 | 0 |
| test_topology | Amplitude balance at core plus drop | drop_abs | 8 | 0.00101 | 0.00196 | 94 | 0.000626 | 0.00124 | 0 |

[Complete paired effects including full → core → core + drop](paired_effects.csv)

## test_family

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 21 | 6.67e-05 | 2.08 | 0.000125 | 0.000102 | 1.3 | 2.83 | 3.2 | 0 |
| fill_core | 21 | 0.00033 | 5.8 | 0.000356 | 0.000367 | 3.6 | 5.06 | 11.5 | 0 |
| fill_drop | 21 | 0.000308 | 6.22 | 0.000353 | 0.000475 | 4.79 | 8.92 | 14.8 | 0 |
| fill_full | 21 | 0.000301 | 4.69 | 0.000266 | 0.000503 | 4.4 | 7.39 | 15.7 | 0 |
| fill_mixed | 21 | 0.00037 | 6 | 0.000419 | 0.000636 | 5.6 | 11.4 | 19.9 | 0 |
| geometry_amplitude_pod | 21 | 2.86e-05 | 0.581 | 2.39e-05 | 5.1e-05 | 0.553 | 0.98 | 1.59 | 0 |
| geometry_log_ridge_profile | 21 | 2.92e-05 | 0.578 | 2.42e-05 | 5.1e-05 | 0.553 | 0.98 | 1.59 | 0 |
| mean_drop_profile | 21 | 0.000201 | 8.59 | 0.000175 | 0.000361 | 8.47 | 15.9 | 11.3 | 0 |
| sdf_drop | 21 | 0.000305 | 6.16 | 0.000355 | 0.000461 | 4.59 | 8.86 | 14.4 | 0.0159 |
| train_mean_field | 21 | 0.000173 | 7.48 | 0.000161 | 0.000361 | 8.47 | 15.9 | 11.3 | 0 |
| zero | 21 | 5.33e-05 | 1 | 4.48e-05 | 9.71e-05 | 1 | 1 | 3.03 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 1.4 | 6.33e-05 | 1.05 | -1.43 | -0.895 |
| fill_drop | 5.62 | 0.000474 | 4.77 | -8.72 | -7.62 |
| fill_mixed | 5.62 | 0.000635 | 5.59 | -8.71 | -9.1 |
| sdf_drop | 5.48 | 0.000459 | 4.53 | -8.49 | -7.19 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 21 | 10 | 11 | 10 | 0 | 1 | 0 |
| drop_rel | 21 | 18 | 11 | 11 | 7 | 0 | 0.389 |
| core_rel | 21 | 19 | 12 | 12 | 7 | 0 | 0.368 |

## test_id

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 16 | 0.000302 | 5.34 | 0.000334 | 0.000467 | 2.77 | 7.63 | 14.6 | 0.0625 |
| fill_core | 16 | 0.000324 | 5.68 | 0.000306 | 0.000473 | 1.96 | 4.7 | 14.8 | 0 |
| fill_drop | 16 | 0.000332 | 9.56 | 0.00032 | 0.000477 | 2.02 | 4.82 | 14.9 | 0.0625 |
| fill_full | 16 | 0.000307 | 4.95 | 0.000254 | 0.000474 | 2.17 | 4.52 | 14.8 | 0 |
| fill_mixed | 16 | 0.000309 | 1.91 | 0.00029 | 0.000499 | 0.789 | 1.44 | 15.6 | 0.0208 |
| geometry_amplitude_pod | 16 | 0.000211 | 0.623 | 0.000162 | 0.000325 | 0.469 | 0.757 | 10.2 | 0 |
| geometry_log_ridge_profile | 16 | 0.000228 | 0.716 | 0.000171 | 0.000325 | 0.469 | 0.757 | 10.2 | 0 |
| mean_drop_profile | 16 | 0.000338 | 26.2 | 0.000271 | 0.000542 | 24 | 93.7 | 16.9 | 0 |
| sdf_drop | 16 | 0.000327 | 8.64 | 0.000316 | 0.00048 | 2.32 | 6.13 | 15 | 0.0833 |
| train_mean_field | 16 | 0.000328 | 23 | 0.000266 | 0.000542 | 24 | 93.7 | 16.9 | 0 |
| zero | 16 | 0.000341 | 1 | 0.000277 | 0.000599 | 1 | 1 | 18.7 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 4.22 | 0.000446 | 2.71 | -4.89 | -4.79 |
| fill_drop | 7.34 | 0.000475 | 1.74 | -9.25 | -2.71 |
| fill_mixed | 1.52 | 0.000495 | 0.711 | -1.11 | -0.518 |
| sdf_drop | 6.52 | 0.000473 | 1.77 | -8.11 | -2.78 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 16 | 4 | 5 | 2 | 2 | 3 | 0.5 |
| drop_rel | 16 | 4 | 5 | 1 | 3 | 4 | 0.75 |
| core_rel | 16 | 6 | 4 | 2 | 4 | 2 | 0.667 |

## dev

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 22 | 0.000343 | 4.07 | 0.000409 | 0.000528 | 1.57 | 4.17 | 16.5 | 0.0303 |
| fill_core | 22 | 0.000309 | 4.41 | 0.000313 | 0.000489 | 1.69 | 3.43 | 15.3 | 0.0152 |
| fill_drop | 22 | 0.000327 | 6.31 | 0.00034 | 0.000455 | 1.91 | 4.3 | 14.2 | 0.0152 |
| fill_full | 22 | 0.000321 | 3.62 | 0.000261 | 0.000445 | 1.24 | 3.64 | 13.9 | 0 |
| fill_mixed | 22 | 0.000305 | 2.01 | 0.000301 | 0.000472 | 0.843 | 1.39 | 14.8 | 0.0152 |
| geometry_amplitude_pod | 22 | 0.000263 | 0.691 | 0.000213 | 0.000414 | 0.519 | 0.884 | 12.9 | 0 |
| geometry_log_ridge_profile | 22 | 0.000272 | 0.713 | 0.000218 | 0.000414 | 0.519 | 0.884 | 12.9 | 0 |
| mean_drop_profile | 22 | 0.000359 | 18.1 | 0.000301 | 0.000594 | 14.5 | 51.6 | 18.6 | 0 |
| sdf_drop | 22 | 0.000324 | 5.84 | 0.00034 | 0.000461 | 1.67 | 3.71 | 14.4 | 0.0152 |
| train_mean_field | 22 | 0.000355 | 15.9 | 0.000298 | 0.000594 | 14.5 | 51.6 | 18.6 | 0 |
| zero | 22 | 0.000377 | 1 | 0.000317 | 0.000664 | 1 | 1 | 20.7 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 3.2 | 0.000495 | 1.44 | -3.49 | -1.78 |
| fill_drop | 4.88 | 0.000452 | 1.67 | -5.84 | -2.22 |
| fill_mixed | 1.66 | 0.000468 | 0.781 | -1.33 | -0.506 |
| sdf_drop | 4.48 | 0.000455 | 1.59 | -5.28 | -2.06 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 22 | 6 | 6 | 1 | 5 | 5 | 0.833 |
| drop_rel | 22 | 6 | 6 | 1 | 5 | 5 | 0.833 |
| core_rel | 22 | 6 | 6 | 0 | 6 | 6 | 1 |

## real_dev/aluminum_foam_CT

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 7 | 4.28e-05 | 7.93 | 5.39e-05 | 2.84e-05 | 3 | 5.78 | 0.887 | 0.19 |
| fill_core | 7 | 3.86e-05 | 7.48 | 3.94e-05 | 3.01e-05 | 3.52 | 7.15 | 0.941 | 0.0476 |
| fill_drop | 7 | 5.28e-05 | 9.52 | 5.65e-05 | 3.09e-05 | 3.62 | 8.4 | 0.966 | 0.19 |
| fill_full | 7 | 3.59e-05 | 6.5 | 3.5e-05 | 4.29e-05 | 4.48 | 7.77 | 1.34 | 0 |
| fill_mixed | 7 | 1.41e-05 | 2.36 | 1.51e-05 | 7.89e-06 | 0.792 | 1.47 | 0.247 | 0 |
| geometry_amplitude_pod | 7 | 1.73e-06 | 0.257 | 1.5e-06 | 1.09e-06 | 0.118 | 0.195 | 0.0341 | 0 |
| geometry_log_ridge_profile | 7 | 1.7e-06 | 0.249 | 1.49e-06 | 1.09e-06 | 0.118 | 0.195 | 0.0341 | 0 |
| mean_drop_profile | 7 | 0.00025 | 46.4 | 0.000251 | 0.000447 | 47.2 | 69.8 | 14 | 0 |
| sdf_drop | 7 | 5.4e-05 | 9.8 | 5.67e-05 | 2.82e-05 | 3.37 | 7.31 | 0.882 | 0.19 |
| train_mean_field | 7 | 0.000219 | 40.7 | 0.00023 | 0.000447 | 47.2 | 69.8 | 14 | 0 |
| zero | 7 | 6.52e-06 | 1 | 6.41e-06 | 1.1e-05 | 1 | 1 | 0.343 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 5.94 | 1.97e-05 | 2.2 | -22.8 | -17.7 |
| fill_drop | 7.28 | 2.83e-05 | 3.42 | -28.2 | -28 |
| fill_mixed | 1.91 | 6.6e-06 | 0.681 | -6.68 | -4.76 |
| sdf_drop | 7.52 | 2.59e-05 | 3.2 | -29.2 | -26.1 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 7 | 0 | 0 | 0 | 0 | 0 | — |
| drop_rel | 7 | 1 | 0 | 0 | 1 | 0 | 1 |
| core_rel | 7 | 3 | 0 | 0 | 3 | 0 | 1 |

## real_dev/carbon_electrode_reconstruction

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 7 | 5.63e-05 | 2.49 | 7.1e-05 | 1.83e-05 | 0.42 | 0.772 | 0.571 | 0 |
| fill_core | 7 | 9.74e-05 | 3.38 | 9.89e-05 | 6.85e-05 | 1.46 | 2.64 | 2.14 | 0 |
| fill_drop | 7 | 0.000111 | 4.28 | 0.000126 | 0.000141 | 3.21 | 5.09 | 4.41 | 0 |
| fill_full | 7 | 5.18e-05 | 1.99 | 5.1e-05 | 7.76e-05 | 1.82 | 3.25 | 2.43 | 0 |
| fill_mixed | 7 | 6.66e-05 | 2.43 | 7.32e-05 | 7.36e-05 | 1.48 | 3.31 | 2.3 | 0 |
| geometry_amplitude_pod | 7 | 8.19e-06 | 0.336 | 6.94e-06 | 8.83e-06 | 0.204 | 0.328 | 0.276 | 0 |
| geometry_log_ridge_profile | 7 | 8.08e-06 | 0.336 | 6.84e-06 | 8.83e-06 | 0.204 | 0.328 | 0.276 | 0 |
| mean_drop_profile | 7 | 0.000234 | 10.4 | 0.000223 | 0.000416 | 10.9 | 15.2 | 13 | 0 |
| sdf_drop | 7 | 0.00012 | 4.7 | 0.000135 | 0.000151 | 3.51 | 5.97 | 4.72 | 0 |
| train_mean_field | 7 | 0.000204 | 9.07 | 0.000204 | 0.000416 | 10.9 | 15.2 | 13 | 0 |
| zero | 7 | 2.5e-05 | 1 | 2.33e-05 | 4.22e-05 | 1 | 1 | 1.32 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 1.81 | 1.46e-05 | 0.319 | -4.41 | -0.562 |
| fill_drop | 3.62 | 0.000141 | 3.2 | -9.79 | -14.7 |
| fill_mixed | 2.21 | 7.27e-05 | 1.44 | -5.59 | -6.07 |
| sdf_drop | 4.02 | 0.000151 | 3.51 | -11 | -16.2 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 7 | 0 | 2 | 0 | 0 | 2 | — |
| drop_rel | 7 | 3 | 2 | 2 | 1 | 0 | 0.333 |
| core_rel | 7 | 4 | 1 | 1 | 3 | 0 | 0.75 |

## test_porosity

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 18 | 6.23e-05 | 60.9 | 7.03e-05 | 3.02e-05 | 7.06 | 15.8 | 0.942 | 0.296 |
| fill_core | 18 | 4.1e-05 | 57.5 | 4.19e-05 | 3.01e-05 | 7.36 | 14.2 | 0.94 | 0.0556 |
| fill_drop | 18 | 5.95e-05 | 90.4 | 6.15e-05 | 3.45e-05 | 8.91 | 17.5 | 1.08 | 0.0556 |
| fill_full | 18 | 3.66e-05 | 43.7 | 3.56e-05 | 4.3e-05 | 9.3 | 19.4 | 1.34 | 0 |
| fill_mixed | 18 | 9.53e-06 | 9.9 | 1.01e-05 | 5.4e-06 | 1.06 | 2.62 | 0.169 | 0.111 |
| geometry_amplitude_pod | 18 | 1.74e-06 | 0.683 | 1.67e-06 | 2.44e-06 | 0.384 | 0.64 | 0.0762 | 0 |
| geometry_log_ridge_profile | 18 | 1.89e-06 | 0.712 | 1.79e-06 | 2.44e-06 | 0.384 | 0.64 | 0.0762 | 0 |
| mean_drop_profile | 18 | 0.000254 | 407 | 0.000256 | 0.000452 | 127 | 266 | 14.1 | 0 |
| sdf_drop | 18 | 5.69e-05 | 74.9 | 5.86e-05 | 2.84e-05 | 6.94 | 15.5 | 0.887 | 0.0926 |
| train_mean_field | 18 | 0.000224 | 359 | 0.000235 | 0.000452 | 127 | 266 | 14.1 | 0 |
| zero | 18 | 3.47e-06 | 1 | 3.54e-06 | 6.39e-06 | 0.8 | 1 | 0.2 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 41.7 | 2.5e-05 | 6.37 | -57.6 | -15.6 |
| fill_drop | 69.1 | 3.3e-05 | 8.5 | -96.2 | -21.1 |
| fill_mixed | 7.14 | 4.07e-06 | 0.779 | -9.03 | -1.03 |
| sdf_drop | 53.9 | 2.64e-05 | 5.8 | -74.8 | -14.1 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 18 | 0 | 0 | 0 | 0 | 0 | — |
| drop_rel | 18 | 6 | 0 | 0 | 6 | 0 | 1 |
| core_rel | 18 | 10 | 0 | 0 | 10 | 0 | 1 |

## test_topology

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 8 | 0.000556 | 0.728 | 0.000467 | 0.00104 | 0.762 | 0.9 | 32.5 | 0 |
| fill_core | 8 | 0.000898 | 1.81 | 0.00133 | 0.000531 | 0.745 | 1.6 | 16.6 | 0 |
| fill_drop | 8 | 0.000903 | 1.86 | 0.00135 | 0.00101 | 1.21 | 2.24 | 31.5 | 0 |
| fill_full | 8 | 0.00153 | 2.89 | 0.000914 | 0.00192 | 2.06 | 3.4 | 60.1 | 0 |
| fill_mixed | 8 | 0.00123 | 2.21 | 0.00173 | 0.00196 | 2.02 | 2.95 | 61.2 | 0 |
| geometry_amplitude_pod | 8 | 0.000266 | 0.293 | 0.000158 | 0.000386 | 0.204 | 0.444 | 12.1 | 0 |
| geometry_log_ridge_profile | 8 | 0.000256 | 0.263 | 0.000155 | 0.000386 | 0.204 | 0.444 | 12.1 | 0 |
| mean_drop_profile | 8 | 0.000473 | 0.514 | 0.00031 | 0.000811 | 0.499 | 0.781 | 25.3 | 0 |
| sdf_drop | 8 | 0.000886 | 1.82 | 0.00137 | 0.000983 | 1.15 | 2.08 | 30.7 | 0 |
| train_mean_field | 8 | 0.000509 | 0.595 | 0.00032 | 0.000811 | 0.499 | 0.781 | 25.3 | 0 |
| zero | 8 | 0.000718 | 1 | 0.000486 | 0.00127 | 1 | 1 | 39.7 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.709 | 0.00104 | 0.76 | -1.69 | -2.73 |
| fill_drop | 1.82 | 0.00101 | 1.21 | -5.89 | -4.92 |
| fill_mixed | 2.11 | 0.00196 | 2.02 | -7 | -8.89 |
| sdf_drop | 1.77 | 0.000983 | 1.15 | -5.73 | -4.64 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 8 | 8 | 8 | 8 | 0 | 0 | 0 |
| drop_rel | 8 | 7 | 8 | 7 | 0 | 1 | 0 |
| core_rel | 8 | 6 | 8 | 6 | 0 | 2 | 0 |

## train

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 111 | 0.000273 | 5.66 | 0.000311 | 0.000284 | 2.52 | 4.73 | 8.88 | 0.036 |
| fill_core | 111 | 3.21e-05 | 1.58 | 0.000215 | 0.000219 | 1.2 | 2.57 | 6.85 | 0.00901 |
| fill_drop | 111 | 5.01e-05 | 2.68 | 0.000219 | 1.75e-06 | 0.0609 | 0.161 | 0.0546 | 0.003 |
| fill_full | 111 | 5.81e-05 | 1.59 | 5.05e-05 | 2.99e-05 | 0.448 | 1.26 | 0.936 | 0 |
| fill_mixed | 111 | 0.000105 | 0.73 | 0.000186 | 3.57e-05 | 0.152 | 0.276 | 1.12 | 0 |
| geometry_amplitude_pod | 111 | 0.000183 | 0.662 | 0.000142 | 0.000277 | 0.604 | 1.23 | 8.67 | 0 |
| geometry_log_ridge_profile | 111 | 0.000193 | 0.747 | 0.000147 | 0.000277 | 0.604 | 1.23 | 8.67 | 0 |
| mean_drop_profile | 111 | 0.000311 | 21.5 | 0.000253 | 0.000492 | 17.7 | 42.1 | 15.4 | 0 |
| sdf_drop | 111 | 6.92e-05 | 3.32 | 0.000223 | 1.83e-05 | 0.24 | 0.532 | 0.573 | 0.03 |
| train_mean_field | 111 | 0.000297 | 18.9 | 0.000245 | 0.000492 | 17.7 | 42.1 | 15.4 | 0 |
| zero | 111 | 0.000285 | 1 | 0.000226 | 0.000458 | 1 | 1 | 14.3 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 4.57 | 0.000272 | 2.45 | -5.11 | -3.06 |
| fill_drop | 1.8 | 1.5e-06 | 0.0422 | -1.4 | 0.93 |
| fill_mixed | 0.516 | 3.33e-05 | 0.131 | 0.309 | 0.783 |
| sdf_drop | 2.26 | 1.76e-05 | 0.201 | -2.02 | 0.667 |

[Actual risk–coverage and reference-oracle ordering](risk_coverage.csv) · [Development-ranked geometry and spread](alternative_risk_events.csv) · [Field/drop association](field_drop_association.csv).

[Porosity-matched family differences, within-ordinal topology challenge and attrition](matched_geometry_effects.csv) · [Enrollment pair identities](matched_geometry_cases.csv)
