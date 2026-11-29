# Historical coarse geometry — matched model comparisons

Each neural member received 3,200 updates on 126 qualified training geometries. Checkpoint selection used 17 qualified development cases. In member tables, compute per-case errors first, then take the mean over cases and seeds. Ensemble tables average pressure fields first. Positive skill means a lower error than the named baseline on the same geometries.

Pressure errors use this fixture's common numerical pressure units. R is fixed-tap pressure difference divided by actual integrated flow for the reference, and by prescribed flow for predictions. The zero predictor gives unit ordinary relative core L2. A single material parent has no across-parent interval. The group bootstrap averages the three paired seed differences within each case and draws whole geometry groups 5,000 times.

[Per-seed, tail and binned results](skill_by_member_and_bin.csv) · [Full field and flow](field_and_flow_summary.csv) · [Paired baseline skill and intervals](paired_baseline_skill.csv) · [Amplitude/shape error decomposition](amplitude_and_shape_mse.csv)

## Registered ablations

Negative differences favor the candidate. Both primary endpoints are shown for every synthetic held-out population. The complete table retains secondary effects, relative endpoints and development parents. A reported interval applies within that population, without multiplicity correction.

| Population | Change | Endpoint | Cases | Base | Candidate | Δ % | Δ low 95% | Δ high 95% | All seeds lower |
|---|---|---|---|---|---|---|---|---|---|
| test_family | SDF at core plus drop | core_rmse | 35 | 2.9e-05 | 2.97e-05 | 2.46 | 3.27e-07 | 1.1e-06 | 0 |
| test_family | SDF at core plus drop | drop_abs | 35 | 3.62e-05 | 3.78e-05 | 4.37 | 8.15e-07 | 2.35e-06 | 0 |
| test_family | Amplitude balance at core plus drop | core_rmse | 35 | 2.9e-05 | 2.93e-05 | 0.942 | -9.42e-07 | 1.49e-06 | 0 |
| test_family | Amplitude balance at core plus drop | drop_abs | 35 | 3.62e-05 | 4.37e-05 | 20.6 | 4.05e-06 | 1.1e-05 | 0 |
| test_id | SDF at core plus drop | core_rmse | 35 | 3.82e-05 | 3.81e-05 | -0.402 | -5.68e-07 | 2.37e-07 | 0 |
| test_id | SDF at core plus drop | drop_abs | 35 | 4.86e-05 | 4.78e-05 | -1.58 | -1.46e-06 | -6.75e-08 | 0 |
| test_id | Amplitude balance at core plus drop | core_rmse | 35 | 3.82e-05 | 3.76e-05 | -1.73 | -2.79e-06 | 1.24e-06 | 0 |
| test_id | Amplitude balance at core plus drop | drop_abs | 35 | 4.86e-05 | 4.68e-05 | -3.74 | -6.86e-06 | 2.74e-06 | 0 |
| test_porosity | SDF at core plus drop | core_rmse | 22 | 3.71e-06 | 3.12e-06 | -16 | -8.08e-07 | -3.94e-07 | 1 |
| test_porosity | SDF at core plus drop | drop_abs | 22 | 2.58e-06 | 2.04e-06 | -20.7 | -8.37e-07 | -2.4e-07 | 0 |
| test_porosity | Amplitude balance at core plus drop | core_rmse | 22 | 3.71e-06 | 2.12e-06 | -42.8 | -1.95e-06 | -1.25e-06 | 1 |
| test_porosity | Amplitude balance at core plus drop | drop_abs | 22 | 2.58e-06 | 1.56e-06 | -39.4 | -1.57e-06 | -5.46e-07 | 1 |

[Complete paired effects including full → core → core + drop](paired_effects.csv)

## test_family

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 35 | 4.97e-05 | 1.39 | 7.24e-05 | 7.68e-05 | 1.27 | 2.34 | 2.38 | 0 |
| fill_core | 35 | 3.08e-05 | 1.07 | 5.15e-05 | 2.21e-05 | 0.408 | 0.978 | 0.69 | 0 |
| fill_drop | 35 | 2.9e-05 | 1.04 | 4.99e-05 | 3.62e-05 | 0.762 | 1.69 | 1.12 | 0 |
| fill_full | 35 | 3.06e-05 | 1.01 | 2.56e-05 | 5.06e-05 | 0.925 | 1.93 | 1.56 | 0 |
| fill_mixed | 35 | 2.93e-05 | 1.01 | 5.35e-05 | 4.37e-05 | 0.833 | 1.79 | 1.34 | 0 |
| geometry_amplitude_pod | 35 | 3.85e-05 | 0.988 | 3.21e-05 | 6.87e-05 | 0.941 | 1.25 | 2.12 | 0 |
| geometry_log_ridge_profile | 35 | 3.81e-05 | 1.02 | 3.2e-05 | 6.87e-05 | 0.941 | 1.25 | 2.12 | 0 |
| mean_drop_profile | 35 | 2.46e-05 | 1.08 | 2.02e-05 | 4.05e-05 | 0.977 | 2.97 | 1.27 | 0 |
| sdf_drop | 35 | 2.97e-05 | 1.06 | 5.09e-05 | 3.78e-05 | 0.793 | 1.69 | 1.16 | 0 |
| train_mean_field | 35 | 2.45e-05 | 0.96 | 2e-05 | 4.05e-05 | 0.977 | 2.97 | 1.27 | 0 |
| zero | 35 | 3.99e-05 | 1 | 3.31e-05 | 7.08e-05 | 1 | 1 | 2.24 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 1.31 | 7.68e-05 | 1.27 | -0.286 | -0.345 |
| fill_drop | 0.997 | 3.62e-05 | 0.762 | 0.0237 | 0.19 |
| fill_mixed | 0.966 | 4.36e-05 | 0.831 | 0.054 | 0.117 |
| sdf_drop | 1.02 | 3.78e-05 | 0.793 | -0.00157 | 0.157 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 35 | 20 | 26 | 17 | 3 | 9 | 0.15 |
| drop_rel | 35 | 24 | 26 | 19 | 5 | 7 | 0.208 |
| core_rel | 35 | 21 | 22 | 13 | 8 | 9 | 0.381 |

## test_id

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 35 | 3.66e-05 | 0.904 | 4.88e-05 | 4.87e-05 | 0.842 | 1.81 | 1.54 | 0 |
| fill_core | 35 | 3.76e-05 | 1.04 | 4.84e-05 | 5.4e-05 | 0.545 | 0.771 | 1.71 | 0 |
| fill_drop | 35 | 3.82e-05 | 1.08 | 4.69e-05 | 4.86e-05 | 0.661 | 1.43 | 1.54 | 0 |
| fill_full | 35 | 3.7e-05 | 0.894 | 2.9e-05 | 4.62e-05 | 0.548 | 1.06 | 1.46 | 0 |
| fill_mixed | 35 | 3.76e-05 | 0.92 | 4.69e-05 | 4.68e-05 | 0.549 | 1.22 | 1.48 | 0 |
| geometry_amplitude_pod | 35 | 3.7e-05 | 0.696 | 2.71e-05 | 4.87e-05 | 0.45 | 0.792 | 1.54 | 0 |
| geometry_log_ridge_profile | 35 | 3.92e-05 | 0.785 | 2.82e-05 | 4.87e-05 | 0.45 | 0.792 | 1.54 | 0 |
| mean_drop_profile | 35 | 5.07e-05 | 2.5 | 3.86e-05 | 7.28e-05 | 1.75 | 4.82 | 2.3 | 0 |
| sdf_drop | 35 | 3.81e-05 | 1.05 | 4.66e-05 | 4.78e-05 | 0.63 | 1.4 | 1.52 | 0 |
| train_mean_field | 35 | 5.07e-05 | 2.23 | 3.85e-05 | 7.28e-05 | 1.75 | 4.82 | 2.3 | 0 |
| zero | 35 | 6.29e-05 | 1 | 4.97e-05 | 0.000102 | 1 | 1 | 3.22 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.811 | 4.66e-05 | 0.813 | -0.0334 | -0.808 |
| fill_drop | 0.976 | 4.82e-05 | 0.655 | -0.245 | -0.455 |
| fill_mixed | 0.848 | 4.63e-05 | 0.537 | -0.0811 | -0.194 |
| sdf_drop | 0.944 | 4.74e-05 | 0.62 | -0.204 | -0.377 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 35 | 15 | 15 | 10 | 5 | 5 | 0.333 |
| drop_rel | 35 | 16 | 15 | 9 | 7 | 6 | 0.438 |
| core_rel | 35 | 15 | 18 | 6 | 9 | 12 | 0.6 |

## dev

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 17 | 2.63e-05 | 0.806 | 3.59e-05 | 3.69e-05 | 0.505 | 1.02 | 1.17 | 0 |
| fill_core | 17 | 2.74e-05 | 1.25 | 3.9e-05 | 4.68e-05 | 0.561 | 0.863 | 1.48 | 0 |
| fill_drop | 17 | 2.78e-05 | 1.2 | 3.75e-05 | 4.29e-05 | 0.741 | 1.42 | 1.36 | 0 |
| fill_full | 17 | 2.73e-05 | 0.84 | 2.2e-05 | 3.97e-05 | 0.428 | 0.803 | 1.25 | 0 |
| fill_mixed | 17 | 2.59e-05 | 0.801 | 3.55e-05 | 4.03e-05 | 0.447 | 0.673 | 1.28 | 0 |
| geometry_amplitude_pod | 17 | 2.08e-05 | 0.419 | 1.54e-05 | 2.78e-05 | 0.26 | 0.519 | 0.879 | 0 |
| geometry_log_ridge_profile | 17 | 2.06e-05 | 0.437 | 1.54e-05 | 2.78e-05 | 0.26 | 0.519 | 0.879 | 0 |
| mean_drop_profile | 17 | 4.45e-05 | 3.4 | 3.72e-05 | 7.78e-05 | 3.3 | 7.85 | 2.45 | 0 |
| sdf_drop | 17 | 2.74e-05 | 1.1 | 3.75e-05 | 4.21e-05 | 0.664 | 1.21 | 1.33 | 0 |
| train_mean_field | 17 | 4.35e-05 | 3 | 3.64e-05 | 7.78e-05 | 3.3 | 7.85 | 2.45 | 0 |
| zero | 17 | 4.81e-05 | 1 | 3.99e-05 | 8.84e-05 | 1 | 1 | 2.79 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.718 | 3.45e-05 | 0.452 | -0.644 | -0.734 |
| fill_drop | 1.11 | 4.25e-05 | 0.712 | -1.53 | -1.73 |
| fill_mixed | 0.714 | 3.99e-05 | 0.415 | -0.634 | -0.592 |
| sdf_drop | 1.01 | 4.15e-05 | 0.622 | -1.31 | -1.39 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 17 | 4 | 4 | 2 | 2 | 2 | 0.5 |
| drop_rel | 17 | 4 | 4 | 1 | 3 | 3 | 0.75 |
| core_rel | 17 | 4 | 4 | 1 | 3 | 3 | 0.75 |

## real_dev/aluminum_foam_CT

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 8 | 1.69e-06 | 0.562 | 2.48e-06 | 1.33e-06 | 0.247 | 0.42 | 0.0423 | 0 |
| fill_core | 8 | 2.11e-06 | 0.701 | 2.44e-06 | 1.84e-06 | 0.34 | 0.553 | 0.058 | 0 |
| fill_drop | 8 | 2.74e-06 | 0.886 | 3.04e-06 | 2.64e-06 | 0.465 | 0.98 | 0.0823 | 0 |
| fill_full | 8 | 1.78e-06 | 0.584 | 1.91e-06 | 2.52e-06 | 0.452 | 0.893 | 0.0786 | 0 |
| fill_mixed | 8 | 1.86e-06 | 0.593 | 2.43e-06 | 2.04e-06 | 0.363 | 0.634 | 0.064 | 0 |
| geometry_amplitude_pod | 8 | 1.6e-06 | 0.517 | 1.55e-06 | 2.5e-06 | 0.46 | 0.537 | 0.0799 | 0 |
| geometry_log_ridge_profile | 8 | 1.52e-06 | 0.492 | 1.5e-06 | 2.5e-06 | 0.46 | 0.537 | 0.0799 | 0 |
| mean_drop_profile | 8 | 3.16e-05 | 10.9 | 3.17e-05 | 5.65e-05 | 11 | 15.1 | 1.76 | 0 |
| sdf_drop | 8 | 2.3e-06 | 0.753 | 2.64e-06 | 2.13e-06 | 0.384 | 0.778 | 0.0666 | 0 |
| train_mean_field | 8 | 2.76e-05 | 9.55 | 2.91e-05 | 5.65e-05 | 11 | 15.1 | 1.76 | 0 |
| zero | 8 | 3.1e-06 | 1 | 3.1e-06 | 5.45e-06 | 1 | 1 | 0.172 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.432 | 1.12e-06 | 0.208 | 0.122 | 0.548 |
| fill_drop | 0.738 | 2.55e-06 | 0.447 | -0.5 | 0.0278 |
| fill_mixed | 0.504 | 1.94e-06 | 0.337 | -0.0254 | 0.268 |
| sdf_drop | 0.611 | 2.05e-06 | 0.367 | -0.242 | 0.202 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 8 | 0 | 0 | 0 | 0 | 0 | — |
| drop_rel | 8 | 2 | 0 | 0 | 2 | 0 | 1 |
| core_rel | 8 | 3 | 0 | 0 | 3 | 0 | 1 |

## real_dev/carbon_electrode_reconstruction

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 8 | 5.75e-06 | 0.49 | 9.27e-06 | 8.14e-06 | 0.379 | 0.684 | 0.253 | 0 |
| fill_core | 8 | 7.91e-06 | 0.704 | 1.07e-05 | 4.88e-06 | 0.231 | 0.42 | 0.153 | 0 |
| fill_drop | 8 | 7.93e-06 | 0.706 | 1.09e-05 | 8.99e-06 | 0.49 | 1.19 | 0.278 | 0 |
| fill_full | 8 | 6.41e-06 | 0.568 | 5.85e-06 | 7.28e-06 | 0.374 | 0.868 | 0.227 | 0 |
| fill_mixed | 8 | 6.42e-06 | 0.552 | 9.64e-06 | 6.97e-06 | 0.351 | 0.69 | 0.217 | 0 |
| geometry_amplitude_pod | 8 | 3.08e-06 | 0.259 | 2.53e-06 | 2.37e-06 | 0.129 | 0.224 | 0.0781 | 0 |
| geometry_log_ridge_profile | 8 | 3.52e-06 | 0.295 | 2.86e-06 | 2.37e-06 | 0.129 | 0.224 | 0.0781 | 0 |
| mean_drop_profile | 8 | 2.31e-05 | 2.2 | 2.2e-05 | 4.09e-05 | 2.24 | 3.3 | 1.27 | 0 |
| sdf_drop | 8 | 7.8e-06 | 0.69 | 1.09e-05 | 8.74e-06 | 0.469 | 1.16 | 0.27 | 0 |
| train_mean_field | 8 | 1.92e-05 | 1.84 | 1.96e-05 | 4.09e-05 | 2.24 | 3.3 | 1.27 | 0 |
| zero | 8 | 1.23e-05 | 1 | 1.16e-05 | 2.1e-05 | 1 | 1 | 0.663 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.423 | 6.67e-06 | 0.33 | -0.435 | -1.57 |
| fill_drop | 0.655 | 8.6e-06 | 0.472 | -1.22 | -2.67 |
| fill_mixed | 0.509 | 6.53e-06 | 0.327 | -0.727 | -1.55 |
| sdf_drop | 0.65 | 8.4e-06 | 0.459 | -1.2 | -2.57 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 8 | 0 | 0 | 0 | 0 | 0 | — |
| drop_rel | 8 | 2 | 0 | 0 | 2 | 0 | 1 |
| core_rel | 8 | 2 | 0 | 0 | 2 | 0 | 1 |

## test_porosity

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 22 | 2.26e-06 | 1.55 | 3.16e-06 | 1.73e-06 | 0.704 | 1.45 | 0.054 | 0.106 |
| fill_core | 22 | 3.4e-06 | 2.46 | 3.65e-06 | 1.68e-06 | 0.745 | 1.69 | 0.0525 | 0.167 |
| fill_drop | 22 | 3.71e-06 | 2.93 | 4.02e-06 | 2.58e-06 | 0.98 | 2.3 | 0.0797 | 0.197 |
| fill_full | 22 | 2.4e-06 | 1.67 | 2.21e-06 | 1.55e-06 | 0.542 | 1.07 | 0.0482 | 0.0152 |
| fill_mixed | 22 | 2.12e-06 | 1.56 | 2.64e-06 | 1.56e-06 | 0.581 | 1.05 | 0.0487 | 0.0152 |
| geometry_amplitude_pod | 22 | 9.1e-07 | 0.442 | 8.32e-07 | 1.02e-06 | 0.366 | 0.695 | 0.0334 | 0 |
| geometry_log_ridge_profile | 22 | 9.84e-07 | 0.457 | 8.91e-07 | 1.02e-06 | 0.366 | 0.695 | 0.0334 | 0 |
| mean_drop_profile | 22 | 3.25e-05 | 29.8 | 3.25e-05 | 5.76e-05 | 29.5 | 60.5 | 1.8 | 0 |
| sdf_drop | 22 | 3.12e-06 | 2.45 | 3.44e-06 | 2.04e-06 | 0.792 | 2.01 | 0.0632 | 0.152 |
| train_mean_field | 22 | 2.85e-05 | 26.3 | 2.98e-05 | 5.76e-05 | 29.5 | 60.5 | 1.8 | 0 |
| zero | 22 | 2.62e-06 | 1 | 2.53e-06 | 4.3e-06 | 1 | 1 | 0.136 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 1.21 | 1.43e-06 | 0.597 | -1.65 | -0.63 |
| fill_drop | 2.43 | 2.48e-06 | 0.929 | -4.32 | -1.54 |
| fill_mixed | 1.33 | 1.44e-06 | 0.537 | -1.9 | -0.465 |
| sdf_drop | 1.96 | 1.98e-06 | 0.765 | -3.28 | -1.09 |

Amplitude-balanced ensemble. The spread flags and error labels use separate development 75th percentiles.

| Error | Cases | High error | Flagged | Caught | Missed | False positive | Miss rate |
|---|---|---|---|---|---|---|---|
| drop_abs | 22 | 0 | 0 | 0 | 0 | 0 | — |
| drop_rel | 22 | 9 | 0 | 0 | 9 | 0 | 1 |
| core_rel | 22 | 14 | 0 | 0 | 14 | 0 | 1 |

## train

Absolute metrics and ordinary relative field errors for individual members, averaged across fitted seeds. Relative drop errors use the frozen training floor.

| Model | Cases | Core RMSE | Core rel. L2 | Full RMSE | Drop MAE | Drop rel. | Drop rel. p90 | R MAE | Negative drop fraction |
|---|---|---|---|---|---|---|---|---|---|
| cnn_drop | 126 | 4.17e-06 | 0.314 | 2.66e-05 | 8.75e-07 | 0.0421 | 0.0947 | 0.0441 | 0 |
| fill_core | 126 | 2.81e-06 | 0.255 | 2.7e-05 | 2.03e-05 | 0.303 | 0.464 | 0.655 | 0.00794 |
| fill_drop | 126 | 3.08e-06 | 0.308 | 2.62e-05 | 9.94e-08 | 0.00763 | 0.0191 | 0.0207 | 0 |
| fill_full | 126 | 5.87e-06 | 0.399 | 4.77e-06 | 3.77e-06 | 0.12 | 0.277 | 0.127 | 0 |
| fill_mixed | 126 | 6.59e-06 | 0.27 | 2.65e-05 | 4.05e-06 | 0.0912 | 0.147 | 0.146 | 0 |
| geometry_amplitude_pod | 126 | 1.75e-05 | 0.439 | 1.33e-05 | 2.41e-05 | 0.348 | 0.618 | 0.76 | 0 |
| geometry_log_ridge_profile | 126 | 1.97e-05 | 0.527 | 1.44e-05 | 2.41e-05 | 0.348 | 0.618 | 0.76 | 0 |
| mean_drop_profile | 126 | 3.35e-05 | 4.04 | 2.69e-05 | 5.03e-05 | 3.34 | 7.8 | 1.58 | 0 |
| sdf_drop | 126 | 3.26e-06 | 0.311 | 2.62e-05 | 3.67e-07 | 0.0142 | 0.0307 | 0.0296 | 0 |
| train_mean_field | 126 | 3.24e-05 | 3.55 | 2.63e-05 | 5.03e-05 | 3.34 | 7.8 | 1.58 | 0 |
| zero | 126 | 3.9e-05 | 1 | 3.1e-05 | 6.19e-05 | 1 | 1 | 1.96 | 0 |

Three-member field averages.

| Model | Core rel. L2 | Drop MAE | Drop rel. | Field rel. skill vs ridge | Drop rel. skill vs ridge |
|---|---|---|---|---|---|
| cnn_drop | 0.247 | 7.88e-07 | 0.0311 | 0.532 | 0.911 |
| fill_drop | 0.226 | 7.88e-08 | 0.00599 | 0.571 | 0.983 |
| fill_mixed | 0.211 | 3.97e-06 | 0.0881 | 0.6 | 0.747 |
| sdf_drop | 0.23 | 3.02e-07 | 0.0107 | 0.564 | 0.969 |

[Actual risk–coverage and reference-oracle ordering](risk_coverage.csv) · [Development-ranked geometry and spread](alternative_risk_events.csv) · [Field/drop association](field_drop_association.csv).
