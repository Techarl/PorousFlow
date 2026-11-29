# Neural pressure fits and sample-coverage measurements

Domain `native` used 111 qualified training geometries in 111 groups and 22 development geometries. Each member received 3200 AdamW updates and 25,372 training-example presentations. Each row averages three seeds. Training and development metrics for a seed use the same selected weights. The relative-error denominators use 1% of median training drop as a floor.

| Recipe | Train core relative L2 | Dev core relative L2 | Train relative drop MAE | Dev relative drop MAE | Dev core RMSE | Dev drop MAE | Dev negative-drop fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn_drop | 4.6912 | 4.0742 | 2.5236 | 1.573 | 0.00034259 | 0.00052839 | 0.030303 |
| fill_core | 1.2865 | 4.4097 | 1.1971 | 1.6937 | 0.00030936 | 0.00048934 | 0.015152 |
| fill_drop | 2.1636 | 6.3133 | 0.060921 | 1.9147 | 0.00032684 | 0.00045499 | 0.015152 |
| fill_full | 1.3133 | 3.6228 | 0.44794 | 1.2413 | 0.00032135 | 0.00044452 | 0 |
| fill_mixed | 0.66173 | 2.0111 | 0.15188 | 0.84286 | 0.000305 | 0.00047247 | 0.015152 |
| sdf_drop | 2.6923 | 5.8441 | 0.23971 | 1.6652 | 0.00032405 | 0.0004605 | 0.015152 |

## Training-set size

The same seed, mixed objective and number of optimizer updates were used across sizes. Smaller sets see more passes per geometry. All predictions below are rescored in the initial full training set's pressure units and amplitude strata on identical development cases. Relative pressure uses RMS restricted to active core cells. Both core RMS and absolute drop denominators use a training-only floor in these developer readouts. The reported interval describes paired variation across development geometry groups at one seed.

| Qualified training geometries | Mean absolute score | Balanced relative score | Relative core L2 | Relative drop MAE |
|---:|---:|---:|---:|---:|
| 26 | 0.000806063 | 13.309 | 5.9519 | 2.1387 |
| 58 | 0.000756318 | 6.7458 | 3.2673 | 1.157 |
| 90 | 0.000790088 | 4.1951 | 2.0382 | 0.92353 |
| 111 | 0.000767736 | 4.4791 | 2.2937 | 0.89578 |

Between the last two sizes the ratio of macro relative scores was 1.0677. The paired group-bootstrap interval for the additive change was [-1.2057, 2.0708]. 4926/5,000 group-resamples contained all observed amplitude strata. The matching absolute score ratio was 0.9717.

![Development learning curve](learning_curve.png)

[Per-member fits and both splits](fit_summary.csv) · [Selected states, memberships and scaling](selection.json) · [Per-case curve evidence](expanded_curve_111.csv)

## Optimization budget

Each run evaluated twenty checkpoints on development. Dots show the checkpoint selected after applying the absolute-error guard to the full trajectory. 5 of 18 selected the final update. All members used the same update count. Intermediate selection points and non-monotone development errors limit what can be inferred about convergence from a single horizon.

![Validation error across updates](validation_trajectories.png)

[Absolute and relative scores at each checkpoint](validation_trajectories.csv)

| Fill/core+drop budget | Selected update | Train/dev balanced | Train/dev absolute | Wall seconds |
|---:|---:|---:|---:|---:|
| 800 | 560 | 5.8183 / 14.6257 | 0.00012942 / 0.00081899 | 48.13 |
| 1600 | 640 | 4.7490 / 13.2810 | 0.00011856 / 0.00080357 | 90.53 |
| 3200 | 3200 | 1.9845 / 12.8058 | 3.684e-05 / 0.000783 | 178.70 |
