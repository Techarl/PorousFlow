# Neural pressure fits and sample-coverage measurements

Domain `g6_diagnostic` used 126 qualified training geometries in 97 groups and 17 development geometries. Each member received 3200 AdamW updates and 50,400 training-example presentations. Each row averages three seeds. Training and development metrics for a seed use the same selected weights. The relative-error denominators use 1% of median training drop as a floor.

| Recipe | Train core relative L2 | Dev core relative L2 | Train relative drop MAE | Dev relative drop MAE | Dev core RMSE | Dev drop MAE | Dev negative-drop fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn_drop | 0.31432 | 0.80607 | 0.042103 | 0.50482 | 2.6291e-05 | 3.6945e-05 | 0 |
| fill_core | 0.25463 | 1.2457 | 0.3026 | 0.56134 | 2.7382e-05 | 4.6793e-05 | 0 |
| fill_drop | 0.30814 | 1.2043 | 0.0076064 | 0.74122 | 2.7792e-05 | 4.2875e-05 | 0 |
| fill_full | 0.39914 | 0.83976 | 0.11948 | 0.42813 | 2.7323e-05 | 3.9653e-05 | 0 |
| fill_mixed | 0.26974 | 0.8006 | 0.091289 | 0.44695 | 2.5868e-05 | 4.0263e-05 | 0 |
| sdf_drop | 0.3109 | 1.1031 | 0.014196 | 0.66421 | 2.7405e-05 | 4.2079e-05 | 0 |

## Training-set size

The same seed, mixed objective and number of optimizer updates were used across sizes. Smaller sets see more passes per geometry. All predictions below are rescored in the initial full training set's pressure units and amplitude strata on identical development cases. Relative pressure uses RMS restricted to active core cells. Both core RMS and absolute drop denominators use a training-only floor in these developer readouts. The reported interval describes paired variation across development geometry groups at one seed.

| Qualified training geometries | Mean absolute score | Balanced relative score | Relative core L2 | Relative drop MAE |
|---:|---:|---:|---:|---:|
| 42 | 9.80819e-05 | 3.2086 | 1.7489 | 1.2106 |
| 86 | 6.83764e-05 | 1.4808 | 0.90666 | 0.51812 |
| 126 | 6.7923e-05 | 0.98551 | 0.64113 | 0.33778 |

Between the last two sizes the ratio of macro relative scores was 0.6655. The paired group-bootstrap interval for the additive change was [-1.0799, -0.0277]. 4841/5,000 group-resamples contained all observed amplitude strata. The matching absolute score ratio was 0.9934.

![Development learning curve](learning_curve.png)

[Per-member fits and both splits](fit_summary.csv) · [Selected states, memberships and scaling](selection.json) · [Per-case curve evidence](learning_curve.csv)

## Optimization budget

Each run evaluated twenty checkpoints on development. Dots show the checkpoint selected after applying the absolute-error guard to the full trajectory. 9 of 18 selected the final update. All members used the same update count. Intermediate selection points and non-monotone development errors limit what can be inferred about convergence from a single horizon.

![Validation error across updates](validation_trajectories.png)

[Absolute and relative scores at each checkpoint](validation_trajectories.csv)

The seed-42 fill/full-grid G6 control kept the registered initial state, AdamW, batches and original absolute checkpoint-selection rule. Each horizon had its own stretched cosine schedule. The 200-epoch branch cleared the 3% improvement criterion and the 400-epoch branch exhausted the bounded extension. The subsequent mechanism panel uses its own stratified selector.

| Updates | Selected epoch | Train/dev relative core L2 | Train/dev relative drop MAE | Dev absolute score |
|---:|---:|---:|---:|---:|
| 800 | 100 | 0.538 / 1.020 | 0.167 / 0.547 | 7.01174e-05 |
| 1600 | 195 | 0.335 / 0.844 | 0.078 / 0.434 | 6.62727e-05 |
| 3200 | 400 | 0.199 / 0.838 | 0.033 / 0.410 | 6.3712e-05 |
