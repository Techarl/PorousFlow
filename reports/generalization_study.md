# Repeated Smooth geometry holdout

<!-- Review for a3e18b3c046e6ef8fc35bb133d0a773c7b2e5c77aef482c4ed3ec8e13eb70423 -->
The compact FNO had lower held-out RMSE than the U-Net on each paired split and model seed. Across split means the FNO varied more (SD 0.00545) than the U-Net (0.00224). The same group-trained models had broadly comparable scores on the separate official rows. Neither model showed a consistent penalty from holding out an observed geometry group. These are five-epoch, within-Smooth comparisons.
<!-- End review -->

Three deterministic permutations of 796 observed geometry groups within smooth_train_2D.h5 each withheld 100 groups. Groups use transitive closure over numerical ID and exact dihedral matches on full fill, cropped fill or thresholded cropped fill. Rows 445/552 (ID 188) and 467/479 (IDs 632/631) stay together. The pairwise held-out row overlaps for 4401/4402, 4401/4403 and 4402/4403 were 12, 14, 16. IDs and raster hashes can miss perturbed relatives, and source-image lineage across families is unknown.

Each five-epoch trial uses model seeds 42 and 43, batch two, AdamW at 0.001 and the same sample order within a split and seed. C uses 8 × 8 modes. The official full-training reference uses more rows and therefore more updates per epoch. ‘Official’ as a population always identifies the separate 100-row validation file.

## Variation across the three split seeds

First average the two individual-model RMSEs within a split. Then take the mean and sample SD over the three split means. The shared official rows and overlapping holdouts limit independence.

| Model | Evaluation population | RMSE across splits |
| --- | --- | --- |
| C | official | 0.05559 ± 0.00221 |
| C | holdout | 0.05194 ± 0.00545 |
| U | official | 0.10087 ± 0.00453 |
| U | holdout | 0.09890 ± 0.00224 |

## Scores by fit, population and model seed

Within-fit SD varies model seed alone. Ensemble metrics score the mean of two predicted fields. Their RMSE can differ from the mean of the individual-model RMSEs.

| Fit split | Model | Population | Rows | RMSE 42 | RMSE 43 | Within-fit SD | Ensemble RMSE | Ensemble MAE | Ensemble rel. L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| official | C | official | 100 | 0.05229 | 0.05037 | 0.00136 | 0.05058 | 0.03697 | 0.16756 |
| official | U | official | 100 | 0.09856 | 0.09602 | 0.00180 | 0.09517 | 0.06618 | 0.33864 |
| 4401 | C | official | 100 | 0.05983 | 0.04771 | 0.00857 | 0.05034 | 0.03691 | 0.16594 |
| 4401 | C | holdout | 100 | 0.05647 | 0.04654 | 0.00702 | 0.04750 | 0.03535 | 0.15638 |
| 4401 | U | official | 100 | 0.09788 | 0.09913 | 0.00088 | 0.09339 | 0.06662 | 0.33087 |
| 4401 | U | holdout | 100 | 0.09858 | 0.10187 | 0.00233 | 0.09520 | 0.06891 | 0.32615 |
| 4402 | C | official | 100 | 0.05072 | 0.05915 | 0.00596 | 0.05301 | 0.03580 | 0.15736 |
| 4402 | C | holdout | 100 | 0.04405 | 0.04940 | 0.00378 | 0.04458 | 0.03244 | 0.14654 |
| 4402 | U | official | 100 | 0.10408 | 0.10810 | 0.00284 | 0.10330 | 0.07002 | 0.33300 |
| 4402 | U | holdout | 100 | 0.09429 | 0.09834 | 0.00287 | 0.09325 | 0.06540 | 0.32562 |
| 4403 | C | official | 100 | 0.05918 | 0.05693 | 0.00159 | 0.04773 | 0.03328 | 0.14718 |
| 4403 | C | holdout | 100 | 0.05598 | 0.05919 | 0.00227 | 0.04640 | 0.03562 | 0.15189 |
| 4403 | U | official | 100 | 0.09764 | 0.09837 | 0.00052 | 0.09602 | 0.06661 | 0.32025 |
| 4403 | U | holdout | 100 | 0.09912 | 0.10120 | 0.00147 | 0.09828 | 0.06931 | 0.31725 |

[Per-row distributions and signal tests](reliability_study.md) · [Exact run mapping](sprint3_index.json)
