# Offline acquisition across three pools

<!-- Review for a3e18b3c046e6ef8fc35bb133d0a773c7b2e5c77aef482c4ed3ec8e13eb70423 -->
Random beat disagreement at 96 labels on all three pools. Diversity beat random on seeds 902 and 903 while losing on 901. The two extra pools change the conclusion for diversity. After the first disagreement-selected refit, the next candidate ranking consistently reversed: Spearman ρ against relative L2 fell from +0.283/+0.501/+0.352 at 32 labels to −0.730/−0.794/−0.781 at 64. The same sign change appears for MSE. The second-round selections were easier than their remaining candidate pools by both mean relative error and mean distance to labeled inputs. Pairwise overlaps among the three 256-row pools were 82, 78 and 87 rows. Treat pool SD as descriptive.
<!-- End review -->

Pool seeds 901, 902 and 903 sample 256 training rows from distinct observed groups. The first 32 labels and their model are shared by all three strategies in each pool. Acquisition adds 32 labels twice. Random selection retains RNG seed 902 across pools. Each fit starts fresh from model seeds 42 and 43, with five epochs per member. Validation uses the same 100 official Smooth rows and never enters selection. All strategies, training budgets, acquisition rules and evaluation targets were frozen before the pool repeats.

## Official encoded field RMSE

Mean ± sample SD over the three pool seeds. Increasing label count also increases the number of updates at fixed epochs.

| Strategy | 32 labels | 64 labels | 96 labels |
| --- | --- | --- | --- |
| random | 0.11421 ± 0.00468 | 0.11094 ± 0.00385 | 0.10325 ± 0.00108 |
| uncertainty | 0.11421 ± 0.00468 | 0.14089 ± 0.02359 | 0.12559 ± 0.01843 |
| diversity | 0.11421 ± 0.00468 | 0.10668 ± 0.00102 | 0.10047 ± 0.00820 |

| Pool | Strategy | Labels | RMSE | MAE | Relative L2 | Fit + validation seconds | Allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 901 | random | 32 | 0.11627 | 0.06994 | 0.25620 | 10.2 | 279.6 |
| 901 | random | 64 | 0.10781 | 0.07253 | 0.30214 | 16.6 | 287.7 |
| 901 | random | 96 | 0.10203 | 0.06473 | 0.25913 | 23.9 | 295.8 |
| 901 | uncertainty | 32 | 0.11627 | 0.06994 | 0.25620 | 10.2 | 279.6 |
| 901 | uncertainty | 64 | 0.12931 | 0.10663 | 0.53743 | 18.1 | 287.9 |
| 901 | uncertainty | 96 | 0.11401 | 0.09156 | 0.45469 | 26.3 | 296.0 |
| 901 | diversity | 32 | 0.11627 | 0.06994 | 0.25620 | 10.2 | 279.6 |
| 901 | diversity | 64 | 0.10779 | 0.06765 | 0.26703 | 15.2 | 287.8 |
| 901 | diversity | 96 | 0.10941 | 0.06578 | 0.24166 | 26.5 | 295.9 |
| 902 | random | 32 | 0.10885 | 0.07617 | 0.33108 | 8.1 | 279.6 |
| 902 | random | 64 | 0.10976 | 0.06932 | 0.26925 | 13.8 | 287.7 |
| 902 | random | 96 | 0.10360 | 0.06632 | 0.25915 | 26.9 | 295.8 |
| 902 | uncertainty | 32 | 0.10885 | 0.07617 | 0.33108 | 8.1 | 279.6 |
| 902 | uncertainty | 64 | 0.12533 | 0.10804 | 0.52046 | 18.0 | 287.9 |
| 902 | uncertainty | 96 | 0.11592 | 0.09626 | 0.48553 | 26.5 | 296.0 |
| 902 | diversity | 32 | 0.10885 | 0.07617 | 0.33108 | 8.1 | 279.6 |
| 902 | diversity | 64 | 0.10578 | 0.07186 | 0.30340 | 17.9 | 287.8 |
| 902 | diversity | 96 | 0.09330 | 0.05601 | 0.21550 | 26.3 | 295.9 |
| 903 | random | 32 | 0.11750 | 0.07028 | 0.25530 | 9.8 | 279.6 |
| 903 | random | 64 | 0.11523 | 0.06918 | 0.25292 | 15.4 | 287.7 |
| 903 | random | 96 | 0.10411 | 0.05984 | 0.22019 | 29.0 | 295.8 |
| 903 | uncertainty | 32 | 0.11750 | 0.07028 | 0.25530 | 9.8 | 279.6 |
| 903 | uncertainty | 64 | 0.16804 | 0.14514 | 0.74003 | 18.6 | 287.9 |
| 903 | uncertainty | 96 | 0.14684 | 0.12294 | 0.63794 | 27.1 | 296.0 |
| 903 | diversity | 32 | 0.11750 | 0.07028 | 0.25530 | 9.8 | 279.6 |
| 903 | diversity | 64 | 0.10647 | 0.07419 | 0.31945 | 18.6 | 287.8 |
| 903 | diversity | 96 | 0.09869 | 0.07292 | 0.33755 | 26.8 | 295.9 |

## What disagreement selected

After freezing all selections, score the archived two-model ensemble on all remaining candidates at each stage using their existing labels. Spearman coefficients compare disagreement with relative L2 and per-image MSE. Selected and candidate means compare error and distance to the nearest labeled geometry. Distance uses the same pool-standardized descriptors as diversity acquisition. Each 32-label stage shares one ensemble and candidate set. At 64 labels both now differ by strategy. The original disagreement top-32 selection is checked against the archived acquisition rows.

| Pool | Strategy | Start labels | ρ rel. L2 | ρ MSE | Selected rel. L2 | Pool rel. L2 | Selected distance | Pool distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 901 | random | 32 | 0.283 | 0.451 | 0.237 | 0.267 | 2.52 | 2.36 |
| 901 | random | 64 | -0.247 | 0.228 | 0.314 | 0.311 | 2.11 | 2.23 |
| 901 | uncertainty | 32 | 0.283 | 0.451 | 0.483 | 0.267 | 2.18 | 2.36 |
| 901 | uncertainty | 64 | -0.730 | -0.675 | 0.240 | 0.578 | 2.19 | 2.37 |
| 901 | diversity | 32 | 0.283 | 0.451 | 0.324 | 0.267 | 3.14 | 2.36 |
| 901 | diversity | 64 | 0.028 | 0.350 | 0.253 | 0.262 | 2.67 | 2.19 |
| 902 | random | 32 | 0.501 | 0.621 | 0.303 | 0.325 | 2.31 | 2.44 |
| 902 | random | 64 | 0.160 | 0.455 | 0.272 | 0.283 | 2.24 | 2.28 |
| 902 | uncertainty | 32 | 0.501 | 0.621 | 0.469 | 0.325 | 2.48 | 2.44 |
| 902 | uncertainty | 64 | -0.794 | -0.642 | 0.180 | 0.497 | 1.95 | 2.38 |
| 902 | diversity | 32 | 0.501 | 0.621 | 0.415 | 0.325 | 3.30 | 2.44 |
| 902 | diversity | 64 | 0.616 | 0.646 | 0.319 | 0.288 | 2.71 | 2.23 |
| 903 | random | 32 | 0.352 | 0.521 | 0.271 | 0.258 | 2.54 | 2.47 |
| 903 | random | 64 | 0.424 | 0.552 | 0.254 | 0.253 | 2.31 | 2.30 |
| 903 | uncertainty | 32 | 0.352 | 0.521 | 0.486 | 0.258 | 2.40 | 2.47 |
| 903 | uncertainty | 64 | -0.781 | -0.707 | 0.325 | 0.787 | 2.14 | 2.41 |
| 903 | diversity | 32 | 0.352 | 0.521 | 0.319 | 0.258 | 3.24 | 2.47 |
| 903 | diversity | 64 | -0.224 | 0.138 | 0.320 | 0.295 | 2.67 | 2.23 |

A model mismatch can rank errors poorly. Even accurate error ranking need not produce informative training examples after retraining. These experiments measure only offline predictions at fixed budgets. No intervention isolated a causal mechanism or measured saved CFD solves. [Frozen runs and per-candidate data](sprint3_index.json)
