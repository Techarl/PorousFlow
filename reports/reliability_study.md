# Reliability across Smooth populations

<!-- Review for a3e18b3c046e6ef8fc35bb133d0a773c7b2e5c77aef482c4ed3ec8e13eb70423 -->
On the three FNO group holdouts the top ten disagreement warnings caught 0, 1 and 1 of the ten worst cases. The full-training FNO pair achieved positive official rank correlation (0.330) with one hit. The 16 × 16 input distance did better for U-Net, catching 6, 2 and 4 cases on the three holdouts. U-Net disagreement itself changed from negative to strongly positive and back. A warning policy would need a frozen threshold and new labeled cases to establish operational precision.
<!-- End review -->

Each pair of independently seeded networks predicts an ensemble mean. Error is its per-row relative L2 on the encoded field. Disagreement is the spatial RMS of the two predictions’ population SD. Descriptor NN is Euclidean distance to the closest training geometry in 18 training-standardized coordinates (4 × 4 local solid fractions and two mean directional interface differences). Descriptor centroid is standardized distance to the training mean. Pooled NN uses RMS distance to the nearest training 16 × 16 core fill map. All descriptor transformations fit only training inputs.

For each population separately, rank exactly ceil(n/10) rows by descending score and compare with the same number ranked by true error. Ties follow row order. Precision and recall coincide by construction. Random ranking has expected precision k/n. These retrospective comparisons measure ranking only. No operating threshold, failure probability or out-of-family alarm has been validated.

| Fit split | Model | Population | Score | Spearman ρ | Hits/events | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| official | C | official | descriptor_nn | 0.169 | 2/10 | 0.20 | 0.20 |
| official | C | official | descriptor_centroid | -0.248 | 1/10 | 0.10 | 0.10 |
| official | C | official | pooled_nn | 0.463 | 1/10 | 0.10 | 0.10 |
| official | C | official | disagreement | 0.330 | 1/10 | 0.10 | 0.10 |
| official | U | official | descriptor_nn | 0.591 | 5/10 | 0.50 | 0.50 |
| official | U | official | descriptor_centroid | 0.396 | 1/10 | 0.10 | 0.10 |
| official | U | official | pooled_nn | 0.611 | 6/10 | 0.60 | 0.60 |
| official | U | official | disagreement | -0.111 | 0/10 | 0.00 | 0.00 |
| 4401 | C | official | descriptor_nn | 0.157 | 2/10 | 0.20 | 0.20 |
| 4401 | C | official | descriptor_centroid | -0.215 | 1/10 | 0.10 | 0.10 |
| 4401 | C | official | pooled_nn | 0.478 | 1/10 | 0.10 | 0.10 |
| 4401 | C | official | disagreement | 0.020 | 0/10 | 0.00 | 0.00 |
| 4401 | C | holdout | descriptor_nn | 0.159 | 0/10 | 0.00 | 0.00 |
| 4401 | C | holdout | descriptor_centroid | -0.417 | 0/10 | 0.00 | 0.00 |
| 4401 | C | holdout | pooled_nn | 0.538 | 1/10 | 0.10 | 0.10 |
| 4401 | C | holdout | disagreement | -0.151 | 0/10 | 0.00 | 0.00 |
| 4401 | U | official | descriptor_nn | 0.554 | 6/10 | 0.60 | 0.60 |
| 4401 | U | official | descriptor_centroid | 0.408 | 3/10 | 0.30 | 0.30 |
| 4401 | U | official | pooled_nn | 0.656 | 5/10 | 0.50 | 0.50 |
| 4401 | U | official | disagreement | -0.027 | 1/10 | 0.10 | 0.10 |
| 4401 | U | holdout | descriptor_nn | 0.404 | 2/10 | 0.20 | 0.20 |
| 4401 | U | holdout | descriptor_centroid | 0.343 | 2/10 | 0.20 | 0.20 |
| 4401 | U | holdout | pooled_nn | 0.647 | 6/10 | 0.60 | 0.60 |
| 4401 | U | holdout | disagreement | -0.266 | 0/10 | 0.00 | 0.00 |
| 4402 | C | official | descriptor_nn | 0.341 | 2/10 | 0.20 | 0.20 |
| 4402 | C | official | descriptor_centroid | 0.546 | 7/10 | 0.70 | 0.70 |
| 4402 | C | official | pooled_nn | 0.228 | 1/10 | 0.10 | 0.10 |
| 4402 | C | official | disagreement | -0.132 | 2/10 | 0.20 | 0.20 |
| 4402 | C | holdout | descriptor_nn | 0.233 | 1/10 | 0.10 | 0.10 |
| 4402 | C | holdout | descriptor_centroid | 0.491 | 5/10 | 0.50 | 0.50 |
| 4402 | C | holdout | pooled_nn | 0.020 | 2/10 | 0.20 | 0.20 |
| 4402 | C | holdout | disagreement | -0.106 | 1/10 | 0.10 | 0.10 |
| 4402 | U | official | descriptor_nn | 0.362 | 5/10 | 0.50 | 0.50 |
| 4402 | U | official | descriptor_centroid | 0.656 | 4/10 | 0.40 | 0.40 |
| 4402 | U | official | pooled_nn | 0.365 | 4/10 | 0.40 | 0.40 |
| 4402 | U | official | disagreement | 0.754 | 4/10 | 0.40 | 0.40 |
| 4402 | U | holdout | descriptor_nn | 0.315 | 1/10 | 0.10 | 0.10 |
| 4402 | U | holdout | descriptor_centroid | 0.636 | 5/10 | 0.50 | 0.50 |
| 4402 | U | holdout | pooled_nn | 0.303 | 2/10 | 0.20 | 0.20 |
| 4402 | U | holdout | disagreement | 0.714 | 3/10 | 0.30 | 0.30 |
| 4403 | C | official | descriptor_nn | 0.270 | 2/10 | 0.20 | 0.20 |
| 4403 | C | official | descriptor_centroid | 0.162 | 5/10 | 0.50 | 0.50 |
| 4403 | C | official | pooled_nn | 0.393 | 1/10 | 0.10 | 0.10 |
| 4403 | C | official | disagreement | 0.073 | 1/10 | 0.10 | 0.10 |
| 4403 | C | holdout | descriptor_nn | 0.042 | 1/10 | 0.10 | 0.10 |
| 4403 | C | holdout | descriptor_centroid | -0.234 | 3/10 | 0.30 | 0.30 |
| 4403 | C | holdout | pooled_nn | 0.166 | 1/10 | 0.10 | 0.10 |
| 4403 | C | holdout | disagreement | -0.124 | 1/10 | 0.10 | 0.10 |
| 4403 | U | official | descriptor_nn | 0.438 | 5/10 | 0.50 | 0.50 |
| 4403 | U | official | descriptor_centroid | 0.604 | 4/10 | 0.40 | 0.40 |
| 4403 | U | official | pooled_nn | 0.446 | 4/10 | 0.40 | 0.40 |
| 4403 | U | official | disagreement | -0.068 | 0/10 | 0.00 | 0.00 |
| 4403 | U | holdout | descriptor_nn | 0.342 | 3/10 | 0.30 | 0.30 |
| 4403 | U | holdout | descriptor_centroid | 0.622 | 3/10 | 0.30 | 0.30 |
| 4403 | U | holdout | pooled_nn | 0.338 | 4/10 | 0.40 | 0.40 |
| 4403 | U | holdout | disagreement | -0.068 | 1/10 | 0.10 | 0.10 |

## Per-row relative L2 quantiles of the ensemble

| Fit split | Model | Population | P10 | Median | P90 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| official | C | official | 0.0580 | 0.1539 | 0.2897 | 0.3676 |
| official | U | official | 0.2742 | 0.3045 | 0.4659 | 0.6318 |
| 4401 | C | official | 0.0642 | 0.1488 | 0.2832 | 0.3600 |
| 4401 | C | holdout | 0.0546 | 0.1399 | 0.2725 | 0.3744 |
| 4401 | U | official | 0.2699 | 0.3036 | 0.4365 | 0.5503 |
| 4401 | U | holdout | 0.2621 | 0.3108 | 0.4059 | 0.5278 |
| 4402 | C | official | 0.0703 | 0.1302 | 0.2799 | 0.4819 |
| 4402 | C | holdout | 0.0716 | 0.1295 | 0.2256 | 0.4719 |
| 4402 | U | official | 0.2629 | 0.3115 | 0.4388 | 0.5330 |
| 4402 | U | holdout | 0.2608 | 0.3151 | 0.4125 | 0.5190 |
| 4403 | C | official | 0.0635 | 0.1258 | 0.2447 | 0.3848 |
| 4403 | C | holdout | 0.0790 | 0.1360 | 0.2424 | 0.3102 |
| 4403 | U | official | 0.2642 | 0.3010 | 0.4106 | 0.4892 |
| 4403 | U | holdout | 0.2620 | 0.3011 | 0.3888 | 0.4814 |

Per-row Parquet files are archived beside each diagnostic JSON. [Source runs](sprint3_index.json)
