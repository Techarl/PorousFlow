# PorousFlow scientific validation

Sprint 3 (M2.5) completed on the local RTX 3070 Ti Laptop GPU. Standard FNO-C had lower official Smooth field RMSE than the original U-Net in every paired seed. The compact FNO retained much of that accuracy with a 2.03 MiB inference state. Disagreement-based acquisition lost to random selection in all three pools at 96 labels. Replaying the selections revealed where the disagreement signal broke down.

## Accuracy, variability and cost

The field target is the stored square-root encoded pressure quantity. Means and sample SDs here vary model initialization and shuffle seed only. Capacity-control rows have one seed. Latencies in this table use seed 42 from the common synchronized batch-one evaluation, with GPU-resident inputs.

| Model | Final official RMSE | Seed count | State MiB | ms/input |
|---|---:|---:|---:|---:|
| Standard FNO-C, 80 × 64 modes | 0.02412 ± 0.00128 | 3 | 160.03 | 4.58 |
| Compact FNO-C, 8 × 8 modes | 0.03609 | 1 | 2.03 | 2.91 |
| Original U-Net | 0.08144 ± 0.00030 | 3 | 0.45 | 1.52 |
| Parameter-matched U-Net with xy | 0.10271 | 1 | 160.51 | 5.33 |
| Original-width U-Net with xy | 0.15998 | 1 | 0.45 | 1.76 |

The matched U-Net has 0.29% more parameters than standard FNO-C. Against the same seed-42 FNO (0.02343), matching the number of weights and supplying the same coordinates did not close the gap. The small coordinate U-Net experienced a training-loss spike and eventually predicted exactly 0.22991288 at every evaluated pixel. That is an optimization failure under the shared schedule. A CNN-specific optimizer or architecture could change this result. [Per-seed metrics, best and final weights, loss curves and GPU measurements](repeated_seed_summary.md)

## What the held-out geometries showed

Across three 100-group holdouts, compact FNO RMSE averaged 0.05194 ± 0.00545 and the original U-Net averaged 0.09890 ± 0.00224. Each split mean first averages its two individual training seeds. On the separate official validation set the same group-trained fits scored 0.05559 ± 0.00221 and 0.10087 ± 0.00453 respectively. The holdouts cover 260 distinct training-file rows in total, and some rows recur across splits. These results describe variation among observed Smooth geometry groups. They establish neither a systematically harder holdout nor transfer across physical families. [Split membership and distributions](generalization_study.md)

## Which samples received warnings

On the three compact-FNO group holdouts, disagreement had Spearman correlations of −0.151, −0.106 and −0.124 with relative L2 error. Flagging the ten highest-disagreement rows caught zero, one and one of the ten worst errors. The official full-training ensemble gave a positive correlation of 0.330 but also caught only one of ten. Geometry distances sometimes ranked errors better. For example, 16 × 16 pooled-input nearest-neighbor distance on the small U-Net caught six, two and four worst-decile cases. Thresholds still need an independent deployment population and a meaningful tolerance. [Signal comparisons](reliability_study.md)

## Why disagreement-based acquisition struggled

At 96 labels the three-pool mean RMSEs were 0.10325 ± 0.00108 for random, 0.12559 ± 0.01843 for disagreement and 0.10047 ± 0.00820 for diversity. Diversity beat random on two pools and lost on the original pool. Random beat disagreement on all three. In each pool, the shared 32-label model ranked harder candidates higher on average. After retraining on the first disagreement-selected batch, the correlation with remaining candidates' relative error reversed to −0.730, −0.794 and −0.781. The next 32 selected geometries had lower mean error than the candidate pool in all three cases. The same reversal occurred with per-row MSE. This provides a measured explanation for the second selection round. It does not establish the causal training value of individual labels or demonstrate saved simulations. [Learning curves and retrospective acquisition replay](active_learning_study.md)

## Paper comparison and open decisions

The pinned upstream loss gives inverse-power MSE 0.00062660 on the archived scalar predictor and 0.02005121 when the identical predictor is repeated over 32 channels. Upstream sums all channel errors and divides by one mask. The published value is 0.01553 and its inlet R² is 0.9241 versus our seed-42 value of 0.92238. Historical predictions and training weights are unavailable. A lower local field MSE cannot support a claim of improved paper performance. [Metric reconciliation](../research/metric_reconciliation.md)

The next research decision concerns the target of a warning. We recommend fixing one operational error tolerance and checking a frozen predictor on independently sourced geometries before using disagreement to order new simulations. Three questions need scientific or application-owner judgment.

1. Which failure matters to the intended user: relative field L2, inlet error, or a verified physical quantity? What magnitude makes a prediction unusable?
2. Which independently sourced geometry population and lineage evidence would support that use? Smooth/Rough ancestry remains undocumented, and official Smooth validation participated in checkpoint selection.
3. Does deployment favor the standard FNO's smaller error or the compact FNO's 2.03 MiB footprint, given the real latency and memory budget?

No new physical labels, governing equation or simulation-cost assumption was introduced. [Run index](sprint3_index.json) · [Historical reproduction commands](../research/historical_experiments.md)

---

# Sprint 2 experiments

**Result.** With the same 50-epoch Smooth training budget, final validation RMSE was 0.02343 for FNO-C and 0.08152 for U-Net. FNO used 41.95 million parameters and U-Net used 116,753. The train-only POD + MLP achieved 0.05319 on its own 30-epoch schedule. [Fifty-epoch comparison](#fifty-epoch-comparison) · [Independent checkpoint evaluation](runs/evaluation-fa16b3587c.json)

Primary field metrics are calculated on all pixels of all samples in encoded units. MAE and RMSE pool pixels. Relative L2 averages per-sample error norm divided by target norm. Training uses sum(weight × squared error) / sum(weight), with weight 1 on the first 12 x-planes and 0.1 + 0.8 × (1 − fill) elsewhere. The field arrays retain 320×256 resolution. No new label scaler was fitted.

## Matched Smooth baselines

Both runs used the same 798 training and 100 validation rows, batch 2, seeds 42/43, constant AdamW LR 0.001 and 5 epochs (1,995 updates per seed). FNO used two 8×8-mode layers, width 32 and the approved scalar decoder. The two-level U-Net used widths 16/32/64 and local convolutions. Both receive the release fill. The FNO encoder internally appends coordinates. Entries are fixed-final validation measurements.

| Model | MAE, seeds 42 / 43 | RMSE, seeds 42 / 43 | Relative L2, seeds 42 / 43 |
|---|---|---|---|
| Compact FNO-C | 0.03891 / 0.03701 | 0.05229 / 0.05037 | 0.17587 / 0.16877 |
| U-Net | 0.0692 / 0.0666 | 0.0986 / 0.0960 | 0.3579 / 0.3400 |

The FNO has lower RMSE for both seeds under this budget. This result is conditional on architecture, coordinate treatment, optimization and dataset. The validation set also serves model development. There is no independent test set.

## Reduced-order comparison

The first centered POD mode accounts for 98.936% of Smooth training energy. One and two modes meet the 95% and 99% thresholds. On 100 validation geometries, true-field projection yields RMSE 0.01112 and 0.01062 respectively. Projection uses the target, so these are reconstruction limits. A 320-feature, 128-hidden-unit MLP trained 30 epochs on the official train rows predicts the two standardized coefficients from pooled geometry. Its final validation RMSE is 0.05319, MAE 0.03379 and relative L2 0.15049. Its training objective and budget differ from the neural field baselines. [All POD metrics](runs/pod-175fea7f9e.json)

## Resource probes

Short four-step probes varied modes, width, depth, batch size, precision and learning rate. Modes [80,64], width 32, two layers and batch 4 used 1,065,705,984 peak allocated bytes. Native autocast FP16 failed in cuFFT on padded dimensions [328,264]. The formal runs use FP32. These probes reuse one small batch and measure capacity and cost. Their losses do not estimate validation accuracy. [Step measurements and failure](runs/profile-47114d6279.json)

## Geometry holdout and warning signals

The 798 official Smooth training rows form 796 connected groups under shared geometry ID or identical transformed grids/cores. Rows 445 and 552 are two time states of ID 188. Rows 467 and 479 (IDs 632 and 631) have bitwise-identical fill and identical encoded targets. Both pairs stay together. The official train/validation files contain neither pair across the boundary. Using seed 4401, we selected 100 whole groups (100 rows) from official train. The diagnostic models used the remaining 698 rows, with the official validation file untouched. The input-only distance descriptors use a 4×4 array of coarse solid fractions and two directional edge measures, standardized on training rows.

| Training population | Evaluation population | Ensemble RMSE | Mean relative L2 | Spearman distance vs error | Spearman disagreement vs error | Distance warnings |
|---|---|---:|---:|---:|---:|---:|
| All 798 Smooth train | Official validation, 100 | 0.05058 | 0.16756 | 0.169 | 0.329 | 10 |
| Grouped 698 | Held-out 100 groups | 0.04750 | 0.15638 | 0.159 | −0.151 | 2 |
| Same grouped 698 | Official validation, 100 | 0.05034 | 0.16593 | 0.157 | 0.020 | 8 |

Each ensemble averages final predictions of the two 5-epoch compact FNO seeds. Per-field disagreement is the spatial RMS of pointwise population standard deviations. The distance warning threshold is the 95th percentile of training nearest-neighbor distances excluding same IDs and exactly matching descriptors. Among the 10 flagged official validation cases, mean relative L2 was 0.210 versus 0.163 for the other 90. For the grouped fit, its two flagged held-out cases had *lower* mean error than the others. Disagreement changed sign between evaluation populations. These indicators provide weak, split-dependent ranking evidence. There is no demonstrated calibration or cross-family OOD performance. The new holdout was slightly easier on average than the official validation set for the same fitted ensemble. Distinct populations and one split seed preclude a general claim about difficulty.

## Rough-only check

A separate compact FNO trained for five epochs on all 513 Rough training rows (seed 42). On the 57 official Rough validation rows it reached MAE 0.06723, RMSE 0.08880 and mean relative L2 0.38388. Smooth and Rough have distinct published scaling extrema and interface encodings. This experiment measures within-Rough prediction.

## Fifty-epoch comparison

Both models saw the same 798 official Smooth training rows in the same epoch order. Each made 10,000 AdamW updates at batch 4 (last batch 2), trained in FP32 at full stored resolution, used a two-epoch linear warmup and decayed LR from 0.0025 to 0.000125. One seed (42) was used at this budget. We evaluate both final checkpoints on all 100 official validation fields. The short two-seed experiment above measures initialization sensitivity at a different budget.

| Model | Validation MAE | RMSE | Mean relative L2 | Median epoch s | Peak allocated / reserved MiB | Best weighted-MSE epoch |
|---|---:|---:|---:|---:|---:|---:|
| FNO-C, 80×64 modes | 0.01537 | 0.02343 | 0.06802 | 18.89 | 1015.4 / 1410.0 | 36 |
| U-Net | 0.05522 | 0.08152 | 0.27780 | 9.96 | 369.3 / 438.0 | 43 |

Epoch timing includes validation and synchronization, and excludes checkpoint writes. Each model used its own architecture and capacity. The FNO had 41,949,858 parameters. U-Net uses a narrower local receptive field and no explicit coordinate channels. Only the matched comparisons support statements about these particular configurations.

![Measured validation and acquisition curves](figures/smooth_validation.png)

![Validation row zero with matched target and prediction scales and symmetric signed residual scales](figures/smooth_fields.png)

## Inference footprint and numerical range

Single preloaded full-resolution geometry, CUDA, batch one, ten warmup calls followed by 100 synchronized aggregate timed calls. POD timings here include average pooling, standardization, coefficient prediction and reconstruction. Inference bytes measure the serialized state including buffers and POD basis. Optimizer state and file I/O are excluded.

| Model | ms/geometry | State MiB | Encoded prediction min / max | Pixels outside [0,1] | Worst sample relative L2 |
|---|---:|---:|---|---:|---:|
| 50-epoch U-Net | 1.658 | 0.454 | 0.0007 / 0.9618 | 0.0000% | 0.4167 |
| 50-epoch FNO-C | 4.842 | 160.034 | -0.0208 / 0.8477 | 0.1202% | 0.2480 |
| 5-epoch FNO-C | 3.444 | 2.034 | -0.0657 / 0.7783 | 1.2082% | 0.3614 |
| 5-epoch U-Net | 2.887 | 0.454 | -0.0374 / 0.6601 | 0.0646% | 0.6489 |
| POD + MLP | 0.926 | 1.101 | 0.0254 / 0.9522 | 0.0000% | 0.8514 |

Encoded-space metrics use raw predictions. The extra inlet diagnostic clips negative outputs before undoing the square root, as upstream does. An out-of-range encoded value is a representation violation. Assigning a physical pressure error in Pa would require calibration.

## Comparison with the published 2D experiment

The long FNO uses the original spectral operator, two layers, 32 latent channels, modes [80,64], the thesis scalar projection, full release grid, inlet weighting, AdamW, clipping and the typical 50-epoch schedule. The thesis describes two warmup epochs; this run uses 400 optimizer steps, whereas the current source hardcodes 500. Local batch 4, single-GPU FP32, data order, scalar output, hardware and exact original checkpoint selection differ or remain unverified. Upstream DDP and the broadcasting release implementation were not used.

| Quantity | Thesis Table 5, original 2-layer standard | Local 50-epoch FNO-C |
|---|---:|---:|
| Field MSE (table heading ×10⁻² converted to decimal) | 0.01553 | 0.0006266 |
| Inlet MAE (decimal) | 0.0208 | 0.02047 |
| Inlet MAPE | 13.76% | 11.12% |
| Inlet R² (fraction) | 0.9241 | 0.9224 |

The local field diagnostic undoes the exponent, applies the inlet/geometry weight, and averages batch loss by sample count. Inlet metrics use the first 12 x-planes in inverse-power normalized space. The inlet R² measures agreement across 100 inlet averages. Unverified historical labels, decoder implementation and split details limit the comparison. Repeating our scalar output across 32 channels would multiply the released weighted field loss by 32 (0.02005 under that counterfactual). The historical output tensors are unavailable, so the observed gap cannot be attributed to broadcasting alone. [Thesis, sections 4.1.4, 4.4.3 and Table 5](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/thesis.pdf)

## Offline acquisition

A fixed pool of 256 distinct Smooth training groups was sampled with seed 901, using one representative per group. All strategies shared 32 initial labels and the same two-seed initial fit. At each round, a fresh compact FNO pair trained for five epochs using only acquired labels. Uncertainty ranks pool candidates by mean squared disagreement. Diversity uses greedy farthest-first standardized input descriptors; pool geometries are available without pressure labels. Random sampling uses seed 902. The 100 official validation rows were used only to score completed rounds.

| Acquisition | RMSE at 32 | RMSE at 64 | RMSE at 96 | Relative L2 at 96 |
|---|---:|---:|---:|---:|
| random | 0.11627 | 0.10781 | 0.10203 | 0.25913 |
| uncertainty | 0.11627 | 0.12931 | 0.11401 | 0.45469 |
| diversity | 0.11627 | 0.10779 | 0.10941 | 0.24166 |

One pool, one acquisition seed and three budgets support a feasibility result. Comparing strategies at a fixed budget controls label count and optimizer steps. Across budgets, more labels also give more optimizer updates at fixed epochs. These scores do not measure CFD time or monetary savings.

## Next research decision

Repeat the long comparison across seeds and evaluate warning thresholds on an independent geometry population before making architecture or reliability claims. Keep family-specific scaling explicit. Extending this result to other governing equations or geometry families requires independent validation.
