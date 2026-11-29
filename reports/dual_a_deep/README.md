# Sandstone pressure-field neural models

Adding 513 Rough pressure fields to the 798 Smooth training fields reduced the fill-input FNO’s mean per-image fluid RMSE by 71.6% on the 57 Rough validation images. The 100 Smooth validation images had an 8.4% lower point estimate. For Smooth the paired 95% bootstrap interval for the absolute difference crossed zero. Both models had 1,640 optimizer updates, seed 42, the same architecture and learning rate, and no access to official validation labels during fitting. [Paired mean RMSE differences over observed geometry groups](combined/paired_rmse.csv)

| Training input and model | Smooth RMSE | Rough RMSE | Smooth / Rough relative L2 | Smooth / Rough drop MAE | Fit time |
|---|---:|---:|---:|---:|---:|
| Smooth fill FNO | 0.000943 | 0.003330 | 0.283 / 6.420 | 0.001526 / 0.003417 | 136.5 s |
| Combined fill FNO | 0.000863 | 0.000945 | 0.195 / 1.133 | 0.001278 / 0.001319 | 135.5 s |
| Combined fill + SDF FNO | 0.000862 | 0.000946 | 0.195 / 1.126 | 0.001270 / 0.001315 | 161.7 s |
| Combined multiscale U-Net | 0.002228 | 0.001815 | 0.679 / 3.889 | 0.003609 / 0.003280 | 104.2 s |

The absolute change in mean RMSE from adding Rough was −0.002385 on Rough (95% interval −0.002956 to −0.001827) and −0.000079 on Smooth (−0.000186 to +0.000030). The SDF effect intervals crossed zero on both domains. The paired bootstrap used 4,000 draws within each domain with the model seed held fixed. The validation rows represent 157 detected geometry groups with unresolved parent lineage. For the combined fill FNO, the Rough mean relative L2 remained above the zero field's 1.000. The Rough-only historical compact FNO also gave a slightly lower absolute RMSE on Rough under a different training protocol. These results support adding Rough examples for coverage. The single-seed comparison leaves the ranking of the two fill representations uncertain. [Error distributions and single-image inference costs](combined/summary.csv)

All three joint models trained on 1,311 released rows. Each used 1,640 updates at batch size four. The scalar output was lattice gauge pressure divided by a fixed scale of 0.01. Both FNO variants had 531,009 parameters. The two input channels contained fill and either zero or the SDF from the half-fill isosurface. The fractional fill values stayed intact. The 117,185-parameter U-Net learning rate was selected from 0.001 and 0.0003 using only 1,146 inner-training and 165 development rows. The winning learning rate 0.0003 was used for the full refit. Median synchronized GPU forward latency at batch size one was 6.60–7.38 ms for the FNO runs and 3.64–3.65 ms for U-Net, excluding geometry preparation. [Internal selection](combined/cnn_tuning.json) · [Worker](../../scripts/dual_a_deep_train.py)

The main G7 scheduler metered 620.48 s of GPU job time including tuning, training, inference and startup. It reported exit code zero, 7,158,060 product bytes and zero network bytes. The four terminal model states and 628 evaluation rows matched the primary scheduler’s output hashes. A separate one-thread CPU replay loaded every model and reproduced all four checked metric values on 16 selected model/geometry pairs (first and worst-RMSE row per domain and model) to relative tolerance 0.001 or absolute tolerance 10⁻⁷. [Scheduler receipt](combined/gpu_receipt.json) · [CPU replay](combined/cpu_replay.csv) · [Submitted request](gpu_request.json)

## Historical single-domain transfer

The compact FNO fitted to 513 Rough rows gave the lowest mean per-image fluid pressure RMSE on the 57 official Rough validation rows among these three historical models. Its mean relative L2 was 1.275, exceeding the zero gauge-pressure predictor's 1.000. Relative L2 gives a small-amplitude field the same weight as a large-amplitude field. Median true pressure drop was 0.00172 on Rough and 0.00376 on Smooth. Both absolute and relative errors matter for the Rough domain. [Per-image measurements](validation.csv) · [Zero and POD comparisons](../dual_a_cpu/summary.csv)

| Five-epoch terminal model | Validation domain | Mean fluid RMSE | Mean relative L2 | 90th percentile relative L2 | Drop MAE |
|---|---|---:|---:|---:|---:|
| Smooth FNO | Smooth | 0.001198 | 0.354 | 0.688 | 0.001894 |
| Rough FNO | Smooth | 0.001768 | 0.371 | 0.664 | 0.002858 |
| Smooth U-Net | Smooth | 0.002426 | 0.834 | 1.549 | 0.004018 |
| Smooth FNO | Rough | 0.003276 | 6.429 | 16.176 | 0.003623 |
| Rough FNO | Rough | 0.000923 | 1.275 | 3.262 | 0.001338 |
| Smooth U-Net | Rough | 0.003492 | 7.141 | 16.643 | 0.004106 |

All three final checkpoints used seed 42, five epochs, a batch size of two and the full official training file of their respective domain. This gives more optimizer updates on the 798 Smooth rows than on the 513 Rough rows. These results cover 100 Smooth and 57 Rough validation geometries, each in a separate detected validation group. Exact parent specimens remain undocumented. Historical runs evaluated the official validation files during training. The current replay used each terminal checkpoint. The older 50-epoch Smooth study also reported three-seed domain drop MAE of 0.001225 for compact FNO and 0.000793 for standard FNO. The five-epoch transfer replay measures a different budget. [Historical 50-epoch study](../sprint4_results.md) · [Input and model hashes, metrics and timing](metrics.json)

The forward pass receives the fractional fill image. Each historical network predicts a square-root-encoded field under its training-domain bounds. We invert with those bounds and convert to gauge pressure in lattice units. Each reference uses the corresponding validation file's bounds. Fluid weights are one minus the stored fill fraction. The signed drop subtracts the downstream fluid-weighted mean over the final 12 planes from the upstream fluid-weighted mean over the first 12. The RMSE column averages one weighted RMSE per image. The JSON also provides pixel-pooled RMSE. Original, unmodified within-domain encoded RMSE agrees with each historical training log to within 1.1 × 10⁻⁸. [Scoring implementation](../../scripts/dual_a_cpu.py)

The projected-input replay averages nonoverlapping 4 × 4 blocks and replicates each average to the original 320 × 256 stored grid. Targets, scoring masks and weights retain their original resolution. With this intervention the Smooth-trained FNO's mean RMSE rose from 0.001198 to 0.001337 on Smooth and from 0.003276 to 0.003371 on Rough. This compares model-input resolution on released arrays. The source solver ran on a finer grid. [All twelve model/domain/input combinations](metrics.json)

The two FNO checkpoints each have 531,106 parameters and required 71.9 s of historical train/evaluation time on Smooth and 46.5 s on Rough. The 116,753-parameter Smooth U-Net took 55.0 s. Current CPU inference used one model thread and batch size one. Native-input median forward time ranged from 121 to 129 ms. The final 942 forwards took 117.2 s summed across timed calls, excluding file access and error calculations. Current GPU usage for this replay was zero.

## Reproduction

In the porousflow environment, place the raw HDF5 files in the source checkout's `data/raw` and use upstream revision `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. The three historical inference bundles include model weights, original training configurations and checkpoint hashes. From the dual-task worktree run the following. [Publisher manifest](../../data/metadata/mendeley-v2.json) · [Pinned upstream source](https://github.com/NuxNux7/Permeability-from-FNO/tree/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085)

```powershell
python -B scripts/dual_a_deep_eval.py --source ../repo --upstream ../upstream
```

The second command verifies all archived GPU products, recalculates their validation summaries and replays the selected rows from the archived joint-study weights on CPU.

```powershell
python -B scripts/dual_a_deep_report.py --data ../repo/data/raw --upstream ../upstream
```
