# Sandstone pressure-field neural models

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

In the porousflow environment, place the raw HDF5 files in the source checkout's `data/raw` and use upstream revision `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. The three inference bundles include model weights, original training configurations and checkpoint hashes. From the dual-task worktree run the following. [Publisher manifest](../../data/metadata/mendeley-v2.json) · [Pinned upstream source](https://github.com/NuxNux7/Permeability-from-FNO/tree/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085)

```powershell
python -B scripts/dual_a_deep_eval.py --source ../repo --upstream ../upstream
```

## Combined-data neural training

The shared G7 inbox has the request `dual-a-native-s42` with a 750 s estimate and 1,500 s hard cap. Dispatch was paused at submission. At reporting time there was no worker receipt and no measured result for this run. The request uses the primary GPU meter and preserves outstanding G7 reservations. [Submitted request](gpu_request.json)

The worker compares Smooth-only fill FNO, combined fill FNO, combined fill-plus-SDF FNO and a combined multiscale U-Net. Each final model gets 1,640 optimizer updates with batch size four, seed 42 and a shared fixed pressure scale. Fill-only FNO sees a zero second channel to match the SDF architecture. The auxiliary SDF comes from the half-fill isosurface; the fractional fill channel remains available in full. The two U-Net learning rates are compared on the group-held development rows of the official training files before a full refit. The worker produces terminal weights with hashes, optimization traces, elapsed times and every official validation prediction's metrics. Forward shapes and finite output values passed a CPU check for both architectures. [Training worker](../../scripts/dual_a_deep_train.py)
