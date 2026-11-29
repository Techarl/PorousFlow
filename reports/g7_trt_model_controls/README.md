# How the pressure models score against the fixed-density outlet

Five original numerical controls supplied one geometry each from QSGS, RSPM, Voronoi, aluminum foam and carbon electrode. The controls were excluded from the native model fit and validation sets. Their frozen predictions come from the same 128 × 128 masks. The neural values below average the three prespecified seeds within each geometry, then give each geometry equal weight. All pressure, flow per unit depth and resistance values use common numerical fixture units. [Frozen analysis](../../research/g7_trt_frozen_models.md) · [Formal solver and higher-grid readouts](../../research/g7_trt_frozen_model_followup.md) · [Archived fields and weights](predictions.json)

## Reference availability

| Reference | Requested level | Assigned | Passed | Other recorded states |
|---|---|---:|---:|---|
| MAC | H128 | 5 | 5 | — |
| MAC | H256 | 5 | 5 | — |
| MAC | H512 | 5 | 5 | — |
| TRT | H128 | 5 | 5 | — |
| TRT | H256 | 5 | 2 | not_completed × 2, in_progress × 1 |
| TRT | Third level pending | 5 | 0 | not_completed × 5 |

[All assigned levels, exclusions, gauges, actual flows and source hashes](references.csv)

![Same-height boundary models and successive kinetic grids on the same five controls](reference_discrepancy.png)

Each marker represents one control and one mesh comparison. For MAC versus TRT, the denominator is the same-height TRT resistance or common-core pressure norm. For TRT versus TRT it is the finer kinetic reference. A cross below zero denotes an unavailable pair. The 5% line locates the registered numerical sensitivity target. [Mesh changes and per-case availability](trt_adjacent_controls.csv) · [Per-case same-grid values](reference_pairs.csv)

## Same-grid hydraulic and pressure changes

The MAC and TRT pressures have the same downstream-tap reference. The common-core discrepancy is relative L2 with TRT in the denominator. The resistance column divides the actual TRT-minus-MAC resistance by the TRT value. Each reference uses its own outlet flow. The signed flow discrepancy compares the measured TRT outlet flow with the imposed 32×10⁻⁶. Extra pixels are the TRT-only / MAC-only active core counts.

| Level | Control | MAC Δp | TRT Δp | MAC R | TRT R | ΔR / TRT R | Core discrepancy | Extra pixels | TRT Q versus imposed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H128 | QSGS | 0.000836 | 0.0006651 | 26.13 | 20.84 | -25.38% | 25.83% | 463 / 0 | -0.25% |
| H128 | RSPM | 4.253e-06 | 4.02e-06 | 0.1329 | 0.1259 | -5.54% | 5.98% | 0 / 0 | -0.26% |
| H128 | Voronoi | 0.001155 | 0.0009268 | 36.08 | 29.03 | -24.26% | 25.96% | 0 / 0 | -0.25% |
| H128 | Aluminum foam | 8.914e-06 | 8.157e-06 | 0.2786 | 0.2556 | -9.00% | 9.48% | 0 / 0 | -0.26% |
| H128 | Carbon electrode | 3.677e-05 | 3.19e-05 | 1.149 | 0.9996 | -14.96% | 17.01% | 0 / 0 | -0.26% |
| H256 | QSGS | 0.000905 | 0.0008029 | 28.28 | 25.12 | -12.57% | 12.86% | 463 / 0 | -0.13% |
| H256 | RSPM | 4.29e-06 | 4.156e-06 | 0.1341 | 0.13 | -3.08% | 3.46% | 0 / 0 | -0.13% |

[All geometry and mesh pairs, including the production MAC H256 and finer H512 fields](reference_pairs.csv)

## Effect on model errors

Each numerical cell with two entries gives MAC / TRT results on the same geometry and the same common-core pixels. Drop and R errors are ordinary absolute relative errors. Each field produces one signed Δp, and each model predicts R with imposed Q. The core / drop counts show how often the three-seed mean TRT model error (RMSE or absolute drop error) exceeds the corresponding difference between solver references. A sign flip means the fixed predictor changes from under- to over-prediction or vice versa between references.

| TRT H | MAC H | Controls | Model | Core relative L2 | Relative drop error | Relative R error | Model > reference difference, core / drop | Drop / R sign flips (member-cases) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 128 | 5/5 | FNO, ordinary | 935.84% / 1032.89% | 305.04% / 349.48% | 305.04% / 348.42% | 5 / 5 | 0 / 0 of 15 |
| 128 | 128 | 5/5 | FNO, amplitude-balanced | 233.25% / 269.71% | 95.89% / 115.73% | 95.89% / 115.34% | 5 / 5 | 1 / 1 of 15 |
| 128 | 128 | 5/5 | Log ridge + linear profile | 26.96% / 32.13% | 8.94% / 18.99% | 8.94% / 18.78% | 4 / 3 | 2 / 2 of 5 |
| 128 | 128 | 5/5 | Log ridge + rank-8 POD | 26.30% / 30.17% | 8.94% / 18.99% | 8.94% / 18.78% | 4 / 3 | 2 / 2 of 5 |
| 128 | 128 | 5/5 | FNO, signed distance | 917.31% / 1013.73% | 274.66% / 314.45% | 274.66% / 313.55% | 5 / 5 | 0 / 0 of 15 |
| 256 | 256 | 2/5 | FNO, ordinary | 1233.40% / 1274.81% | 165.35% / 169.49% | 165.35% / 169.26% | 2 / 2 | 0 / 0 of 6 |
| 256 | 256 | 2/5 | FNO, amplitude-balanced | 229.17% / 235.87% | 66.05% / 67.00% | 66.05% / 66.91% | 2 / 2 | 0 / 0 of 6 |
| 256 | 256 | 2/5 | Log ridge + linear profile | 36.30% / 39.50% | 8.30% / 13.39% | 8.30% / 13.37% | 2 / 2 | 0 / 0 of 2 |
| 256 | 256 | 2/5 | Log ridge + rank-8 POD | 29.67% / 32.29% | 8.30% / 13.39% | 8.30% / 13.37% | 2 / 2 | 0 / 0 of 2 |
| 256 | 256 | 2/5 | FNO, signed distance | 1153.13% / 1191.03% | 147.67% / 148.85% | 147.67% / 148.75% | 2 / 2 | 0 / 0 of 6 |

At H128, amplitude balancing gives mean common-core relative error 269.71% against TRT versus 233.25% against MAC. The ridge gives 32.13% versus 26.96%. Ridge and POD share one predicted Δp by construction. Their signed drop error changes direction in 2 of 5 geometries.

[Per-control, per-seed error changes and their signs](common_support_pairs.csv) · [All reference pairs and seed-averaged summaries](paired_summary.csv) · [Own-support and common-unit hydraulic errors](own_support.csv)

## Fixed model drops for each control

| Control | Ridge / POD | FNO ordinary | FNO balanced | FNO signed distance |
|---|---:|---:|---:|---:|
| QSGS | 0.00092 | 0.0002256 | 0.0002234 | 0.0002703 |
| RSPM | 3.649e-06 | 1.526e-05 | 6.725e-06 | 2.966e-06 |
| Voronoi | 0.001064 | 0.002685 | 0.003514 | 0.002656 |
| Aluminum foam | 8.652e-06 | 6.158e-05 | 1.456e-05 | 5.345e-05 |
| Carbon electrode | 4.035e-05 | 0.0002096 | 2.388e-05 | 0.0002019 |

[All 55 signed predictions, imposed Q and R](model_hydraulics.csv)

## Replay

Run from the repository root after restoring the native masks, frozen weights, MAC controls and the available native TRT source arrays. `--verify` reconstructs the actual 55 predictions from weights. The comparison command scores their archived bytes and checks the original fields and worker fingerprints. The reference table includes the union of the five requested controls at every registered stage.

```powershell
python scripts/g7_trt_control_predictions.py --verify
python scripts/g7_trt_model_compare.py
```
