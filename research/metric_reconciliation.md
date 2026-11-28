# Field metric reconciliation

**Result.** On the identical 100 Smooth validation rows, the pinned upstream loss returns 0.00062660 on scalar inverse-power fields and 0.02005121 when the same scalar predictions are expanded to 32 channels. The paper reports 0.01553. Broadcast changes the numerator by exactly 32× in this controlled replay. It cannot identify the unknown 32 predictions of the historical run.

## Evidence

Thesis Table 5, original two-layer standard 2D model, gives 1.553 under the field MSE heading scaled by 10⁻², inlet MAE 0.0208, inlet MAPE 13.76%, and inlet R² 0.9241. Section 4.1.4 describes a scalar decoder. The published IMAGES code instead returns 32 channels. The target and weight each have one. The training criterion sums weighted squared residuals over all axes and divides by the sum of the one-channel weights. All 32 outputs receive gradients under the released training call. [Thesis](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/thesis.pdf) · [MaskedMSELoss](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/learning/loss.py#L6-L18)

Training operates on stored square-root encoded fields. Evaluation clips at zero and raises both output and target to the reciprocal stored exponent (2 here). The remaining min-max normalization is retained. Weight = 0.1 + 0.8(1 − fill), overwritten to 1 on the first 12 x-planes. Field evaluation averages each batch's normalized loss by its sample count. Inlet metrics take channel 0 and the mean over those 12 planes before computing across-sample MAE, MAPE and R². These quantities have distinct spatial support. [Trainer](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/learning/trainer.py#L199-L227) · [Mask](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/data/dataReader.py#L176-L196)

## Replay on archived seed 42

Fixed 25 batches of four, official row order, frozen weights, FP32. Best refers to minimum **encoded weighted validation loss** at epoch 36. Final is epoch 50. All ablations below reuse identical predictions from a given checkpoint. Global weighting pools numerator and denominator over all pixels, per-sample weighting averages 100 ratios, and batch weighting averages 25 ratios.

| Reduction and space | Best | Final |
|---|---:|---:|
| Unweighted encoded MSE | 0.00054898 | 0.00054920 |
| Global weighted encoded MSE | 0.00051378 | 0.00051618 |
| Per-sample weighted encoded MSE | 0.00056332 | 0.00056532 |
| Batch-weighted encoded MSE | 0.00051248 | 0.00051483 |
| Unweighted inverse-power MSE | 0.00063406 | 0.00062197 |
| Global weighted inverse-power MSE | 0.00063920 | 0.00062885 |
| Per-sample weighted inverse-power MSE | 0.00074197 | 0.00072937 |
| Batch-weighted inverse-power MSE | 0.00063678 | 0.00062660 |
| Same inverse-power prediction replicated over 32 channels | 0.02037701 | 0.02005121 |
| Inlet MAE | 0.02048 | 0.02047 |
| Inlet R² | 0.92099 | 0.92238 |

The paper/local scalar field ratio is 24.8. Changing among the measured scalar aggregation, mask, transform or checkpoint choices leaves a large difference. Channel multiplicity can plausibly explain its scale. Differences in actual channel values, optimizer trajectory, data order, historical preprocessing, checkpoint choice or evaluation code remain possible. Available source and weights cannot settle which produced Table 5. The close inlet scores are compatible with the inlet readout using one channel. No training setting was selected against the paper number. [Full replay record](../reports/runs/reconcile-e42bb502f4.json)
