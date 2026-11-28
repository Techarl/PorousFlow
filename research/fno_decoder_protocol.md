# 2D decoder protocol

The user approved protocol C after the paired trial. Thesis §4.1.4 (printed p. 34) specifies a two-layer 2D projection with 32 input features, fourfold hidden expansion and one pressure field. Section 5.3 (p. 51) specifies the activation-free block. This supports a 32 → 128 → 1 pointwise decoder. The 32 hidden features have no documented independent physical meanings. The exact training configuration used to generate Table 5 remains unverified. [Thesis](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/thesis.pdf)

The released IMAGES setup builds a decoder that restores width 32. FNOArch returns that tensor. The training numerator sums squared errors over 32 broadcast channels while its denominator sums weights for one field. For identical output planes the loss is 32 times the scalar loss. Evaluation applies the field loss to all channels and selects channel zero for the inlet average. A therefore follows the inlet readout while changing the training objective. [2D setup](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/main.py#L129-L154) · [Decoder](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/models/feedForward.py#L49-L78) · [Loss](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/learning/loss.py#L11-L17) · [Evaluation](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/learning/trainer.py#L208-L226)

## Paired trial

Three epochs, 64 fixed Smooth training rows, all 100 official validation rows, two seeds, full resolution, FP32, batch 2, AdamW with constant LR 0.001, two layers and 8×8 modes. A selects channel zero. B adds the learned mixing layer from M0. C copies channel zero's incoming weights and bias into a scalar output convolution. The branches start with matching shared parameters. With per-output weight normalization, the unused rows of A do not contribute to the scalar loss. A and C should therefore agree up to numerical precision.

| Decoder | Final RMSE, seed 42 | Final RMSE, seed 43 | Mean sample relative L2, seed 42 / 43 |
|---|---:|---:|---:|
| A | 0.109992151 | 0.109086417 | 0.358873 / 0.318434 |
| B | 0.110402968 | 0.111210330 | 0.370208 / 0.300499 |
| C | 0.109992150 | 0.109086417 | 0.358873 / 0.318434 |

The choice of C follows the thesis and eliminates 31 unused output filters. The trial is too small to rank decoder accuracy. A regression test initially exposed a seed mismatch caused by the upstream default SIREN being constructed at import. Preserving the RNG state around that import restored paired initialization. The tests exercise all decoder shapes, reject broadcasting, and check inlet weighting and the density transform.
