# Sprint 2 experiments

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
