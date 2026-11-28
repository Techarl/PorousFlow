# Seed stability and model capacity

<!-- Review for a3e18b3c046e6ef8fc35bb133d0a773c7b2e5c77aef482c4ed3ec8e13eb70423 -->
Standard FNO-C scored lower than the original U-Net on all three paired seeds. For FNO the final validation loss was about 18–20 times its training loss, while the final weighted validation loss stayed within 0.5% of the best epoch for each seed. This is evidence of a generalization gap with little late validation deterioration. The small coordinate U-Net instead suffered an optimization failure. Training loss spiked, and the final checkpoint produced exactly 0.22991288 at every official validation pixel. The matched coordinate U-Net also had a transient training-loss spike and finished at RMSE 0.10271. Both controls received the same FNO-derived schedule and only seed 42.
<!-- End review -->

All official runs fit the same 798 Smooth rows for 50 epochs (10,000 AdamW updates), using the same ordered samples within a seed, scalar pressure target, spatial weights, FP32, clipping and two-epoch warm-up/cosine schedule. Seed 42 for the standard models was archived in Sprint 2. Seeds 43 and 44 are new. The modes argument stored for the U-Net repeat is ignored by its constructor. The 100 official validation rows were monitored every epoch and used to select best weights.

## Official validation across initialization and shuffle seeds

Arithmetic mean ± sample SD (three model seeds). RMSE pools all encoded field pixels per seed. Relative L2 averages normalized errors per geometry. The same 100 validation rows appear in every trial.

| Model | Field RMSE | Field MAE | Relative L2 | Weighted MSE |
| --- | --- | --- | --- | --- |
| Standard FNO-C | 0.02412 ± 0.00128 | 0.01584 ± 0.00106 | 0.07163 ± 0.00572 | 0.00055 ± 0.00006 |
| U-Net | 0.08144 ± 0.00030 | 0.05519 ± 0.00021 | 0.27793 ± 0.00194 | 0.00666 ± 0.00003 |

## Best and final checkpoints

Best minimizes encoded weighted validation MSE. Train loss is accumulated over the updates in that epoch. Final uses epoch 50 for every predictor.

| Model | Seed | Best epoch | Best train MSE | Best val MSE | Best RMSE | Final train MSE | Final val MSE | Final RMSE | Final MAE | Final rel. L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard FNO-C | 42 | 36 | 0.000039 | 0.000514 | 0.02343 | 0.000029 | 0.000516 | 0.02343 | 0.01537 | 0.06802 |
| U-Net | 42 | 43 | 0.006053 | 0.006593 | 0.08131 | 0.005961 | 0.006636 | 0.08152 | 0.05522 | 0.27780 |
| Standard FNO-C | 43 | 47 | 0.000032 | 0.000617 | 0.02559 | 0.000031 | 0.000617 | 0.02560 | 0.01705 | 0.07823 |
| Standard FNO-C | 44 | 33 | 0.000044 | 0.000513 | 0.02331 | 0.000029 | 0.000516 | 0.02332 | 0.01509 | 0.06865 |
| U-Net | 43 | 42 | 0.006397 | 0.006626 | 0.08095 | 0.006271 | 0.006646 | 0.08111 | 0.05497 | 0.27606 |
| U-Net | 44 | 46 | 0.006232 | 0.006646 | 0.08149 | 0.006176 | 0.006691 | 0.08169 | 0.05538 | 0.27993 |
| Matched U-Net + xy | 42 | 14 | 0.010393 | 0.009558 | 0.10109 | 0.009737 | 0.009679 | 0.10271 | 0.06786 | 0.32116 |
| Compact FNO-C | 42 | 46 | 0.000848 | 0.001222 | 0.03580 | 0.000824 | 0.001238 | 0.03609 | 0.02610 | 0.11714 |
| U-Net + xy | 42 | 6 | 0.011777 | 0.011300 | 0.11141 | 0.028521 | 0.028028 | 0.15998 | 0.11704 | 0.51888 |

![Training and validation loss for each seed](figures/sprint3_training.png)

## Accuracy and computational cost

On one RTX 3070 Ti Laptop GPU, latency is synchronized, batch one, averaged over 100 forward passes after ten warm-ups; inputs already reside on the device. State size includes serialized inference weights and buffers. VRAM is the PyTorch allocator high-water mark. Training minutes sum epoch timers including validation, excluding checkpoint serialization, setup and final export.

| Model | Seed | Parameters | RMSE | Inlet R² | ms/input | State MiB | Allocated MiB | Reserved MiB | Epoch minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard FNO-C | 42 | 41,949,858 | 0.02343 | 0.9224 | 4.58 | 160.03 | 1015.4 | 1410.0 | 15.93 |
| U-Net | 42 | 116,753 | 0.08152 | 0.0727 | 1.52 | 0.45 | 369.3 | 438.0 | 8.30 |
| Standard FNO-C | 43 | 41,949,858 | 0.02560 | 0.9194 | 4.59 | 160.03 | 1015.4 | 1410.0 | 15.40 |
| Standard FNO-C | 44 | 41,949,858 | 0.02332 | 0.9152 | 4.58 | 160.03 | 1656.1 | 1898.0 | 15.11 |
| U-Net | 43 | 116,753 | 0.08111 | -0.0080 | 2.35 | 0.45 | 369.3 | 438.0 | 7.89 |
| U-Net | 44 | 116,753 | 0.08169 | 0.0540 | 1.86 | 0.45 | 371.8 | 440.0 | 7.90 |
| Matched U-Net + xy | 42 | 42,071,665 | 0.10271 | -0.0188 | 5.33 | 160.51 | 953.3 | 1032.0 | 18.00 |
| Compact FNO-C | 42 | 531,106 | 0.03609 | 0.8810 | 2.91 | 2.03 | 521.6 | 702.0 | 11.21 |
| U-Net + xy | 42 | 117,041 | 0.15998 | -0.4828 | 1.76 | 0.45 | 373.1 | 438.0 | 8.89 |

The six-level matched U-Net uses widths 16, 32, 64, 128, 256, 512 and a 1,408-channel bottleneck on a 5 × 4 grid. Width was chosen solely by parameter count. It receives normalized x and y on the same grid as the FNO. U-Net + xy changes only the small U-Net input. The compact FNO retains two width-32 layers but uses 8 × 8 modes instead of 80 × 64. The three additional controls each use seed 42. Width, receptive field, Fourier truncation and optimizer response can still affect the comparison.

[Run index and checkpoints](sprint3_index.json) · [Metric reconciliation](../research/metric_reconciliation.md)
