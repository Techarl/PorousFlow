# Permeability image regressors

Training used 3,147 synthetic geometries with published Tier 2 targets. Another 675 geometries formed the development set and 675 the internal group holdout. The 700 external slices stayed outside training and epoch selection. No Tier 1 training labels qualified.

Each architecture used seed 42, batch size 16 and AdamW with initial learning rate 0.0003. Each response was standardized with training-only mean and standard deviation in the published raw K coordinate. Each checkpoint minimizes development MAE over the recorded epochs. The VGG19 control has the VGG19 convolution stack and a smaller regression head. The separate publisher replay uses the authors' own weights.

| Model | Best epoch | Parameters | GPU wall seconds charged | Internal K MAE | Internal MAPE | Internal R² | Nonpositive internal predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| small_cnn | 9/10 | 23,553 | 25.4 | 6.1565e-05 | 400.40% | 0.9133 | 180 |
| resnet18 | 7/10 | 11,170,753 | 92.3 | 3.9418e-05 | 230.62% | 0.9679 | 136 |
| vgg19_control | 9/10 | 20,097,217 | 408.6 | 3.6988e-05 | 172.07% | 0.9584 | 23 |

Of the 675 internal geometries, the 68 with the smallest published K account for these shares of total absolute percentage error — small_cnn 56.1%, resnet18 54.2%, vgg19_control 55.8%. This is a descriptive breakdown of the frozen holdout.

All external images were decoded again using the verified publisher-mask corrections and the frozen best checkpoint. Predictions are in published K coordinates. The 392 and 292 external slices in the table share their two parents with the sixteen previously inspected development slices. The eight previously seen slices per parent are reported separately. Foam labels have incomplete solver verification (Tier 2). All carbon labels failed the documented continuity tolerance (Tier 3), so their tabulated errors describe agreement with the released numbers.

| Model | External parent | Tier | Slices excluding 8 prior cases | MAE | MAPE | R² | MAE log K (positive predictions) | Nonpositive |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small_cnn | aluminum_foam_CT | 2 | 392 | 7.6346e-05 | 13.84% | 0.4352 | 0.1489 | 0 |
| small_cnn | carbon_electrode_reconstruction | 3 | 292 | 3.7899e-05 | 22.13% | 0.0486 | 0.2491 | 0 |
| resnet18 | aluminum_foam_CT | 2 | 392 | 7.3683e-05 | 14.74% | 0.5073 | 0.1436 | 0 |
| resnet18 | carbon_electrode_reconstruction | 3 | 292 | 3.9989e-05 | 27.61% | 0.0304 | 0.2309 | 0 |
| vgg19_control | aluminum_foam_CT | 2 | 392 | 5.2243e-05 | 9.62% | 0.7415 | 0.0982 | 0 |
| vgg19_control | carbon_electrode_reconstruction | 3 | 292 | 2.8494e-05 | 18.22% | 0.5528 | 0.1829 | 0 |

The metric file includes every split with its aggregate, per-folder, per-family and external parent results. MAPE uses all positive published targets. Log-MAE reports its own denominator and uses positive predictions. Raw MAE and R² include nonpositive predictions. The cost table gives training, export, single-thread CPU external inference time and checkpoint bytes. The three workers' original predictions.csv files preserve their earlier external decoding. Use scored.csv and metrics.csv for the final corrected evaluation. [Metrics](metrics.csv) · [Costs](costs.csv)

To reproduce from this worktree, use a CPU-capable PyTorch and torchvision environment with the restored JPEGs, frozen split and audited release manifests. Each invocation verifies the archived request, receipt, inputs, weights and worker outputs before scoring. The three commands regenerate the combined tables automatically when all model outputs are present.

```powershell
python scripts/dual_b_neural_report.py small_cnn
python scripts/dual_b_neural_report.py resnet18
python scripts/dual_b_neural_report.py vgg19_control
```
