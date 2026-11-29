# Restoring the pressure fits

Run commands from the repository root in the porousflow Conda environment. The original Permeability-from-FNO code must be available in ../upstream at commit 96d63f67c333e46840f0c3b4f1bdfff2ab9b9085 for FNO reconstruction. A released native or coarse model bundle includes weight files, model training contracts, the complete per-run traces, ordered per-split predictions and the terminal GPU worker logs for that domain. The archived predictions are already in common lattice-pressure units and use each predicted downstream tap mean as the gauge.

```powershell
python scripts/g7_model_bundle.py restore all
python scripts/g7_fit_report.py g6_diagnostic
python scripts/g7_fit_report.py native
```

For direct inference on a new prepared solid mask, call `g7_models.infer(checkpoint, masks, device="cpu")` with the scripts directory on the module search path. Each occupancy mask has x,y ordering, Boolean solid values and open inlet/outlet buffers. The two supported study grids are 40 × 32 for the historical diagnostic and 160 × 128 for the native comparison. Inference computes distance channels from geometry according to the selected recipe. No pressure observation enters the calculation.

## Device precision

The native deployment command accepts an unbuffered 128 × 128 boolean mask. Its default device is CPU. With CUDA, its default `--cuda-mode strict` disables TF32 for convolution and matrix multiplication, disables cuDNN benchmarking and requests deterministic cuDNN convolution. This matches the native training settings. The `--cuda-mode original` option restores the measured flags from the original export environment. The original role batches contained up to eight geometries. The public single-geometry command records the device, selected mode and effective flags in each output.

```powershell
python scripts/g7_infer.py --mask geometry.npy --device cuda --recipe fill_mixed --output forecast.npz
python scripts/g7_infer.py --mask geometry.npy --device cuda --cuda-mode original --recipe fill_mixed --output original-mode.npz
```

The registered comparison reports use the original export hashes. The precision companion replays those exports and measures device and batch effects on identical frozen weights. For an independent run use a clean checkout with the complete native releases available, then execute `python scripts/g7_device_precision.py` and `python scripts/g7_verify_precision_cli.py`. The companion stores its own pressure fields, receipt, timing and per-case discrepancies under the native model release.

## Repeating a fit

Use separate fresh workspaces for reproduction. Restore the corresponding geometries and accepted/failed reference job folders before fitting. The original G6 adequacy test reused the reviewed G6 fitting code and extended its cosine schedule, under serial GPU timing. The G6 diagnostic fit source was frozen at d8e3105. After the coarse stage, native-specific split and group-balancing code was added. For reproducing a model from scratch, use the exact fit-code SHA files listed in its contract and the associated source revision.

```powershell
python scripts/g7_adequacy.py
python scripts/g7_train.py g6_diagnostic
python scripts/g7_export_models.py g6_diagnostic
python scripts/g7_learning_curve.py g6_diagnostic
```

For native data, run from the native implementation revision. The qualification receipt and frozen split must be present. The selection stage draws from train/development rows only. It will halt on a missing numerical job because an absent case and a terminal failure have different meanings.

```powershell
python scripts/g7_native_training.py schedule
python scripts/g7_native_training.py curve
```

The initial learning curve activated 24 independent training groups. After their numerical jobs reach terminal status, use the immutable split for this first expansion. The new development comparison controls whether the remaining 76 sibling geometries are enrolled. If the second stage is activated, repeat the expansion command with `data/metadata/g7_split_expanded_100.json`. Fit the final panel on the last activated split. The selection receipt records its exact path and hash. Failed jobs keep their enrollment and are excluded from model fitting.

```powershell
python scripts/g7_native_training.py expansion --split data/metadata/g7_split_expanded_024.json
$finalSplit = 'data/metadata/g7_split_expanded_024.json'
# Set $finalSplit to the immutable _100.json file if its enrollment was activated.
python scripts/g7_native_training.py panel --split $finalSplit
python scripts/g7_development_exports.py
```

The mesh-sensitivity decision is recorded at `reports/g7_models/native/reference_sensitivity_decision.json`. A true development trigger calls for `python scripts/g7_refined_training.py train` before the confirmation populations can be used. The command fits the three primary recipes at each reference level on the same common qualified training groups and selects each checkpoint on the corresponding development targets.

After the required selections are sealed, verify the original master lock and run the final export. A clean checkout needs the baseline weights named by the lock. For this enrollment they are in the expanded baseline release.

```powershell
python scripts/g7_baseline_bundle.py restore --tag expanded
python scripts/g7_seal_confirmation.py --verify
python scripts/g7_export_models.py native
```

For a triggered paired refit, also run `python scripts/g7_refined_training.py export` to export geometry-only predictions from both panels. For the released comparison use the retained exports when comparing numbers across platforms. `python scripts/g7_model_bundle.py restore native --root PATH` verifies the model artifacts in an alternative directory and refuses a conflicting existing file.
