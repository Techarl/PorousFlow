# Three-seed pressure-field replication

Adding Rough training data reduced mean fluid pressure RMSE on Rough validation by **74.45%** in the initialization-matched comparison. The individual reductions were 76.50%, 73.82% and 72.70%. The paired 95% bootstrap interval over validation geometry groups was 65.49% to 80.85%, conditional on the three fits. The Smooth mean RMSE reduction was 0.58%, with an interval from −13.78% to +16.20%. This estimates the benefit of representing Rough in the training set while holding architecture, initial weights and optimizer updates fixed. The added 513 rows change both training-set size and domain composition. A production setting with entirely new parent specimens would require a separate evaluation. [Matched comparison by seed](init_matched_seed_metrics.csv) · [Paired intervals](init_matched_paired_changes.csv)

| Official validation | Matched Smooth-only → combined fluid RMSE | Relative L2 | Drop MAE |
|---|---:|---:|---:|
| Smooth, 100 groups | 0.00092244 → 0.00091707 | 0.2596 → 0.2050 | 0.0014522 → 0.0013972 |
| Rough, 57 groups | 0.00368084 → 0.00094061 | 7.3185 → 1.0925 | 0.0034282 → 0.0012924 |

Rough drop MAE fell by 62.30%, with a paired geometry interval of 46.58% to 73.22%. Mean Rough relative L2 still exceeded the zero-field value of 1.0. Smooth drop MAE fell by 3.79%, with an interval from −10.07% to +18.73%. The uncertainty intervals resample geometries. Each associated training-seed range is reported separately. [Matched variation across three seeds](init_matched_seed_variability.csv) · [Matched per-group means](init_matched_validation_groups.csv)

## Repeating the archived protocol

On the 57 Rough validation geometries, adding 513 Rough training rows to 798 Smooth rows reduced average fluid pressure RMSE at all three seeds. The reductions were 71.61%, 71.80% and 68.75% for seeds 42, 43 and 44. The reduction calculated from the three-seed mean errors was 70.78%. Smooth validation changed direction across seeds. Its reductions were 8.41%, −11.63% and 0.90%, giving −0.79% from the three-seed mean errors. A negative reduction denotes higher error with joint training. [Twelve seed/domain/model measurements](seed_metrics.csv) · [Per-seed differences](paired_changes.csv)

The study retained the publisher's 100 Smooth and 57 Rough validation rows. Each evaluation row belonged to a separate detected geometry group. The dataset audit found 1,307 groups among the 1,311 training rows. Original parent-specimen lineage is unresolved. Each final model received 1,640 AdamW updates at a learning rate of 0.001 and a batch size of four. The fractional fill channel, architecture, pressure decode, fluid weights, pressure scale and terminal-checkpoint rule follow the seed-42 experiment. Training order and initialization use a run-specific seed. The archived U-Net, POD/Ridge, zero and mean-field controls remain available for the same evaluation files. [CPU baselines and grouping](../dual_a_cpu/README.md) · [Historical and joint neural comparisons](../dual_a_deep/README.md)

Each pressure RMSE first averages squared field error with weights equal to open fluid fraction, then takes the square root. The table averages per-image RMSE within each domain. Relative L2 normalizes per-image weighted error by the reference field norm. Drop MAE compares upstream-minus-downstream pressure averaged in the first and last 12 planes with the same fluid weights. Pressure is in lattice gauge units. The primary three-seed effect is the relative change between the two mean errors. For the paired validation interval, we average each group's error over the three fitted seeds and resample group pairs 4,000 times within each domain. This interval holds those fits fixed. The observed seed ranges describe the three training runs. [Group scores](validation_groups.csv) · [Seed variation](seed_variability.csv)

## Checking the starting weights

The archived program trains the Smooth FNO before the combined FNO. On the first call its upstream module constructs a default SIREN decoder at import time and consumes random numbers before the FNO layers initialize. Later calls see an already loaded module. Reconstructing these two paths in a fresh CPU process at each seed produced different values in all 17 state tensors. The original-order comparison above reproduces that behavior. [Per-seed initialization and data-loader generator hashes](init_audit.json) · [Pinned model implementation](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/models/fno.py)

The matched control imports the same module before resetting the seed. It checks the complete initial state of each new Smooth-only fit against the reconstructed combined starting state for that seed. The original combined training runs recorded terminal checkpoints. Their initial-state hashes were reconstructed from the frozen code and seed. The matched control records its actual initial-state hash inside model creation, before training. The batch generator starts with the same seed in both conditions. Dataset membership determines which examples enter each batch. [Matched worker](../../scripts/final_a_matched.py)

## Reproduction

From the final branch in the porousflow environment, use the four locally verified HDF5 files and upstream revision `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. The following commands check scheduler/file identities, rebuild the domain tables, and compare per-image CPU scores with the GPU scores saved for the terminal weights. The matched command checks the three additional Smooth fits. It reuses the validated combined fits. [Archived data identity](../dual_a_deep/combined/inputs.json)

```powershell
python -B scripts/final_a_report.py --data ../repo/data/raw --upstream ../upstream
python -B scripts/final_a_report.py --matched --data ../repo/data/raw --upstream ../upstream
```

The seed-42 terminal weights remain in the original release. Directories `43` and `44` contain the replicated original-order fits. Each seed directory stores its additional matched Smooth control. The fit tables list terminal checkpoint and per-group score-file hashes. The GPU requests record the training commands, inputs and time limits. [Frozen seed 42](../dual_a_deep/combined) · [Original-order request](gpu_request.json) · [Matched-control request](init_matched_gpu_request.json)

The shared meter recorded 590.14 GPU job-seconds for the four original-order fits and 362.52 GPU job-seconds for the three new matched starts. The seven new fits therefore consumed 952.66 GPU job-seconds, including model initialization, training, evaluation and export. Both scheduler runs completed with exit code zero and zero transferred bytes. [Original-order scheduler receipt](gpu_receipt.json) · [Matched scheduler receipt](init_matched_gpu_receipt.json) · [Checkpoint hashes](fits.csv) · [Matched checkpoint hashes](init_matched_fits.csv)

Single-thread CPU replay covered every archived model/validation-image pair in both comparisons, including 942 original-order and 471 additional matched predictions. Across those 1,413 predictions, the largest absolute CPU/GPU differences were 2.76 × 10⁻⁹ for fluid RMSE, 1.83 × 10⁻⁵ for relative L2, 3.97 × 10⁻⁹ for drop absolute error and 1.32 × 10⁻⁷ for encoded RMSE. Every comparison passed the fixed tolerance (relative 10⁻³ plus absolute 10⁻⁷). The nine complete validation passes took 261.93 seconds. [Original-order CPU checks](cpu_replay.csv) · [Additional matched CPU checks](init_matched_cpu_replay.csv)
