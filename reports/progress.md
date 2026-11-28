# Sprint 2 progress

| Milestone | Implemented and tested | Evidence |
|---|---|---|
| M1-A | Two paired seeds each for channel selection, learned projection and direct scalar output. User approved C. | [Decoder decision](../research/fno_decoder_protocol.md) |
| M1-B/C | Lazy Smooth and Rough files, protected single-channel loss, checkpointing, hardware probes and epoch metrics. The 50-epoch Smooth run uses the published mode counts. | [Experiment summary](experiment_summary.md) |
| M2-A | Two-level U-Net completed both matched budgets: five epochs at two seeds and 50 epochs at seed 42. | [50-epoch U-Net record](runs/decoder-86d63854b5.json) |
| M2-B | Train-only snapshot POD; oracle reconstruction and pooled-geometry coefficient MLP. | [POD record](runs/pod-175fea7f9e.json) |
| M2-C | Deterministic within-Smooth grouping, a separate train-only holdout and two-seed disagreement and geometry-distance diagnostics. | [Split membership](../data/metadata/smooth_group_split.json) |

Offline Active Learning also completed on one 256-group pool. The shared 32-label start and two acquisition rounds are recorded for random, disagreement-based and diversity sampling. [Pool, acquired rows and round metrics](runs/acquisition-7db2c90c7e.json)

Engineering verification covered seven passing tests, portable checkpoint continuation, and four input geometries processed by the CPU batch predictor. The predictor writes HDF5 fields and a Parquet row index. Per-epoch metrics are also indexed locally in MLflow/SQLite. All four raw checksums were reverified.

Review the consolidated experiment summary for final measurements, limits and remaining scientific decisions. Raw fields, large checkpoints and local tracking state are excluded from Git.

## Sprint 3 scientific validation

The scalar metric replay is complete. The 32-channel controlled expansion changes the final inverse-power batch-weighted MSE from 0.00062660 to 0.02005121. The thesis checkpoint and original predictions remain unavailable. [Reconciliation](../research/metric_reconciliation.md)

The three geometry manifests have been verified. The 4401 regeneration exactly matches the archived file. The 4402 and 4403 holdouts each have 100 rows in 100 groups and leave 698 training rows. All four Sandstone HDF5 files passed their release SHA-256 checks. Tests cover the matched network parameter count and scalar output, coordinate ordering, split membership and warning ranking.

The bounded study uses three standard-model initialization/shuffle seeds (42–44), three independent split draws (4401–4403) and three pool draws (901–903). Each split and pool fit uses the same pair of model seeds to isolate the source of variation. The paired official repeat started on the local GPU. The capacity controls were fixed before evaluating new results. [Training queue](../scripts/validation_queue.py)

### Reproducing the bounded runs

In the pinned porousflow environment, run from the repository root. The original seed-42 references remain in their historical directories. A fresh invocation of the two commands below creates new UUID-named trial directories. Save the printed directory names for collection. The U-Net ignores the modes argument.

```powershell
python scripts/fetch_sandstone.py
python scripts/group_split.py --seed 4401
python scripts/group_split.py --seed 4402
python scripts/group_split.py --seed 4403
python scripts/decoder_trial.py --models C --rows 798 --epochs 50 --seeds 43 44 --batch 4 --modes 80 64 --lr 0.0025 --schedule thesis
python scripts/decoder_trial.py --models U --rows 798 --epochs 50 --seeds 43 44 --batch 4 --modes 80 64 --lr 0.0025 --schedule thesis
python scripts/validation_queue.py artifacts/sprint3-reproduction
```

The queue records the IDs for its smoke test, group fits, pools and capacity controls in jobs.json. Reusing the queue directory skips completed jobs. Epoch recovery uses the last complete checkpoint and checks the stored configuration and code revision. The collection step also requires the Sprint 2 reference checkpoints listed in the runner, including the original acquisition pool. On a fresh machine these must be restored locally or regenerated using the archived configs. Use a separate checkout for a new published study so its report index is distinct from this one.
