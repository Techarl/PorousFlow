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
