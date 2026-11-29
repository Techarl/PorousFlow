# PorousFlow progress

## Sprint 4 — physical validation and engineering readiness

Completed the physical-semantics audit, evaluated four archived seed-42 predictors on all 100 official Smooth validation rows, reviewed two independent 2D CFD collections, and built the local Streamlit workbench. The benchmark, raw files and historical checkpoints were preserved. No new model was trained. The compact FNO remains a single-seed 50-epoch candidate.

- **Physical readouts.** Standard FNO band-to-band lattice pressure-drop MAE was 0.0007333; its reciprocal-drop relative error was 7.79% at the median and 25.02% at P90. The report distinguishes the source author's fitted native-grid mD relationship from this validation against released fields. The first audit attempt failed at JSON serialization after computing the rows. A complete rerun produced the archived result. [Semantics](../research/physical_semantics.md) · [Run and measurements](physical_validation.md)
- **External evidence.** Reviewed single-phase periodic OpenFOAM and transient two-phase GeoChemFoam data, their geometry, licenses and boundary conditions. Neither supports a direct score on the frozen target. No external simulation archive was downloaded. [Comparison](../research/external_dataset_review.md)
- **Workbench.** Tested model comparisons, shared-scale field maps on an actual compact FNO row, a six-geometry POD CPU batch with HDF5/Parquet outputs, and MLflow run inspection. Recalculated all six batch RMSEs from saved fields. SQLite contains metadata and scalar metrics, and field arrays stay in HDF5. The physical evaluation is registered in MLflow with 48 scalar metrics and checkpoint references. [Launch and batch commands](../README.md)
- **Verification.** Fourteen pytest tests passed. New tests cover inverse scaling, fluid-only gradient edges, invalid drops, labeled/unlabeled multi-batch inference, cleanup after a late invalid input, and Streamlit navigation. Checked all four parameter counts from loaded models and all four 100-row Parquet tables against the reported drop statistics. The localhost Streamlit health check returned OK.
- **Review gate.** Choose the engineering observable, target population and acceptance criterion before commissioning new simulations or adding a physics loss. [Four proposed experiments](../research/sprint4_research_proposal.md)

## Sprint 2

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

The bounded study uses three standard-model initialization/shuffle seeds (42–44), three independent split draws (4401–4403) and three pool draws (901–903). Each split and pool fit uses the same pair of model seeds to isolate the source of variation. All paired official repeats and capacity controls completed on the local GPU. The capacity controls were fixed before evaluating new results. [Training queue](../scripts/validation_queue.py)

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

### Completion and resources

Ten automated tests passed. Independent checkpoint replay verified all nine official predictors, both evaluation populations of the six group/model combinations, and the frozen membership and budgets of all three pools. The group-trained per-seed holdout errors agree with the logged final training-time validation values. All six uncertainty acquisitions across the three pools reproduced the archived top-32 rows. SQLite MLflow contains 36 finished training histories across Sprints 2–3 and 16 finished diagnostic/acquisition/reconciliation entries.

During the monitored part of the session, 192 device-wide readings at roughly 30-second intervals showed a maximum 2,544 of 8,192 MiB in use, 69 °C and 85.58 W. These sampled maxima span 00:04:45 to 01:40:37 on 2026-11-29 in Shanghai and exclude the start of training. Per-run CUDA allocator peaks, epoch times, latency and model sizes are in the model report. The largest observed official training allocation was 1,656.1 MiB. Members sharing a sequential process can retain allocator state between seeds. [Device telemetry](runs/sprint3_gpu_samples.csv) · [Training records and inference costs](repeated_seed_summary.md)

The local GPU completed all fits. A direct Git push returned a connection reset. The remote ref was checked and subsequent updates used the authorized port-8800 proxy. The two coordinate CNN controls showed training instability, including a constant final prediction from the small coordinate U-Net. All outcomes remain in the reports.

From the original checkout, the completed local artifacts can be audited with `python scripts/verify_validation.py`. The collection command for this run was `python scripts/collect_validation.py artifacts/sprint3-queue decoder-7ed829e334 decoder-3d725532e9`. The numerical tables and loss figure can be regenerated with `python scripts/validation_tables.py`. The portable JSON and per-row Parquet files are under reports/runs. Model and optimizer states remain under the run IDs in local artifacts. [Scientific conclusions and outstanding decisions](experiment_summary.md)

## Sprint 4 external pilot

Six frozen models completed both the 100-row official Smooth evaluation and predictions for 16 registered geometries from two external parents. Compact seeds 43 and 44 completed their predeclared 50 epochs. Two empty reference channels passed. The source ID 26 geometry failed the predeclared IoU and fill-error gates, leaving external flow labels pending. [Sprint 4 summary, commands and costs](sprint4_summary.md) · [Solver evidence](s4_solver_bridge.md)

## Sprint 5A

The bounded public-source recovery found no authenticated Smooth ID 26 native pair. All six frozen models were checked, and spatial diagnostics on the sixteen development geometries are available in the registered workspace. The independent benchmark requires a scientific decision. [Feasibility and commands](sprint5a_feasibility.md)

## Sprint 5B Phase 1

Independent TRT benchmark v1 passed both analytical grids. The source-like obstructed control reached its fixed 160,000-step limit with fluid mass drift above tolerance. Phase 2 is on hold. [Gate results and resources](s5b_resource_estimates.md) · [Convergence history and next decision](s5b_obstructed_trial.md)
