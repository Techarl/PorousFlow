# Historical experiments and workbench

Run the examples from the repository root. The original Smooth explorer and the separate fixed-grid benchmarks use their own checkpoints and pressure conventions. For the dual-task study, see the [research overview](../README.md).

## Native-geometry pressure and hydraulic resistance

Across 230 prespecified geometries, 201 have consecutive fixed-shape reference grids that pass both physical checks and the 5% field and resistance criteria. These native fields use an incompressible fixed-pressure outlet. The original fixed-density lattice outlet has a separate bridge and eligibility record. [Mesh evidence and failures](../reports/g7_native_mesh_convergence.md) · [Accuracy on the supported geometries](../reports/g7_mesh_models/all/results.md) · [Boundary definitions](../reports/g7_reference.md)

The study preserves the 128 × 128 pore geometry and measures the pressure field and tap-drop resistance under a prescribed velocity inlet. Eighteen FNO/CNN fits and five simple predictors were sealed before scoring new geometries. On 18 new high-porosity cases, balancing the FNO's loss reduced core RMSE and drop MAE by 84.0% and 84.4%. Its mean relative field error was still 990%, compared with 71% for a geometry regression with a linear profile. On new Voronoi instances its drop MAE increased 33.9%. The report distinguishes model error, physical eligibility, sensitivity to numerical refinement and checks on fresh CPU predictions. [Main study](../reports/g7_research.md) · [Paired results and error maps](../reports/g7_results/native/results.md) · [Numerical reference](../reports/g7_reference.md) · [Reproduction and inference](../research/g7_reproduction.md)

## Historical coarse-grid geometry study

On 35 porosity-matched Voronoi geometries, switching the fill-only FNO to fluid-core and tap-drop supervision lowered pressure RMSE by 11.2% and drop MAE by 30.5%. On 22 higher-porosity geometries from familiar families, adding signed distance with full-grid supervision lowered the same errors by 10.2% and 13.7%. The full study reports the reverse effects, high relative errors on weak flows and missed high-error cases. All results refer to the 40 × 32 discrete reference. [Research findings and failure maps](../reports/g6_generalization_study.md) · [Locked comparison tables](../reports/g6_study/results.md)

Restore the three registered bundles with `python scripts/g6_artifacts.py restore all` from the project root in the porousflow environment. Open **Geometry generalization** in the local Streamlit workbench to inspect the sealed pressure fields, taps and residuals or export a population. [Reproduction and retraining commands](../research/g6_reproduction.md) · [Independent clean-checkout replay](../reports/g6_clean_replay.json)

## Native external references and solver checks

The frozen 16-slice Adam pilot now has a separate, checksum-verified native FVM reference. The review records its source and convergence limits, the matched pressure-driven slit experiment, the original LBM obstacle retest and commands for restoring the data. [Sprint 5B research review](../reports/s5b_research_review.md)

## Sprint 4 registered inference

Use the existing `porousflow` environment from the project root. The registered workspace opens Smooth validation or the Adam development pilot, reads one of six frozen epoch-50 checkpoints, and shows encoded density, lattice density and lattice gauge pressure. Open **Registered geometries** in the sidebar. Select a parent or sort by error to inspect a geometry and export its batch. The three-member disagreement shown alongside a member is an uncalibrated diagnostic.

```powershell
conda activate porousflow
python scripts/s4_adam.py --fetch
python scripts/s4_infer.py --model data/metadata/s4_models/compact-42.json --data data/metadata/adam_pilot_dataset.json --device cpu --batch 4 --output artifacts/s4_demo --resume
python scripts/s4_exports.py artifacts/s4_jobs/exports --device cuda
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```

`--resume` checks the model, dataset, implementation and saved checksums. An interrupted export reuses complete row chunks. A completed export verifies its stored fields, Parquet and CSV. Use the same device, batch, limit and manifests for recovery. Each model manifest names the expected local checkpoint, upstream commit and SHA-256. On another machine, restore those checkpoints at their listed paths, clone the pinned upstream as described below and fetch the official data. Raw HDF5 and full model binaries are local artifacts. For historical model retraining, the manifest contains the full configuration, ordered rows and source revision.

The two new compact seeds share one training run. To recreate that run, use the following command on its recorded trainer revision (`aa76ad7`). For an interrupted training run, use the same checkout, inputs and arguments with `--resume artifacts/decoder-603fb06c56`. The training restore validates the revision before loading. A fresh training run creates another run ID. Register it with the new ID in a separate reproduction checkout.

```powershell
python scripts/decoder_trial.py --models C --rows 798 --epochs 50 --seeds 43 44 --batch 4 --modes 8 8 --lr 0.0025 --schedule thesis
```

From the Sprint 4 software revision, the following commands register the actual repeats, reproduce the official ensemble and read the Git-tracked result tables. Each ensemble invocation writes a new directory. Publishing uses `python scripts/s4_exports.py artifacts/s4_jobs/exports --publish-ensemble <ensemble-directory>` and protects existing portable measurements.

```powershell
python scripts/s4_register.py --compact-repeat decoder-603fb06c56
python scripts/s4_ensemble.py --device cuda
python scripts/s4_report.py
python scripts/s4_verify_results.py
python scripts/s4_ui_check.py
```

The report generator needs the committed tables and plotting dependencies. The verifier additionally checks hashes and fields against the original local outputs. The UI check exercises the registered archived pairs. [Sprint 4 summary](../reports/sprint4_summary.md) · [Inference contracts and recovery](../research/s4_inference_contract.md) · [Member and pilot tables](../reports/sprint4_results.md) · [Artifact index](../reports/sprint4_index.json) · [External source and license](../research/external_data_review.md) · [Solver bridge and recovery](../reports/s4_solver_bridge.md).

## Local engineering workbench

Activate the porousflow Conda environment in the repository root, then run:

```powershell
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```

Research lab reads committed validation metrics, model sizes and timing records. Flow field explorer computes a selected checkpoint's prediction for any official Smooth validation row. Reference and prediction share a color scale, and residuals use a symmetric scale. Batch inference accepts a local HDF5 path or an upload, with optional reference fields. Experiment management queries the local MLflow SQLite store for parameters, latest metrics, code revisions and checkpoint references.

The lab works from the portable reports. Field inference additionally requires the pinned upstream checkout and local checkpoint directories listed in the lab. The explorer also needs the released Smooth validation HDF5. Restore those artifacts or reproduce the historical runs before using a fresh checkout. The tracking database lives at `artifacts/tracking/runs.db`.

For a scripted batch, supply an HDF5 file with finite solid fill in [0,1] under `/input/fill`, shaped [N,1,320,256]. Optional `/output/p` must be the aligned Smooth-encoded field. Optional `/name` supplies row identifiers. The UI defaults to the final checkpoint, and the CLI example selects it explicitly.

```powershell
python scripts/predict_batch.py decoder-b3f03600e6/C-42 data/raw/smooth_validation_2D.h5 --checkpoint latest --device cuda --limit 8
python scripts/validate_physical.py --device cuda
```

Each successful batch publishes a fresh directory under `artifacts` with `predictions.h5`, `index.parquet` and `metadata.json`. The index includes per-sample encoded MAE, RMSE and relative L2 when references are available. The metadata identifies the source, code revision and checkpoint SHA-256. The model keeps the original encoded output. Lattice pressure and reciprocal-drop metrics are documented separately.

- [Physical meaning](../research/physical_semantics.md), [measured physical diagnostics](../reports/physical_validation.md), [external dataset review](../research/external_dataset_review.md)

- [Experiment results](../reports/experiment_summary.md) and [decoder protocol](../research/fno_decoder_protocol.md)

- [Dataset audit](../reports/dataset_audit.md) and [publisher checksums](../data/metadata/mendeley-v2.json)
- [Reference implementation review and M1 proposal](../research/reference_implementation_review.md)
- [Environment and run measurements](../reports/m0_environment.md) and [smoke result](../reports/smoke_result.json)

## Reproduce on Windows x64

Run in PowerShell from the repository root. The lock targets CPython 3.11 on Windows and references the official CUDA 12.8 wheel.

```powershell
conda env create -f environment.yml
conda activate porousflow
python -m pip install -r requirements-lock.txt
python -m pip check
git clone https://github.com/NuxNux7/Permeability-from-FNO ../upstream
git -C ../upstream checkout 96d63f67c333e46840f0c3b4f1bdfff2ab9b9085
python scripts/fetch_sandstone.py
python scripts/audit.py
python scripts/smoke.py ../upstream
```

On the audited machine the environment, upstream checkout and dataset already exist. The smoke runner creates a timestamped folder under `artifacts/` containing the checkpoint, geometry, target, prediction, absolute error, plot and run metadata. Each run uses smooth training row 0 and preserves stored resolution. The checkpoint includes optimizer state and the normalization bounds. The script loads the model state into a fresh instance and checks identical predictions. Raw data and run artifacts stay local.

## Reproduce the experiments

Use the pinned upstream checkout and the existing environment. The commands below preserve the official files. Each training invocation creates a fresh artifact folder and prints its path. Running the group split generator a second time verifies its membership against the committed manifest.

```powershell
python -m pytest -q tests
python scripts/decoder_trial.py
python scripts/profile_fno.py
python scripts/decoder_trial.py --models C --rows 798 --epochs 5
python scripts/decoder_trial.py --models U --rows 798 --epochs 5
python scripts/decoder_trial.py --models C --family rough --rows 513 --epochs 5 --seeds 42
python scripts/pod_trial.py
python scripts/group_split.py
python scripts/decoder_trial.py --models C --rows 698 --epochs 5 --split-manifest data/metadata/smooth_group_split.json
python scripts/decoder_trial.py --models C --rows 798 --epochs 50 --seeds 42 --batch 4 --modes 80 64 --lr 0.0025 --schedule thesis
python scripts/decoder_trial.py --models U --rows 798 --epochs 50 --seeds 42 --batch 4 --lr 0.0025 --schedule thesis
```

Run `python scripts/reliability.py RUN_FOLDER_NAME` on each completed two-seed FNO run to export per-row Parquet scores. Use `python scripts/record_run.py RUN_FOLDER_NAME` for retrospective MLflow/SQLite logging and an epoch metrics Parquet table. The tracking store lives in `artifacts/tracking`. The best checkpoint minimizes encoded weighted validation MSE; latest contains the last completed epoch. To resume, use the original revision and training arguments plus `--resume artifacts/RUN_FOLDER_NAME`. Epoch shuffles are deterministic functions of the seed and epoch. Each checkpoint is written to a temporary file before replacement.

For batched official validation inference, `python scripts/evaluate_models.py RUN_FOLDER_NAME/C-42` reloads the selected member's latest state, calculates field and inlet metrics, and writes per-sample results. It accepts multiple FNO, U-Net and POD members for same-device timing. `python scripts/acquisition.py` runs the offline labelled-pool acquisition experiment.

## Reproduce the historical Smooth seed and split comparisons

The official development set contains 100 Smooth rows. The group-holdout runs use three split draws (4401 to 4403). The official repeats use optimizer and shuffle seeds 42 to 44. From the repository root, use the porousflow environment and record the UUID directories printed for the two new decoder trials.

```powershell
python scripts/fetch_sandstone.py
python scripts/group_split.py --seed 4401
python scripts/group_split.py --seed 4402
python scripts/group_split.py --seed 4403
python scripts/decoder_trial.py --models C --rows 798 --epochs 50 --seeds 43 44 --batch 4 --modes 80 64 --lr 0.0025 --schedule thesis
python scripts/decoder_trial.py --models U --rows 798 --epochs 50 --seeds 43 44 --batch 4 --modes 80 64 --lr 0.0025 --schedule thesis
python scripts/validation_queue.py artifacts/sprint3-reproduction
```

The queue records completed runs in its `jobs.json`. Collection also uses the original seed-42 reference fits and the acquisition pool. The original collection invocation used `python scripts/collect_validation.py artifacts/sprint3-queue decoder-7ed829e334 decoder-3d725532e9`. For a new experiment, supply its queue and decoder run names. Run `python scripts/validation_tables.py` to rebuild the historical tables and `python scripts/verify_validation.py` in the original checkout to replay its local artifacts. [Findings](../reports/experiment_summary.md) · [Published run index](../reports/sprint3_index.json)
