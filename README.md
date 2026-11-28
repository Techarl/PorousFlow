# PorousFlow

PorousFlow learns a scalar encoded simulation field from porous geometry. Sprint 2 compares the approved 2D FNO, a U-Net and a train-only POD model on the published Sandstone data.

- [Experiment results](reports/experiment_summary.md), [milestone status](reports/progress.md) and [decoder protocol](research/fno_decoder_protocol.md)

- [Dataset audit](reports/dataset_audit.md) and [publisher checksums](data/metadata/mendeley-v2.json)
- [Reference implementation review and M1 proposal](research/reference_implementation_review.md)
- [Environment and run measurements](reports/m0_environment.md) and [smoke result](reports/smoke_result.json)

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
