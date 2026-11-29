# Reproduce the fixed-grid generalization study

Run commands from the Windows repository root using the porousflow Conda environment. The independent solver has its own pinned lbmpy/Pystencils environment. Model code uses the Permeability-from-FNO checkout at commit `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085` in the adjacent `../upstream` directory. The reports identify runtime versions, selection, individual weights and exact native input files. [Host and package inventory](../reports/g6_environment.json) · [Model and evaluation rules](g6_model_comparison.md) · [Data license and provenance](../reports/g6_geometry_pool.md)

## Replay a published result

The three release bundles contain the original selected public geometries and masks, native reference fields and traces, trained model states and evaluated predictions. The restore command checks bundle SHA-256 and retains any preexisting conflicting file. Run it in a fresh checkout to reconstruct the registered artifact paths. For older Smooth-only diagnostics, the two original HDF5 files can be recovered using the repository's historical acquisition script.

```powershell
conda activate porousflow
python scripts/g6_artifacts.py restore all
python scripts/g6_check_split.py
python scripts/g6_verify_study_inputs.py --stage all
python scripts/g6_verify_metrics.py
python scripts/g6_study_analysis.py
python scripts/g6_study_tables.py
python scripts/g6_export.py --model fno_fill_engineering --seed 42 --split test_family --out artifacts/g6-demo-export
python scripts/g6_verify_export.py
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```

In the workbench, **Geometry generalization** lists the sealed models, evaluation populations, pressure field, reference, residual and two fixed taps. Select **Prepare population fields** to export HDF5 and use the metrics download for the matching case table. The scalar predictor exposes its predicted drop and the reference field. The batch CLI requires a fresh output directory. `python scripts/g6_tracking.py` imports finished runs into the existing local MLflow experiment viewer. The detailed locked-test analysis uses these exact exported predictions; it does not trigger a training run.

## Repeat numerical labeling or fitting

Use a new checkout and output directories. For independent fresh labeling, restore only the geometry bundle, or re-download using the geometry audit commands. Restore the solver environment following the recorded Windows build instructions. Analytical controls A16/A32 and the earlier slit archive are already in Git. [Solver environment](../reports/s4_solver_bridge.md) · [Unified numerical protocol](../reports/g6_reference.md)

```powershell
python scripts/g6_artifacts.py restore geometry
python scripts/g6_reference_queue.py data/metadata/g6_reference_geometries.json feasibility
python scripts/g6_reference_check.py
python scripts/g6_reference_queue.py data/metadata/g6_split.json labels
python scripts/g6_reference_receipt.py
```

For a repeat fit using the exact published labels, restore **geometry** and **reference** into a fresh checkout. Start the training stage without the models bundle. The numerical work and synthetic split are then identical; timings are machine dependent. The model launcher waits for terminal train/development rows before fitting. The independent evaluator verifies the train/development contract, every final checkpoint and the selection receipt before opening held-out labels. The example grants the replay its own 12-hour wall deadline; cumulative GPU and CPU budget checks are enforced by their corresponding job runners.

```powershell
$deadline = [DateTimeOffset]::Now.AddHours(12).ToUnixTimeSeconds()
python scripts/g6_models_queue.py train --deadline $deadline
python scripts/g6_models_queue.py evaluate --deadline $deadline
python scripts/g6_models_modes.py
python scripts/g6_study_analysis.py
python -m pytest -q tests
```

The training contract uses only successful training and development rows. Whole completed work items can be reused after their content hashes are checked. A terminated per-geometry numerical attempt remains in the denominator. A selected model receives physical input scale and SDF from the geometry, and pressure scale from training only. Prediction of an additional prepared 40 × 32 mask is exposed by `g6_models.predict_masks(checkpoint, [solid_mask], device)`.

To reproduce the single-threaded CPU latency measurement on development cases, run `python scripts/g6_cpu_cost.py`. This measures seven warm per-geometry requests and three fresh processes on the first registered development case. It reads the existing same-case solver times. Restoring the study does not require repeating hardware timing.

## Historical Smooth development branch

```powershell
python scripts/fetch_sandstone.py
python scripts/g6_historical_readouts.py
python scripts/g6_smooth_pod.py
python scripts/g6_smooth_scalar.py
```

These analyses use Smooth's original file-wide inverse transform, stored-grid tap bounds and training rows. The prediction and projection results belong to that historical protocol. [Smooth pressure and drop study](../reports/g6_smooth_pressure_modes.md)
