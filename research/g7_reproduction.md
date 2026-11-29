# Reproduce the native pressure study

Use the repository root, the existing Windows `porousflow` Conda environment and the pinned upstream FNO at `../upstream` commit `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. NumPy arrays use x then y, a boolean true denotes solid and each inference takes an unbuffered 128 × 128 mask. The native buffer extends it to 160 × 128. Pressures are expressed in the fixed numerical fixture's units, with the mean downstream tap removed. [Environment](../reports/g6_environment.json) · [Data source and release](../reports/g7_geometry.md) · [Numerical protocol](../reports/g7_reference.md)

## Replay the published study

Keep the pinned upstream checkout beside the repo. Use the environment that produced the study. The combined command verifies archive members, reconstructs native geometries, restores fine-mesh fields and model weights, checks the original selection seal, regenerates statistical tables and figures, and independently verifies member metrics. The fitting and numerical solving stages take no part in this replay. The reported GPU predictions come from the signed release; fresh cross-device inference has its own precision audit.

```powershell
conda activate porousflow
python scripts/g7_replay.py --restore --recompute
python scripts/g7_infer.py --id adam-rspm1-00243 --recipe fill_mixed --device cpu --output artifacts/g7_demo/weak_response.npz
python scripts/g7_geometry_predict.py --mask artifacts/g7/geometry/native/adam-rspm1-00243.npy --output artifacts/g7_demo/geometry_baselines.npz
python -m pytest -q tests
```

The geometry-baseline command gives the five-feature regression’s linear-profile and rank-eight pressure fields at their shared predicted drop. It computes descriptors, including face-connected path clearance, directly from the unlabelled mask. It requires the frozen expanded baseline archive and geometry fit metadata. Both inference commands require a new output filename. For an external geometry supply `--mask my_native_solid.npy` in place of `--id ...`. Its Boolean array stores solid=True in x,y order. The NPZ includes the gauged pressure, member fields, hydraulics, masks and input/checkpoint identifiers. The geometry predictor uses only this mask. The archived comparison additionally joins reference pressure, outlet flow and the enrolled role. [Pressure and resistance results](../reports/g7_research.md) · [Training and model restoration](g7_model_replay.md)

## Restore archived observations

The geometry steps reconstruct 1,496 native candidates from the verified release JPEGs. The frozen allocation reuses enrolled prefixes and records all failures. Content-verified restore stops on a conflicting local artifact. To reproduce a clean checkout put the pinned upstream checkout beside it. The G6 release is needed for the historical regression and historical geometry sources. Run the following in the project root.

```powershell
conda activate porousflow
python scripts/g6_artifacts.py restore all
python scripts/g7_geometry_bundle.py restore
python scripts/g7_geometry.py
python scripts/g7_extend_geometry.py
python scripts/g7_expansion.py
python scripts/g7_split.py --activate 97 27 21 18 14 --challenge 8
python scripts/g7_geometry_audit.py
python scripts/g7_reference_bundle.py restore
python scripts/g7_baseline_bundle.py restore --tag initial
python scripts/g7_verify_reference.py --stage controls
python scripts/g7_verify_reference.py --stage fit
```

## Verify development-only evidence

The historical-model command loads the same published checkpoint on train and development. The native baseline command fits geometric predictors using the input masks and passed training labels, then scores training and development. Baseline weights, input identities and floors are recorded before native confirmation.

```powershell
python scripts/g7_historical_models.py
python scripts/g7_predict_baselines.py --tag initial
```

Use the numerical workers in a separate fresh checkout to measure solve costs or perturb a protocol. The published project includes the completed results and all retained failed attempts. These reproduce the initial fixed-geometry study and the numerical checks.

```powershell
python scripts/g7_reference_check.py
python scripts/g7_geometry_response.py
python scripts/g7_reference_queue.py labels data/metadata/g7_split.json --factor 2 --cap 360
```

A kernel comparison or an optimizer repeat requires actual compute and a separate output location. Reproducing the sealed study from releases uses CPU-only analysis; the reference and historical FNO use distinct boundary closures. [Sensitivity policy and registered continuation rule](g7_reference_sensitivity.md)


## Final training enrollment

The 32/65/97 assigned prefixes produced 26/58/90 qualified training geometries. The registered development rule activated 24 more independent groups. Of those, 21 passed. The 111-group balanced development score failed the next extension threshold. Use the immutable +24 split and the expanded baseline tag for final comparisons. The 76 optional within-group siblings were never activated.

```powershell
python scripts/g7_expansion.py --activate 24
python scripts/g7_reference_bundle.py restore --extension-stage 024
python scripts/g7_reference_bundle.py restore --mesh
python scripts/g7_baseline_bundle.py restore --tag expanded
python scripts/g7_baseline_curve.py --split data/metadata/g7_split_expanded_024.json
```

The original 40 × 32 G6 training harness is committed at `d8e3105`. The 3200-update diagnostic and the native stage have different fitting code signatures. The archive loader checks the raw checkpoint bytes; the training contract records the source and data digests of each actual run. [Model restoration, code revisions and training](g7_model_replay.md) · [Predeclared repeated learning curves](g7_curve_replication.md)

## Development and numerical checks

The nested training-size replication uses cached checkpoints from the released model bundle. The eight-case control uses its separate small terminal weights and verifies its existing release. To save an independent replay of the latter choose a new directory with `--output`. The geometry baseline's separate cost command measures the local machine and compares predicted core RMSE and tap drops with the sealed study. Runtime changes with the host and concurrent load.

```powershell
python scripts/g7_curve_replication.py --from-cache
python scripts/g7_interpolation.py evaluate --output artifacts/g7_demo/interpolation_replay
python scripts/g7_geometry_predict_check.py
```

For CUDA inference, the public neural CLI defaults to strict FP32 settings and records them in the NPZ. Using `--cuda-mode original` selects the original export's arithmetic. Exact reproduction of archived default-CUDA arrays also requires their original batch layout. The primary scientific tables score the original archived arrays. [Device modes and measured tolerances](../reports/g7_models/native/precision/report.md)
