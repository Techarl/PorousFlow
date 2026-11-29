# Reproduce the native pressure study

Use the repository root, the existing Windows `porousflow` Conda environment and the pinned upstream FNO at `../upstream` commit `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. NumPy arrays use x then y, a boolean true denotes solid and each inference takes an unbuffered 128 × 128 mask. The native buffer extends it to 160 × 128. Pressures are expressed in the fixed numerical fixture's units, with the mean downstream tap removed. [Environment](../reports/g6_environment.json) · [Data source and release](../reports/g7_geometry.md) · [Numerical protocol](../reports/g7_reference.md)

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
