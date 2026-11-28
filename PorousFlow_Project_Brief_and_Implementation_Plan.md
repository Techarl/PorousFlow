# PorousFlow — Scientific ML Research & Engineering Platform
## Project brief, conversation decision log, and implementation plan

> **Working project name:** PorousFlow  
> **Codename wording in the request:** “Power Spark” (confirm/rename if this was intended to be the official name).  
> **Repository suggestion:** `porousflow`  
> **Status:** Approved to begin M0, M1, and the first part of M2.  
> **Primary developer environment:** Windows Native + Conda + PyTorch CUDA.  
> **Local hardware:** Intel 12th-gen Core i7, 64 GB RAM, NVIDIA RTX 3070 Ti Laptop GPU, 8 GB VRAM.  
> **Cloud strategy:** Local-first; use Colab or AutoDL only when experiments exceed local VRAM/time limits.

---

# 1. Executive Summary

PorousFlow is a research-oriented prototype for **geometry-aware scientific machine learning on porous-media flow data**. Its central research question is:

> Can neural operators learn pressure-field distributions from porous geometries, generalize to unseen structures, and provide useful uncertainty signals for simulation-efficient engineering workflows?

The project should combine two complementary goals:

1. **Scientific ML research**
   - Reproduce a published Fourier Neural Operator (FNO) baseline.
   - Compare FNO with a U-Net baseline and a reduced-order model (POD + MLP).
   - Investigate geometry-aware generalization, uncertainty estimation, and an offline Active Learning experiment.
   - Optionally explore physics-informed losses (PINO-style) only after the data, baseline, and physics formulation have been verified.

2. **Engineering workflow**
   - Reliable scientific-data ingestion and validation.
   - Reproducible training and evaluation.
   - MLflow experiment tracking and model artifacts.
   - SQLite for application metadata and Parquet for tabular experiment/inference outputs.
   - Batch inference and a Streamlit engineering explorer.

This is **not** a Donaldson internal project, does not use Donaldson proprietary data, and does not claim to reproduce Donaldson's actual filter models. It uses public porous-media research data to demonstrate transferable methods relevant to engineering simulation workflows.

## Success criteria

A useful first release should:
- Load and validate the selected public dataset.
- Reproduce a reference FNO result as closely as the available hardware and code permit.
- Save prediction fields and quantitative metrics.
- Compare at least FNO and U-Net under a clearly documented split.
- Track runs with MLflow.
- Produce a small Streamlit demo that visualizes geometry, reference pressure field, predicted pressure field, and error.
- Document limitations, especially the difference between random-sample interpolation and generalization to unseen geometries.

Do not optimize for the number of algorithms. Optimize for sound experimental design, reliable results, and a clear technical story.

---

# 2. Why This Project Is Relevant

Donaldson is an industrial filtration and filtration-technology company. Its engineering problems can involve fluid flow, porous media, pressure drop, particle transport, filter geometry, and product performance.

The interview research identified the following relevant public signals:

- Donaldson's public engineering capabilities discuss predictive simulation and filtration-related modeling.
- The role description emphasizes engineering modeling/simulation, data science, Python workflows, simulation data, deep learning/surrogate modeling, reduced-order modeling, and parameterized geometry.
- Adithya Gurumurthy's public research background includes CFD and particle/aerosol transport.
- Daryl Quam's public technical presentation describes increasing access to simulation through COMSOL APIs, Application Builder, and Model Manager, and another presentation concerns automation and scalable model processing.
- Hassan Tauqer's title is Senior Data Engineer – Data Integrations, suggesting data ingestion/integration is a relevant discussion area.

These are **publicly observable signals**, not proof of each interviewer's current project assignments or likely interview questions.

## How PorousFlow connects

| PorousFlow capability | Relevant engineering concept |
|---|---|
| Geometry-to-pressure-field learning | Simulation surrogate modeling |
| FNO / U-Net / POD | Scientific ML and reduced-order modeling |
| Geometry-held-out evaluation | Generalization to new designs |
| Uncertainty / OOD indicators | Model reliability and validation |
| Active Learning simulation loop | Selecting valuable future simulations |
| HDF5 ingestion and validation | Engineering data integration |
| MLflow + SQLite + Parquet | Reproducible experiment and data workflows |
| Streamlit explorer | Making modeling results accessible to engineers |

## Interview positioning

A concise, honest project description:

> I built a research prototype called PorousFlow, focused on geometry-aware surrogate modeling for porous-media flow. I used publicly available simulation-derived data to investigate how neural operators predict pressure fields from porous geometries, and how evaluation changes when entire geometries are held out rather than randomly splitting samples. I also built a reproducible workflow around the experiments, including data validation, MLflow tracking, batch inference, and an interactive visualization tool.

Do not claim:
- that the data is from Donaldson;
- that the project is a real CFD solver;
- that the project integrates COMSOL or ANSYS unless an actual integration is implemented and tested;
- that an offline Active Learning simulation has reduced real CFD runtime;
- that an uncertainty score is a calibrated confidence interval unless calibration has been demonstrated.

---

# 3. Research Question and Hypotheses

## Main research question

**Geometry-Aware Neural Operators for Porous Media Flow Prediction**

Can neural operators learn the mapping from porous geometry to pressure field, generalize to unseen geometries, and support reliable engineering exploration?

## Sub-questions

1. How does FNO compare with a U-Net baseline for pressure-field prediction?
2. How much does performance degrade when test geometries are genuinely unseen?
3. Can POD + MLP provide a useful lower-dimensional alternative?
4. Can ensemble disagreement or distance-based OOD indicators flag potentially unreliable predictions?
5. Can uncertainty-guided sample selection improve model performance more efficiently than random sample selection?
6. If the data and physical formulation support it, does a physics-informed loss improve physical consistency or generalization?

## Initial hypotheses (to test, not assume)

- H1: Random sample splits may overestimate generalization if related geometries or transformed variants appear in both train and test.
- H2: Geometry-held-out evaluation will be more challenging than random-sample evaluation.
- H3: FNO may provide a competitive operator-learning baseline for regular-grid geometry/pressure-field data.
- H4: POD + MLP may reduce output dimensionality and provide a useful speed/accuracy trade-off.
- H5: Ensemble disagreement and feature/geometry distance can provide useful warning signals, but must not be described as calibrated uncertainty without validation.
- H6: Active Learning may improve sample efficiency in an offline pool-based experiment; results must be compared against random and diversity sampling.

---

# 4. Dataset: Source, Scope, and Download Policy

## Primary candidate

**Collection of Porous Media Datasets for Permeability Prediction**  
Mendeley Data: https://data.mendeley.com/datasets/29m6gyhy2r/2  
Reference implementation: https://github.com/NuxNux7/Permeability-from-FNO

The associated thesis/repository describes predicting the pressure field from porous geometry and deriving permeability from the predicted field. It reports experiments on multiple porous-media datasets and discusses FNO variants, including factorized FNO. The repository README describes:
- a `permFNO` Python package for data I/O, transformations, models, and training;
- an `lbmpy` area for Lattice Boltzmann simulations;
- 2D and 3D simulation scripts.

The dataset collection is described as containing:
- shifted-sphere porous geometries (3D);
- digital-rock geometries (3D);
- sandstone geometries (2D).

**Important:** the total download size is not confirmed in this plan. Do not assume it is hundreds of GB, and do not download the complete collection blindly. The Mendeley landing page and repository must be inspected before downloading. Record actual file sizes after download.

## First-stage scope

Start with **the 2D Sandstone subset only**, if the archive contains the expected files and splits.

Reasons:
- 2D field models are more feasible on an 8 GB laptop GPU.
- It enables a first FNO and U-Net comparison.
- It avoids the extra complexity of 3D data and 3D FNO.
- It provides a practical starting point for data-pipeline and visualization work.

Do not download 3D subsets during M0/M1. Revisit them only after the 2D baseline is stable.

## Dataset audit requirements

Before training, create `reports/dataset_audit.md` and record:

- source URL, dataset version, access date, license;
- archive/file sizes;
- HDF5 file names and group/dataset keys;
- array shapes and dtypes;
- number of geometries and number of fields per geometry;
- geometry encoding and pressure-field encoding;
- missing values, NaNs, infinities, constant fields;
- train/validation/test split files and their semantics;
- whether rotations, flips, reversed-flow variants, or derived samples are related;
- normalization and boundary-condition conventions;
- whether permeability labels are supplied or must be derived.

Do not infer shapes or sample counts from an abstract or prior conversation. Verify the actual downloaded files.

## Split policy

1. First reproduce the author's provided split if available.
2. Record exactly how it is constructed.
3. Check for geometry identity and transformed-variant leakage.
4. Add a geometry-held-out split only if geometry identifiers/groupings can be reliably recovered.
5. Never randomly split transformed copies of the same original geometry across train and test.
6. Keep all split generation deterministic and versioned.

---

# 5. Literature and Open-Source References

The following references are starting points. Read the paper/repository documentation and record the exact method and data assumptions before adapting code.

## Core neural-operator research

### Fourier Neural Operator (FNO)
- Paper: https://arxiv.org/abs/2010.08895
- NeuralOperator library: https://github.com/neuraloperator/neuraloperator
- User guide: https://github.com/neuraloperator/neuraloperator/tree/main/doc

Use for:
- learning mappings between function spaces;
- regular-grid PDE surrogate modeling;
- FNO implementation and training utilities.

### Permeability-from-FNO
- GitHub: https://github.com/NuxNux7/Permeability-from-FNO
- Dataset: https://data.mendeley.com/datasets/29m6gyhy2r/2

Use for:
- understanding the exact dataset representation;
- reproducing the author's preprocessing and FNO baseline;
- examining the thesis and training implementation;
- understanding how permeability is derived from predicted pressure fields.

**Do not blindly copy old dependency pins.** Inspect the repository's environment and adapt it to a clean, isolated environment. Keep a record of deviations from the author's setup.

### DeepONet
- Paper: https://www.nature.com/articles/s42256-021-00302-5
- Official-style reference implementation to inspect: https://github.com/lululxvi/deeponet

Use as a conceptual comparison for operator learning. It is not required in the first release.

### Geo-FNO
- Paper: https://jmlr.org/papers/v24/22-1133.html

Use as a future research direction for irregular or varying geometries. Do not implement before a reliable regular-grid FNO baseline exists.

## Physics-informed ML

### NVIDIA PhysicsNeMo
- GitHub: https://github.com/NVIDIA/physicsnemo
- Examples: https://docs.nvidia.com/physicsnemo/latest/physicsnemo/examples/README.html
- Examples catalog: https://docs.nvidia.com/physicsnemo/latest/examples_catalog.html

The public examples include:
- 2D Darcy Flow using FNO;
- Darcy Flow with data and physics losses;
- DeepONet-style Darcy flow;
- PINO-style Darcy flow;
- MeshGraphNet examples;
- active-learning examples.

Use PhysicsNeMo as a reference implementation and learning resource. Do not make it a mandatory dependency for the first version. It may have a heavier environment footprint than a small PyTorch implementation.

### Physics-informed loss concept

A generic combined objective may look like:

`L = lambda_data * L_data + lambda_physics * L_physics + lambda_boundary * L_boundary`

Only implement this after the governing equations, nondimensionalization, boundary conditions, permeability representation, and grid conventions are understood. A physically incorrect residual is worse than no physics loss.

For a simple Darcy-flow formulation, a possible starting point is:

`u = -(K / mu) * grad(p)`

`div(u) = 0`

This is not automatically the exact equation implemented by the dataset's LBM simulations. Verify the data's physical assumptions before using it as a training constraint.

## Reduced-order modeling

Explore Proper Orthogonal Decomposition (POD) / SVD:
- Build a matrix of flattened pressure fields.
- Fit a basis using training data only.
- Retain a chosen number of modes based on explained energy.
- Train an MLP to predict POD coefficients from geometry/features.
- Reconstruct the pressure field and compare error, speed, and storage.

Never fit the POD basis using held-out test fields.

## Active Learning

Start with pool-based offline Active Learning:
- Random sampling baseline;
- uncertainty sampling (e.g. ensemble disagreement);
- diversity sampling (e.g. distance in geometry/latent feature space).

At each round, select additional samples from a labeled pool and retrain. This simulates expensive simulation queries using already available labels. Clearly state that it is an offline proxy, not an actual reduction in CFD solver runtime.

---

# 6. Model Plan

## Required first-stage models

### Model A — FNO
- Reproduce the reference implementation as closely as feasible.
- Keep input/output tensor shapes explicit.
- Save normalization parameters.
- Save checkpoints and prediction fields.
- Use mixed precision only after verifying numerical stability.

### Model B — U-Net
- Use as a spatial field-prediction baseline.
- Ensure the same train/validation/test split and data normalization as FNO.
- Compare parameter count and inference time where practical.

### Model C — POD + MLP
- Use training-only POD/SVD basis.
- Predict low-dimensional coefficients.
- Reconstruct pressure field.
- Compare accuracy, inference speed, and model size.

## Optional extensions (after required models)

### PINO / physics-informed FNO
Only after verifying:
- governing equations;
- boundary conditions;
- geometry mask;
- physical units and normalization;
- finite-difference/gradient implementation;
- residual scaling.

### FNO variants
Consider factorized FNO (FFNO) if the reference repository supports it and baseline reproduction is stable.

### DeepONet / Geo-FNO / MeshGraphNet
Research extensions only. They should not delay the first complete release.

---

# 7. Evaluation Protocol

## Metrics

For field prediction, report at least:

- MAE;
- RMSE;
- relative L2 error;
- optionally relative L1 error;
- permeability error if permeability is available and the derivation is validated.

Use consistent masks if solid and pore regions are encoded separately. State whether metrics are computed over all pixels or only fluid/pore cells.

## Visual diagnostics

Save:
- input geometry;
- ground-truth pressure field;
- predicted pressure field;
- absolute error field;
- residual histogram;
- per-sample metrics.

Use fixed color scales for comparable plots.

## Generalization experiments

Compare:
1. author's official split;
2. random split (only as a diagnostic if useful);
3. geometry-held-out split (only when geometry groups can be defined correctly).

Report the split protocol alongside every metric. Never compare scores from different split protocols as if they were equivalent.

## Reliability experiments

Initial lightweight OOD indicators:
- input feature range checks;
- nearest-neighbor distance in a standardized feature representation;
- ensemble disagreement.

These are warning indicators, not guaranteed uncertainty estimates. Evaluate whether high warning scores correlate with larger prediction errors.

---

# 8. Engineering Architecture

## Data and artifact layout

- Raw scientific data: HDF5, immutable.
- Processed tensors/arrays: `.npy`, `.npz`, or HDF5 as appropriate.
- Tabular metadata and batch predictions: Parquet.
- Application metadata and task state: SQLite.
- Model checkpoints: PyTorch `.pt` / `.pth` or `safetensors` if supported by the chosen implementation.
- Experiment tracking: MLflow.
- UI: Streamlit.

Do not store large pressure-field arrays in SQLite. SQLite should store metadata and references to files/artifacts.

## Proposed repository structure

```text
porousflow/
├── AGENTS.md
├── README.md
├── environment.yml
├── requirements.txt
├── configs/
│   ├── data.yaml
│   ├── fno.yaml
│   ├── unet.yaml
│   └── training.yaml
├── data/
│   ├── raw/                 # ignored by Git
│   ├── processed/           # ignored by Git
│   └── metadata/
├── src/
│   └── porousflow/
│       ├── data/
│       │   ├── loader.py
│       │   ├── audit.py
│       │   ├── validation.py
│       │   └── preprocessing.py
│       ├── models/
│       │   ├── fno.py
│       │   ├── unet.py
│       │   └── pod_mlp.py
│       ├── training/
│       │   ├── trainer.py
│       │   ├── losses.py
│       │   └── evaluator.py
│       ├── uncertainty/
│       ├── active_learning/
│       ├── inference/
│       ├── tracking/
│       └── storage/
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 1_Research_Lab.py
│       ├── 2_Flow_Field_Explorer.py
│       ├── 3_Reliability.py
│       └── 4_Experiment_Management.py
├── experiments/
├── checkpoints/             # ignored by Git
├── mlruns/                  # ignored by Git
├── reports/
│   ├── dataset_audit.md
│   └── experiment_results/
├── research/
│   ├── literature_review.md
│   └── experiment_hypotheses.md
└── tests/
```

## Workflow

1. `audit-data`: inspect source data and write audit report.
2. `prepare-data`: validate and create reproducible processed data.
3. `train`: run configured model and log MLflow run.
4. `evaluate`: calculate metrics and save plots/artifacts.
5. `predict-batch`: run batch inference and write Parquet outputs.
6. `app`: load a selected model/run and visualize results.

Keep training logic out of Streamlit. Streamlit should call reusable inference/evaluation functions, not duplicate training code.

---

# 9. Windows Native + Conda Environment

## Hardware facts currently known

- Windows Native environment has CUDA Toolkit `nvcc` 12.4.
- The currently invoked Python environment reports `torch 2.3.1+cpu`.
- `torch.cuda.is_available()` is `False`.
- `torch.version.cuda` is `None`.

Interpretation:
- CUDA Toolkit is installed and `nvcc` is on PATH.
- The active Python environment has a CPU-only PyTorch build.
- This does **not** prove the NVIDIA driver is broken.
- Do not reinstall the GPU driver or CUDA Toolkit without evidence.
- Install a CUDA-enabled PyTorch build into a new isolated Conda environment.

## M0.1 — Environment audit (run in PowerShell)

```powershell
nvidia-smi
nvcc --version
where.exe python
where.exe pip
conda --version
conda info --envs
python --version
python -m pip show torch
Get-PSDrive -PSProvider FileSystem
```

Record:
- NVIDIA driver version;
- GPU name and reported VRAM;
- driver-supported CUDA version shown by `nvidia-smi`;
- Toolkit version shown by `nvcc`;
- Conda installation path;
- Python executable currently being used;
- available free disk space.

Do not confuse:
- CUDA Toolkit version (`nvcc --version`);
- driver-supported CUDA compatibility (`nvidia-smi`);
- CUDA runtime bundled with the PyTorch wheel (`torch.version.cuda`).

## M0.2 — Create a dedicated Conda environment

Use Anaconda Prompt or PowerShell where Conda is initialized:

```powershell
conda create -n porousflow python=3.11 -y
conda activate porousflow

python --version
where.exe python
```

Do not install the project into the existing global/base Python environment.

## M0.3 — Install CUDA-enabled PyTorch

Use the official PyTorch installation selector:
https://pytorch.org/get-started/locally/

Choose:
- OS: Windows
- Package: Pip
- Language: Python
- Compute Platform: a CUDA build supported by the installed NVIDIA driver

Copy the exact generated command into the activated `porousflow` environment.

Do not select a wheel solely because local `nvcc` says CUDA 12.4. For prebuilt PyTorch wheels, the wheel bundles its CUDA runtime; the NVIDIA driver must be sufficiently recent. A local CUDA Toolkit is mainly needed for compiling custom CUDA extensions.

After installation, verify:

```powershell
python -c "import torch; print('torch=', torch.__version__); print('torch CUDA runtime=', torch.version.cuda); print('CUDA available=', torch.cuda.is_available()); print('GPU=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

Then run a real GPU operation:

```powershell
python -c "import torch; x=torch.randn(2048,2048,device='cuda'); y=x@x; torch.cuda.synchronize(); print(y.shape, y.device)"
```

Acceptance criteria:
- `torch.cuda.is_available()` is `True`;
- the device name is the RTX 3070 Ti Laptop GPU;
- matrix multiplication completes on `cuda:0`.

If it fails, capture the full error and inspect `nvidia-smi` before changing drivers or CUDA installations.

## M0.4 — Install project dependencies

After the CUDA-enabled PyTorch installation is verified:

```powershell
python -m pip install numpy scipy pandas polars
python -m pip install h5py hdf5plugin pyarrow
python -m pip install scikit-learn matplotlib seaborn
python -m pip install mlflow streamlit pyyaml pydantic
python -m pip install pytest ruff mypy
python -m pip install neuraloperator
```

Notes:
- Check the current NeuralOperator installation instructions and version compatibility before pinning it.
- If `neuraloperator` pulls incompatible dependencies, isolate that issue rather than randomly upgrading the whole environment.
- Do not install NVIDIA PhysicsNeMo into the primary environment until a specific example is selected and its requirements are understood.
- `sqlite3` is included with standard Python builds; verify with `python -c "import sqlite3; print(sqlite3.sqlite_version)"`.

## M0.5 — Save the environment

After a successful installation:

```powershell
conda env export --from-history > environment.yml
python -m pip freeze > requirements-lock.txt
```

The `environment.yml` is the high-level environment definition. `requirements-lock.txt` captures the pip-resolved package versions. Review both before committing.

## M0.6 — GPU memory baseline

Run a small script that records:
- total VRAM;
- allocated/reserved VRAM after a representative tensor;
- peak allocated VRAM during a small forward/backward pass;
- PyTorch and CUDA runtime versions.

Use `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`.

---

# 10. Local GPU Strategy and Cloud Escalation

## Local hardware

RTX 3070 Ti Laptop GPU, 8 GB VRAM; 64 GB system RAM; 12th-generation Intel Core i7.

Start locally. Do not rent a GPU before measuring the actual workload.

## Initial training strategy

1. Inspect data shape and storage first.
2. Start with small batch sizes (e.g. 1–2 for high-resolution field models).
3. Start with a reduced spatial resolution only as a diagnostic; record the downsampling method and do not confuse it with the original benchmark.
4. Use mixed precision only after checking numerical stability and supported dtype.
5. Monitor peak GPU memory and epoch time.
6. Avoid loading the entire dataset onto the GPU.
7. Use DataLoader workers conservatively on Windows; start with `num_workers=0`, then benchmark.
8. Save checkpoints and run metadata frequently.

The earlier suggested FNO settings (e.g. modes 12, width 32, four layers, batch size 1–2) are only starting hypotheses. Tune based on the actual tensor shapes and measured memory.

## Cloud escalation

Use Google Colab first if:
- the local GPU runs out of memory;
- a longer experiment is needed;
- a one-off comparison needs more compute.

Use AutoDL if:
- a specific GPU/VRAM size is needed;
- longer, reproducible Linux training is needed;
- Colab session limits become inconvenient.

Before renting:
- estimate dataset transfer and disk requirements;
- confirm GPU model and VRAM;
- confirm persistent storage pricing;
- verify the PyTorch/CUDA environment;
- upload only the required 2D subset and code.

Do not assume a 24 GB GPU is automatically required. Measure first.

---

# 11. Milestones and Acceptance Criteria

## M0 — Environment and Dataset Audit

**Tasks**
- Create Conda environment.
- Install and verify CUDA-enabled PyTorch.
- Inspect disk space.
- Inspect dataset archive and exact file sizes.
- Download only 2D Sandstone if available separately or extractable without downloading unnecessary subsets.
- Inspect HDF5 keys, shapes, dtypes, labels, and split metadata.
- Create `reports/dataset_audit.md`.

**Acceptance**
- GPU matrix multiplication succeeds.
- Dataset file inventory is documented.
- No assumptions about data shape or split remain unverified.
- Raw data is excluded from Git.

## M1 — Reproduce FNO Baseline

**Tasks**
- Read the thesis and repository README.
- Inspect the reference preprocessing, split, normalization, model, loss, and optimizer.
- Implement the minimum loader required for the 2D subset.
- Run a small smoke test.
- Reproduce the reference FNO training path as closely as feasible.
- Save checkpoints and prediction fields.
- Calculate MAE, RMSE, and relative L2 error.
- Visualize geometry, ground truth, prediction, and absolute error.

**Acceptance**
- Training runs end-to-end.
- Metrics and artifacts are saved.
- Reproduction deviations are documented.
- No claim of exact reproduction unless protocol and metrics support it.

## M2 — First Scientific Experiments

**Required**
1. U-Net baseline under the same split.
2. FNO versus U-Net comparison.
3. POD + MLP prototype if time permits.
4. Geometry-held-out evaluation, only if valid geometry group IDs can be established.
5. Residual visualization and error analysis.

**Optional**
- Ensemble disagreement.
- OOD distance/range checks.
- Offline Active Learning with random, uncertainty, and diversity selection.
- PINO/physics-informed loss after validating the PDE and boundary conditions.

**Acceptance**
- Each experiment has a config, seed, split ID, code commit, metrics, and saved artifacts.
- Comparisons use consistent data and evaluation masks.
- Limitations are written down.

## M3 — Engineering Platform

Start after M0/M1 and initial M2 results are stable:
- MLflow tracking;
- SQLite metadata;
- Parquet batch predictions;
- model/version references;
- Streamlit pages;
- batch inference interface;
- tests and README.

---

# 12. Suggested Initial Configurations

These are starting points, not validated optimal hyperparameters.

## FNO smoke-test config

```yaml
model:
  name: fno2d
  modes: 8
  width: 16
  layers: 4

training:
  batch_size: 1
  epochs: 2
  learning_rate: 0.001
  seed: 42
  precision: fp32
```

After the smoke test succeeds, benchmark:
- modes 8 / 12 / 16;
- width 16 / 32;
- batch size 1 / 2;
- FP32 versus AMP;
- input resolution and peak VRAM.

Do not run a 100-epoch experiment before verifying the data loader, shapes, loss, checkpointing, and evaluation.

---

# 13. Initial Agent Instructions (`AGENTS.md`)

The coding agent should follow these rules:

1. Work in the dedicated `porousflow` repository and Conda environment.
2. Never modify raw source data.
3. Never download the full dataset before checking archive size and subset layout.
4. First inspect the reference repository and thesis; do not assume undocumented tensor shapes.
5. Preserve the official split for baseline reproduction.
6. Any new split must be deterministic, documented, and checked for geometry/augmentation leakage.
7. Fit normalizers, POD bases, and learned preprocessing on training data only.
8. Do not silently change target normalization or metric definitions.
9. Every experiment must log config, seed, split ID, code commit, metrics, and artifacts.
10. Save actual prediction arrays and plots, not only scalar metrics.
11. Add tests for data shapes, masks, normalization, split disjointness, and model forward pass.
12. Keep training code separate from Streamlit.
13. Do not add heavy dependencies without a clear reason.
14. Do not claim COMSOL/ANSYS integration unless implemented and tested.
15. Do not claim calibrated uncertainty unless calibration is evaluated.
16. Do not claim real CFD cost savings from an offline Active Learning experiment.
17. Report OOM and numerical-instability issues; do not hide them by silently reducing resolution.
18. Prefer small smoke tests before expensive runs.
19. Keep the README accurate about what is implemented versus planned.
20. Ask before deleting data, checkpoints, or experiment artifacts.

---

# 14. First Coding-Agent Task: Start M0

The first agent task should be limited to environment and dataset audit. Do not begin the full dashboard or optional research models.

## Task 1 — Repository and environment audit

- Inspect the current Windows machine from the terminal.
- Run `nvidia-smi`, `nvcc --version`, `where python`, `where pip`, `conda info --envs`, `python --version`, `python -m pip show torch`, and disk-space checks.
- Do not change global Python or base Conda.
- Create the `porousflow` Conda environment with Python 3.11.
- Use the official PyTorch selector to install the compatible CUDA-enabled wheel.
- Verify a real CUDA tensor operation.
- Save the environment definition.

## Task 2 — Dataset audit

- Inspect the Mendeley landing page and reference GitHub repository.
- Determine whether Sandstone can be downloaded separately or extracted from a larger archive.
- Report exact archive size before downloading.
- If download size is manageable and disk space allows, download only the required subset.
- Inspect HDF5 keys, shapes, dtypes, metadata, and split files.
- Create `reports/dataset_audit.md`.
- Do not start training until the audit is complete.

## Task 3 — Reference implementation review

- Read the reference repository README, thesis, data loader, model, training loop, and evaluation.
- Write `research/reference_implementation_review.md`.
- Identify the minimum dependencies and code required for a faithful baseline.
- Propose an implementation plan; do not rewrite the entire reference implementation before understanding it.

## Task 4 — FNO smoke test

Only after the dataset audit:
- implement/load a single small batch;
- verify geometry and pressure-field alignment;
- run one forward pass;
- run one backward pass;
- verify loss is finite;
- save and reload a checkpoint;
- report peak VRAM.

**Stop after M0 and the FNO smoke test.** Summarize results and propose the next M1 implementation tasks.

---

# 15. Conversation Decision Log

This section consolidates the decisions and reasoning from the project discussion. It is a structured record, not a verbatim transcript.

## Decision 1 — The role and interview context

The project was created to prepare for Donaldson's Graduate Intern – Modeling and Data Science interview.

Confirmed interview schedule from the user's invitation:
- Technical panel: 45 minutes with Hassan Tauqer (Senior Data Engineer – Data Integrations), Adithya Gurumurthy (Data/Modeling Scientist Sr), and Rohit Yadav (Data/Modeling Scientist Sr).
- Hiring manager: 30 minutes with Daryl Quam (Senior Manager Data/Modeling Science).

The interviewers' titles and public technical materials suggested a useful intersection:
- data integration and engineering workflows;
- CFD and scientific modeling;
- ML evaluation and model reliability;
- simulation automation and scalable model processing.

These are preparation hypotheses, not confirmed interview agendas.

## Decision 2 — Panel interview format

The user reasoned that a three-person panel may be more conversational than a single-person coding interview. The working expectation became:
- technical discussion;
- project deep dives;
- open-ended engineering case questions;
- fundamentals and follow-up questions;
- possible lightweight coding/SQL, but no evidence that traditional LeetCode is required.

This remains an inference. Prepare for basic Python/data questions rather than assuming there will be no coding.

## Decision 3 — Understand the domain before building

The project discussion clarified:
- Donaldson works in industrial filtration.
- Filters involve airflow/fluid flow, porous media, pressure drop, filtration efficiency, particle transport, and geometry.
- CFD (Computational Fluid Dynamics) numerically simulates fluid behavior.
- Surrogate models approximate expensive simulations.
- FNO maps input functions/fields to output functions/fields.
- ROM reduces high-dimensional physical fields to a lower-dimensional representation.
- Active Learning selects the most valuable new simulation samples.

## Decision 4 — Reject the original synthetic FilterFlow as the main project

The first idea used a simplified Darcy–Forchheimer equation to generate dummy data, then trained basic regressors and displayed results in Streamlit.

The user correctly identified the limitation: a model trained on labels generated by a known formula may mostly learn that formula and provide limited scientific value.

The original end-to-end workflow idea remains useful, but synthetic data should not be the main scientific evidence.

## Decision 5 — Choose real porous-media simulation data

The project direction shifted to public CFD/LBM-derived porous-media data and the `Permeability-from-FNO` reference implementation.

The first-stage subset should be 2D Sandstone if the files and data splits support it. Avoid downloading 3D data until the 2D baseline works.

The actual archive size must be verified before downloading. Earlier discussion did not establish a verified total size.

## Decision 6 — Advanced Scientific ML, not only Random Forest

The user wants a research-oriented project using published papers and open-source implementations.

Planned model hierarchy:
- required: FNO and U-Net;
- useful extension: POD + MLP;
- optional: physics-informed FNO/PINO;
- later research: DeepONet, Geo-FNO, MeshGraphNet.

The key is to compare models under the same data and split protocol, not to add model names for appearance.

## Decision 7 — Geometry generalization is a central experiment

Random sample splitting can be misleading when similar or transformed geometries appear in both training and test sets.

The project should:
- reproduce the authors' official split first;
- inspect how geometry variants and transformations are grouped;
- add a geometry-held-out evaluation only when groups can be defined correctly;
- avoid leakage from rotations, flips, or derived versions of the same geometry.

## Decision 8 — Reliability and Active Learning

The project should investigate:
- ensemble disagreement;
- nearest-neighbor or feature-distance OOD indicators;
- error versus uncertainty;
- random versus uncertainty-guided versus diversity-guided sample selection.

The Active Learning experiment is offline and uses an existing labeled pool to simulate querying an expensive solver. It must not be described as an actual reduction in CFD runtime.

## Decision 9 — Engineering platform

The desired stack:
- PyTorch for models;
- NeuralOperator for FNO components if compatible;
- h5py for HDF5;
- NumPy / Pandas / Polars for processing;
- MLflow for experiment tracking and model artifacts;
- SQLite for app metadata;
- Parquet for tabular outputs;
- Streamlit for the interactive explorer;
- Pytest for tests.

Large pressure fields belong in HDF5/NumPy/Parquet-compatible artifact files, not SQLite.

## Decision 10 — Hardware and environment

The user has:
- Windows Native;
- Anaconda/Conda installed;
- CUDA Toolkit 12.4 (`nvcc` works);
- current active Python reports `torch 2.3.1+cpu`;
- current PyTorch reports CUDA unavailable;
- laptop RTX 3070 Ti with 8 GB VRAM;
- 64 GB system RAM;
- 12th-generation Intel Core i7;
- access to Colab membership and willingness to rent AutoDL GPU if needed.

The current PyTorch environment is CPU-only. This does not prove the driver is broken. Create a separate Conda environment and install a CUDA-enabled PyTorch wheel compatible with the NVIDIA driver.

The user prefers Windows Native for the graphical workflow, proxy/network stability, and convenience with desktop coding tools. WSL2 remains an optional later environment, not the initial requirement.

## Decision 11 — Coding-agent workflow

The user plans to use coding agents (Codex and another coding model) to implement quickly.

Suggested division:
- one agent implements and tests;
- the reasoning/review assistant handles research design, experiment logic, review, and interpretation;
- Git is the source of truth;
- both agents follow `AGENTS.md`;
- do not allow concurrent uncoordinated edits to the same files.

---

# 16. What Is Explicitly Out of Scope for M0/M1

Do not spend time on these before the first FNO baseline:
- 3D FNO;
- full COMSOL or ANSYS integration;
- a production cloud deployment;
- Kubernetes;
- a large FastAPI backend;
- a complex front-end;
- full PINO research;
- implementing every operator architecture;
- downloading every dataset subset;
- claiming engineering validation on real Donaldson filter data.

The first objective is a trustworthy 2D research baseline and a documented data pipeline.

---

# 17. Immediate Next Actions

1. Create the repository.
2. Run the Windows environment audit.
3. Create Conda environment `porousflow` with Python 3.11.
4. Install CUDA-enabled PyTorch using the official selector.
5. Verify CUDA with a real tensor operation.
6. Inspect the Mendeley dataset and exact archive sizes.
7. Download only the 2D Sandstone subset if feasible.
8. Complete `dataset_audit.md`.
9. Review the reference FNO implementation.
10. Run one-batch forward/backward/checkpoint smoke test.

After those steps, review the actual dataset structure and local VRAM measurements before committing to training hyperparameters.

---

# 18. Primary Reference Links

## Dataset and reference implementation
- Mendeley Data: https://data.mendeley.com/datasets/29m6gyhy2r/2
- Permeability-from-FNO: https://github.com/NuxNux7/Permeability-from-FNO

## Scientific ML papers and libraries
- Fourier Neural Operator paper: https://arxiv.org/abs/2010.08895
- NeuralOperator GitHub: https://github.com/neuraloperator/neuraloperator
- DeepONet paper: https://www.nature.com/articles/s42256-021-00302-5
- Geo-FNO paper: https://jmlr.org/papers/v24/22-1133.html

## Physics-informed and engineering ML
- NVIDIA PhysicsNeMo: https://github.com/NVIDIA/physicsnemo
- PhysicsNeMo examples: https://docs.nvidia.com/physicsnemo/latest/physicsnemo/examples/README.html
- PhysicsNeMo examples catalog: https://docs.nvidia.com/physicsnemo/latest/examples_catalog.html

## Environment and tooling
- PyTorch installation selector: https://pytorch.org/get-started/locally/
- MLflow documentation: https://mlflow.org/docs/latest/
- Streamlit documentation: https://docs.streamlit.io/
- Conda documentation: https://docs.conda.io/

---

**End of project brief.**
