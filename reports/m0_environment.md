# Windows environment and M0 run

Measured on 2026-11-28, Asia/Shanghai. The supplied C:\Temp working directory did not exist. The brief was found in C:\PorousFLow. The initially empty private repository was cloned to C:\PorousFLow\repo, and the pinned research source was cloned beside it.

| Component | Observation |
|---|---|
| OS / CPU | Windows 11 Pro 10.0.26300, Intel Core i7-12800H |
| RAM | 68,369,113,088 physical bytes reported by Win32_ComputerSystem |
| GPU | NVIDIA GeForce RTX 3070 Ti Laptop GPU, WDDM, 8,192 MiB reported by NVIDIA |
| Initial GPU snapshot | 414 MiB used, 0% utilization, 60 °C |
| Driver / driver CUDA ceiling | 596.47 / 13.2 |
| Local compiler | nvcc 12.4.99 |
| C: free at discovery | 94.92 GiB |
| Initial PATH | Python 3.12.4 and pip from the user Python312 installation, then WindowsApps python and Anaconda; Anaconda pip was second |
| Existing PyTorch | 2.3.1+cpu, CUDA unavailable |
| Conda | 24.5.0, C:\ProgramData\anaconda3; base plus ten named environments at discovery |
| New environment | C:\Users\10664\.conda\envs\porousflow, Python 3.11.18, SQLite 3.54.1 |
| New PyTorch | 2.11.0+cu128, bundled runtime 12.8, CUDA available |
| CUDA check | Finite 2048 x 2048 FP32 matrix product on cuda:0 after synchronization |

## Installation and recovery

Created with `conda create -n porousflow python=3.11 pip -y`. Consulted the [PyTorch selector](https://pytorch.org/get-started/locally/) and selected cu128. The initial `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128` download stalled and was interrupted. An offline uv lookup could not resolve the index, and an online retry started transferring another multi-GB wheel. We stopped that transfer and located an existing expanded CPython 3.11 Windows CUDA wheel in the uv archive cache.

Each cached file was hashed and size-checked against its wheel RECORD, then packed and installed with pip. A range read from the official 2.11.0+cu128 wheel independently confirmed that its RECORD was byte-identical (RECORD SHA-256 b5cfbfe235a8119a3a8385caf6894832eaf9f68af8743de2bd6f270eb358d8a1). The published wheel is 2,753,148,611 bytes, SHA-256 90ef0c2454e5296a9fb021ddd42252e4ce1abe2c0a4988a173ef90a6cded0bf5. The portable pip lock points directly to that published wheel. The local repack and transfer shards were removed after verification. [Official wheel index](https://download.pytorch.org/whl/cu128/torch/)

Dependencies were installed only into porousflow. NumPy 1.26.4 preserves the upstream major-version constraint. PyTorch requires setuptools below 82. The broader brief dependencies were resolved under these constraints after the CUDA check. Direct dependency resolution retried multiple network requests; a per-process HTTP proxy on port 8800 allowed resolution to finish. The high-level Conda YAML is the history export with its machine-specific prefix removed.

## Full stored-resolution smoke test

One smooth training geometry (ID 26, row 0), one FP32 update, seed 42. Input, target and prediction each had shape [1,1,320,256]. The side-by-side plot shows the obstacles in fill and corresponding interfaces in the target, with higher pressure at the inlet. At this stage the prediction has little pressure contrast. The reference review documents the single-channel projection and reduced mode count.

| Measurement | Result |
|---|---:|
| Parameters | 535,169 |
| Allocated / reserved after one 2048-square FP32 tensor | 16 / 16 MiB |
| PyTorch-visible total memory | 8,589,410,304 bytes |
| Peak allocated / reserved through one optimizer step | 152,563,712 / 218,103,808 bytes |
| Synchronized forward, loss, backward, clipping and update | 0.894 s |
| Weighted MSE on the single training sample before update | 0.2442504913 |
| Checkpoint size | 6,446,233 bytes |
| Max absolute prediction difference after model reload | 0 |

The runner checked finite loss, finite gradients for all trainable parameters and at least one nonzero gradient. The recorded peak excludes the post-step checkpoint comparison. CUDA allocator counters measure PyTorch allocations; the driver has additional memory costs. Timing is a single first step including startup costs. No OOM, numerical instability or resolution reduction occurred. No validation score was computed.

Machine-readable config, seed, split, code commit, timing, device and artifact folder are in [smoke_result.json](smoke_result.json). The local run contains `step.pt`, `fields.npz`, `fields.png` and `result.json`.

## Final environment verification

The full import check exposed a packaging incompatibility that pip check missed. PyArrow 26.0.1 raised `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`. Pinning PyArrow 20.0.0 preserved upstream NumPy compatibility. The repeated imports of NumPy, h5py, PyTorch, NeuralOperator, MLflow, Streamlit, SciPy, PyArrow, Polars, hdf5plugin, scikit-learn, Matplotlib, Seaborn, pandas, pytest, PyYAML and Pydantic succeeded, as did a PyArrow array conversion. Final pip check reported zero broken requirements.

The environment files totaled 5,695,289,352 logical bytes at the final probe. C: had 90,736,898,048 bytes free after removal of temporary verified transfer copies. Filesystem usage also includes shared caches and other processes. The pip lock includes setuptools and wheel; Conda supplies pip (26.2.2 in this installation).
