# PorousFlow

M0 verifies Windows CUDA, inventories the public dataset and exercises one genuine Sandstone training sample on the upstream 2D FNO. The baseline training milestone is pending.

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
