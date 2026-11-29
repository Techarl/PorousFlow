# Published VGG19 and ResNet34 replay

The two published SavedModel directories were recovered from dataset version 2. Their ten files match Mendeley's per-file SHA-256 values. OpenVINO 2025.3.0 imported each directory directly and ran FP32 inference on one CPU thread. Both network signatures accept a float32 array with shape [N,128,128,1] and return one float per image. The VGG19 Keras metadata identifies 16 convolutions, five max pools, flattening and three dense layers ending in a linear scalar. There is no VGG input rescaling or output inverse-transform layer in this sequence. [Model file inventory](../../data/metadata/dual_b_author_files.json) · [Dataset](https://data.mendeley.com/datasets/576dvrrsdx/2) · [OpenVINO SavedModel reader](https://docs.openvino.ai/2025/openvino-workflow/model-preparation/convert-model-tensorflow.html)

The paper reports test-set MAPEs of 2.64% for VGG19 and 2.61% for ResNet34, and external-set MAPEs of 1.33% and 1.36% respectively. Its abstract documents a log transform. The publicly accessible publisher preview, the author's publication page and linked CFD repository, and the model archive did not establish the complete pixel-value preprocessing, scalar-output decoding, exact error denominator for those numbers, or authors' training row IDs. A model signature specifies tensor layout and dtype; the target coordinate still needs an external definition. [Paper](https://link.springer.com/article/10.1007/s11242-025-02239-4) · [Author's publication page](https://adama-wzr.github.io/publication/2025-10-10-PermCNN) · [Author's repository](https://github.com/adama-wzr/PixelBasedPermeability)

## What the released networks predicted

For each of 15 synthetic folders we took eight positive published Tier 2 training rows for calibration and twelve disjoint group-development rows for checking. Deterministic SHA-256 ordering selected rows within each folder and split. We kept the published networks frozen. On training rows only, 16 candidate input mappings varied gray versus thresholded input, transpose, pixel-value complement and numeric range (0–1 or 0–255). For each mapping we fit ordinary least squares log(K) = slope × network output + intercept. K is the number in the publisher's CSV. The smallest training mean absolute log error determined the mapping. This is an empirical calibration of the released target numbers. Per-folder SI and solver calibration are unknown.

| Frozen network | Calibrated on | Development rows | Input selected by train | Log-MAE | R² on log K | MAPE on K | R² on K |
|---|---:|---:|---|---:|---:|---:|---:|
| VGG19 | 120 | 180 | JPEG gray / 255 | 0.1282 | 0.9784 | 13.70% | 0.9715 |
| ResNet34 | 120 | 180 | JPEG gray ≥150, values 0 or 1 | 0.1584 | 0.9752 | 15.77% | 0.9825 |

Both selected mappings preserved the original JPEG row/column ordering and white-high polarity. The fitted VGG slope/intercept were 2.342354 and 0.279644. ResNet gave 2.435355 and 0.518198. The high log-scale correlation establishes a strong ordering signal on these synthetic rows. The authors' original training memberships are unknown. The predeclared screen required development MAPE on K ≤10% and log-scale R² ≥0.90 before scoring the paper's external panel. Both replays exceeded the MAPE threshold. This particular replay produced zero external predictions. Other models' external results are reported in the main Task B experiment. The simulated targets and the author's test split differ from this diagnostic; an exact paper reproduction remains open. [Frozen calibrations](calibration.json) · [Candidate fits](candidates.json) · [VGG19 per-row scores](VGG19_Perm_dev.csv) · [ResNet34 per-row scores](ResNet34_Perm_dev.csv)

## Reproduce on this Windows host

First restore the Task B raw files and build the audited row manifest and frozen geometry partition. Start in the independent worktree with the project's Python 3.11 environment. The dependency is isolated under the worktree. The original run shared cached Mendeley blocks with the completed data restore. It reserved 72,864,372 additional bytes across both ledgers, including the 40,637,044-byte Windows OpenVINO wheel.

```powershell
python scripts/dual_b_author_restore.py --source-root ../repo
$authorWheel = (Get-ChildItem artifacts/dual_b_author/*.whl).FullName
python -m pip install --no-index --no-deps --target artifacts/dual_b_author/lib $authorWheel
python scripts/dual_b_author_replay.py calibrate
```

The checked-in model inventory also permits a fresh checkout to restore the models without the earlier folder catalog. The replay verifies its source model bytes and all selected images before prediction. Model files and the pip wheel are reconstructible release artifacts and live in the ignored artifacts directory. [Restore script](../../scripts/dual_b_author_restore.py) · [Replay script](../../scripts/dual_b_author_replay.py) · [Calibration rows](calibration_rows.csv)
