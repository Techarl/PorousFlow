# Restore and audit a registered run

The registered runner consumes the model manifest, the dataset manifest and an explicit results directory. Repository-relative paths **inside the manifests** resolve from the installed checkout, including when PowerShell starts outside it. Restore the named checkpoint and its SHA-256 under the recorded path. The fixed upstream checkout in the sibling directory must match the recorded revision. The registered loader constructs the model from the manifest and checkpoint. Commit provenance, the original training config and the source split hash are retained in the manifest.

This labeled CPU run and its completed-run verification were exercised from the Windows user temporary directory. The run uses the four first official Smooth validation rows and the final compact seed-42 checkpoint. The output directory should be unique to the chosen manifest, budget and device.

```powershell
conda activate porousflow
$repo = 'C:\PorousFLow\repo'
Set-Location $env:TEMP
python "$repo/scripts/s4_infer.py" --model "$repo/data/metadata/s4_models/compact-42.json" --data "$repo/data/metadata/s4_smooth.json" --output "$repo/artifacts/s4_jobs/restore_from_temp" --device cpu --batch 4 --limit 4 --resume
```

The measured invocation spent 1.263 seconds including loading, verifying the dataset and checkpoint, computing metrics, writing the fields and rows, assembling the result and hashing files. The internal timer ends immediately before the summary write and directory rename. It excludes Python interpreter startup. The initial attempt to use C:\Temp could not start because that directory did not exist. The actual `$env:TEMP` invocation completed, and the second verified the published file hashes. [Output signature, timings and four row metrics](../reports/runs/s4_labeled_export_qa.json)

**Files.** `predictions.h5` contains raw source-encoded predictions at /prediction with shape [N,1,320,256]. HDF5 attributes identify the model, checkpoint hash, data, source transform and source bounds. `index.parquet` and `index.csv` include row identifiers, model readouts, domain/material tap support, per-row clipping fractions and status. A linked external row manifest supplies parent, material and original sample identifiers. `summary.json` records configuration, per-file digests, E2E and model/transfer timings, and error aggregates with valid denominators. Per-row RMSE averaged over rows and RMSE pooled over pixels have different names. `s4_infer.output_summary(folder)` reconstructs aggregate errors directly from the Parquet table. Keep the results directory and JSON together.

**Recovery.** A sibling .partial directory checkpoints each completed batch with an atomic per-batch file and SHA-256. Rerun with the same model, data, batch, limit, output and device plus `--resume`. A compatible partial run reuses verified chunks and recomputes incomplete ones. A published run verifies its signature and HDF5/Parquet/CSV hashes. Two concurrent writers to the same output are prevented by a file lock. A change to the input contract, checkpoint manifest, code files, row lineage, readouts, device or budget requires a new output path. The automated interruption test stops after a batch is durably written, then verifies only the remaining rows are recomputed. [Recovery tests](../tests/test_s4_contract.py)

**Dataset registration.** Declare the local HDF5 path and hash, dataset/source ID, role, geometry origin, axes, solid-fill convention, flow direction, solver/boundary status and explicit label null or a typed label contract. A dataset may declare external geometry and unknown physics. Predictions then answer the source model's conditional question. An unverified physics status never enables comparison to native external solver fields. Known incompatible boundary conditions raise a contract error. To enable external comparisons require a matched solver config digest, a passed source-domain bridge reference and a postprocessing version. Optional external labels have their own declared quantity, units, transform ID and bounds, and are compared only in verified common coordinates. Different transforms disable raw encoded error comparisons. For geometry-only runs `metrics` is empty and there are no per-row true errors. [Official example](../data/metadata/s4_smooth.json) · [Adam pilot example](../data/metadata/adam_pilot_dataset.json)

**Timing protocol.** For the independent forward test, use official rows 0, 7, 59 and 87. The compact registered predictor is compared to the historical entry point. Set four CPU threads, warm up four times, and time twenty forward calls on resident inputs for batch sizes one and four. CUDA timing uses synchronization. Separately time hash verification/model load and the first batch including host/device transfers. These intervals measure different costs. The device-specific checker accepts an unused output filename and records the measurement tolerances and observed maximum absolute differences.

```powershell
Set-Location $repo
python scripts/s4_inference_check.py --device cpu --output artifacts/cpu_repeat.json
python scripts/s4_inference_check.py --device cuda --output artifacts/gpu_repeat.json
```


### Measurements on this machine

The four fixed rows had identical legacy and registered predictions within each device. The maximum absolute CPU–CUDA difference was 4.18 × 10⁻⁷ encoded units. The tolerances were fixed at absolute 10⁻⁵ plus relative 10⁻⁴ for same-device comparison and absolute 3 × 10⁻⁵ plus relative 3 × 10⁻⁴ across devices. The CUDA checks ran after the compact training process exited. [CPU measurements](../reports/runs/s4_inference_check_cpu.json) · [CUDA measurements](../reports/runs/s4_inference_check_cuda.json)

| Device | Load and verify weights (s) | First batch of four, including transfers (s) | Warm batch one (ms) | Warm batch four (ms/batch) | Four-row complete export, internal timer (s) |
|---|---:|---:|---:|---:|---:|
| CPU, four threads for timing check | 0.207 | 0.745 | 166.18 | 452.13 | 1.263 |
| RTX 3070 Ti Laptop | 0.475 | 0.766 | 9.15 | 28.70 | 2.122 |

The end-to-end column uses separate CLI processes on official rows 0–3, so its initialization and I/O costs need not equal the fixed-row timing components. A Windows Stopwatch around both CUDA commands measured 30.590 s including interpreter startup and shutdown. This is a separate timing session from the Sprint 3 latency measurements. [CUDA export record](../reports/runs/s4_cuda_export_qa.json) · [Job wall clock](../reports/runs/s4_inference_cuda_cost.json)
