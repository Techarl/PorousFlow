# Sprint 4 — registered inference and external geometry pilot

Six frozen FNO checkpoints now run on 100 labeled Smooth development rows and 16 external geometry-only Adam rows. The source geometry bridge failed on the initial run and its replays, before any external solve. The official, paired-seed compact field RMSE is **0.03564 ± 0.00040**. [Numerical tables, sample rankings and figure](sprint4_results.md) · [Machine-readable index](sprint4_index.json)

## Work packages

| Package | Status | Evidence |
|---|---|---|
| W0 | Done | Started clean at a51f4bd, retained the four original files, checkpoints and prior reports. [Protocol](../research/sprint4_protocol.md) · [SHA-256](runs/s4_input_integrity.json) |
| W1 | Done for source lattice units | Recovered the density transform, pressure reference, two readouts and their limitations. [Physical semantics](../research/physical_semantics.md) |
| W2 | Done | Six authenticated manifests, CPU/CUDA comparisons, outside-checkout inference and checksum-verified chunk recovery. [Inference and recovery](../research/s4_inference_contract.md) |
| W3 | Done | Reused four existing epoch-50 checkpoints. Trained compact seeds 43 and 44. Evaluated six individual members and both three-member ensembles. [Paired results](sprint4_results.md) |
| W4 | Done | Registered all 16 prespecified geometries, their originals and two documented parents. [Intake](adam_intake.json) · [Row manifest](adam_pilot_rows.json) |
| W5 | Blocked at source geometry | Two empty reference channels passed. ID 26 did not reproduce the published obstacle field. External labels, errors and source-basis external oracle comparison are deferred. [Solver measurements and recovery](s4_solver_bridge.md) |
| W6 | Done | Dataset and checkpoint selection, live inference, flow-aligned figures, sorting and parent filtering, diagnostic spread and downloadable fields, CSV, Parquet and JSON. [UI check](runs/s4_ui_check.json) · [Actual CPU pilot export](runs/s4_live_ui.json) |

## Quantities and units

Field errors use every pixel of the stored grid. The model outputs single-channel square-root encoded density. Decode with the registered Smooth bounds and record out-of-range predictions. Under the published D2Q9 convention, gauge pressure is (ρ−1)/3 and lattice Δp is Δρ/3. The upstream-minus-downstream estimator uses fluid-area weights. Domain bands span x=0…11 and 308…319 (nominal separation 308 stored pixels), material planes x=32 and 287 (255 stored pixels). Each row reports its actual weighted separation. A readout with zero fluid support has missing status. Relative drop error is omitted when |Δp_ref| ≤ 3.8146973e-6 lattice units. The legacy inlet statistic has its own name. Pa requires density and velocity calibration. Darcy permeability additionally needs matched superficial flux, viscosity, physical dimensions and a verified Darcy regime. Predicted Adam readouts describe a frozen-model response to a projected geometry under the source protocol.

## Fixed checkpoints and scores

All fits use 798 Smooth training rows, scalar decoder C and final epoch 50. The 100 official rows are development data. Compact seeds 42, 43, 44 gave 0.03609, 0.03531, 0.03553 encoded RMSE, or 0.03564 ± 0.00040 (sample SD across seeds). Standard FNO gave 0.02412 ± 0.00128. Compact is higher in all three paired comparisons and uses 2.03 MiB of serialized inference state per member versus 160.03 MiB for standard (78.7× size ratio). The model choice depends on the field or drop accuracy needed. With three seeds, the sample SD characterizes only these fits.

The standard three-member ensemble achieved pooled encoded RMSE 0.02328, mean gauge relative L2 0.1236, domain drop MAE 0.0007788, and material-face drop MAE 0.0006554 (lattice pressure). The ensemble lowered field RMSE below all three standard members. Seed 42 had a smaller domain drop MAE (0.0007333) than the ensemble. The numerical report compares averaging before decoding with averaging after decoding. Run IDs and weight hashes are in the [model manifests](../data/metadata/s4_models). The two new traces are under [decoder-603fb06c56](runs/decoder-603fb06c56.json). The historical five-epoch study used a different population of checkpoints.

## External intake and solver gate

One CC BY 4.0 release contributed eight cuts from one aluminum foam specimen and eight cuts from one carbon electrode specimen. Sixteen starts, sixteen decoded and connected on both grids, zero format failures, zero disconnected, zero replacements. All six model predictions were exported for every geometry. Solver starts, convergence successes and nonconvergence failures are each zero. Sixteen cases were withheld before solving. Native FVM pressure, velocity and permeability were excluded because the forcing and transverse boundaries differ. The two documented parents limit population-level inference. [Source, license and preprocessing](../research/external_data_review.md) · [Predictions by parent](sprint4/pilot_predictions.parquet)

Channel heights 16 and 32 passed profile, pressure loss, flux balance and continued iteration checks. The published obstacle API is missing in the tested solver release. A same-library mask callback rebuilt the Geng ID 26 grid with solid IoU 0.942711 (required ≥0.99) and mean fill error 0.037834 (required ≤0.003). No source pressure comparison became eligible. Thus the pilot cannot quantify external field or pressure-drop accuracy or isolate geometry shift.

The geometry-only pilot exposed an output-range issue. Compact seed 42 produced negative encoded predictions on 12.48% of pixels on the eight carbon slices and 1.07% on the eight foam slices. The raw predictions and fractions are retained. The released inverse clips negatives to zero when deriving density. These fractions describe model behavior without a target.

## How field and drop errors relate

On the official Smooth population, the standard ensemble’s per-geometry encoded field RMSE and absolute domain drop error have Spearman ρ 0.767, and their worst-ten lists overlap on 8 rows. The corresponding compact ensemble correlation is 0.901. Standard ensemble drop spread versus true drop error has ρ 0.372, with 6/10 overlap. Prioritizing geometries for field error and prioritizing them for drop error can lead to different choices. These associations support diagnosis on Smooth. Their behavior on independently relabeled external parents remains open.

## Run, export and recover

Activate the existing environment in the repository root. The CPU pilot command can be repeated with the same arguments after interruption. The first command restores or verifies the frozen original JPEGs. The all-model export checks completed runs on restart. On a clean machine, restore the expected checkpoint binaries, pinned upstream checkout and source data as described in the [README](../README.md).
```powershell
conda activate porousflow
python scripts/s4_adam.py --fetch
python scripts/s4_infer.py --model data/metadata/s4_models/compact-42.json --data data/metadata/adam_pilot_dataset.json --device cpu --batch 4 --output artifacts/s4_demo --resume
python scripts/s4_exports.py artifacts/s4_jobs/exports --device cuda
python scripts/s4_report.py
python scripts/s4_verify_results.py
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```

## Verification and measured costs

All 23 automated tests passed, including interrupted export, signature mismatch, transform and tap edge cases. Numerical reports and their figure can be regenerated in an isolated directory from the committed tables, manifests and QA records. The independent batch and ensemble runs were cross-checked against their stored fields and model/data checksums for all six checkpoints. The registered Streamlit page exercised both datasets, domain and material readouts, an eight-row parent filter, worst-row sort and the HDF5, Parquet, CSV and JSON downloads. [Cross-check](runs/s4_crosscheck.json) · [Registered UI](runs/s4_ui_check.json)

Compact-42 warm GPU forward took 9.15 ms/input at batch one and 7.17 at four. CPU (four threads, concurrent background training) gave 166.18 and 113.03 ms/input. Loading/verifying the model took 0.475 s on GPU and 0.207 s on CPU. First batch of four including transfers took 0.766 s and 0.745 s respectively. On the four parity rows both CPU and CUDA reproduced their historical entry points exactly. The CPU/CUDA maximum absolute difference was 4.17e-07. The outside-checkout four-row CPU path including I/O took 1.263 s. Each 100-row GPU export including validation, load, preprocessing, forward, metrics and writes took 2.93–4.61 s. A comparable external solver cost and speedup are unavailable. [CPU test](runs/s4_inference_check_cpu.json) · [CUDA test](runs/s4_inference_check_cuda.json)

Known new download payload was at least 146,301,377 bytes. The inference and solver artifact directories occupy 1,253,222,153 logical bytes (1.17 GiB), including the isolated solver environment. Free drive space changed from 78.10 to 76.29 GiB. Two-seed training from log creation to the last training output took 25.77 min (C-43: 714.6 s; C-44: 814.5 s summed epoch times). Including parity, ensemble and all-pairs exports, measured local GPU jobs used 27.34 min. The completed CPU source and channel probes, including final replay, took 173.4 job seconds. No paid compute. [Counters, definitions, peak memory and timing](sprint4_resources.json)

Training for the two new seeds used the predeclared revision aa76ad7. The archived ensemble records numerical implementation 7c576de2749a and hashes for the evaluator, data, readouts, checkpoints and output files. The repository's [Sprint 4 index](https://github.com/Techarl/PorousFlow/blob/main/reports/sprint4_index.json) locates the portable results. Restore model binaries from the local artifact paths listed in each manifest.

## Scientific decision

Recover the native NoSlip and density VTI for Smooth ID 26, the exact flag-to-HDF5 resize, the source boundary patch and the Smooth run configuration. One source pair and a CPU preprocessing comparison can test the mismatched grid. If it passes, budget one source solve with a 20-minute cap before releasing external jobs. If the artifacts cannot be obtained, independently specified solver labels would define a new benchmark and require a new protocol. Keep the sixteen inspected pilot geometries in development.
