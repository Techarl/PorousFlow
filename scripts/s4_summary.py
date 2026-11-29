"""Generate the Sprint 4 engineering and research summary from portable records."""

import json
from pathlib import Path

import numpy as np


def main():
    r = Path(__file__).resolve().parents[1] / "reports"
    s = r / "sprint4"

    def read(p):
        return json.loads(p.read_text(encoding="utf-8-sig"))

    index = read(r / "sprint4_index.json")
    results = read(s / "summary.json")
    cost = read(r / "sprint4_resources.json")
    cpu = read(r / "runs/s4_inference_check_cpu.json")
    gpu = read(r / "runs/s4_inference_check_cuda.json")
    raw = read(r / "runs/s4_labeled_export_qa.json")
    by_family = {}
    for f in ("standard", "compact"):
        cohort = results[f]
        single = np.array(
            [
                [
                    cohort[f"{f}-{seed}"][k]
                    for k in ("encoded_rmse", "drop_mae", "material_drop_mae")
                ]
                for seed in (42, 43, 44)
            ]
        )
        by_family[f] = single
    std = by_family["standard"]
    cmp = by_family["compact"]
    rmse = lambda a: f"{a[:, 0].mean():.5f} ± {a[:, 0].std(ddof=1):.5f}"
    seeds = ", ".join(f"{x:.5f}" for x in cmp[:, 0])
    E = results["standard"]["ensemble"]
    diag = results["standard"]["diagnostics"]
    model = lambda f: read((r.parent / "data/metadata/s4_models") / (f + "-42.json"))
    sizes = [model(f)["inference_state_bytes"] / 2**20 for f in ("standard", "compact")]
    runlist = "; ".join(
        f"{k}: {v['epoch_sum_seconds']:.1f} s"
        for k, v in cost["training"]["seeds"].items()
    )
    official = {k: v for k, v in index["exports"].items() if k.startswith("s4_smooth/")}
    times = {
        k: read(s / (k.replace("/", "-") + ".json"))["elapsed_including_io_seconds"]
        for k in official
    }
    import pandas as pd

    external = pd.read_parquet(s / "pilot_predictions.parquet")
    compact42 = (
        external[external.model == "compact-42"]
        .groupby("parent_id")
        .pred_below_zero_fraction.mean()
    )
    parts = [
        "# Sprint 4 — registered inference and external geometry pilot",
        f"Six frozen FNO checkpoints now run on 100 labeled Smooth development rows and 16 external geometry-only Adam rows. The source geometry bridge failed on the initial run and its replays, before any external solve. The official, paired-seed compact field RMSE is **{rmse(cmp)}**. [Numerical tables, sample rankings and figure](sprint4_results.md) · [Machine-readable index](sprint4_index.json)",
        "## Work packages",
        """| Package | Status | Evidence |
|---|---|---|
| W0 | Done | Started clean at a51f4bd, retained the four original files, checkpoints and prior reports. [Protocol](../research/sprint4_protocol.md) · [SHA-256](runs/s4_input_integrity.json) |
| W1 | Done for source lattice units | Recovered the density transform, pressure reference, two readouts and their limitations. [Physical semantics](../research/physical_semantics.md) |
| W2 | Done | Six authenticated manifests, CPU/CUDA comparisons, outside-checkout inference and checksum-verified chunk recovery. [Inference and recovery](../research/s4_inference_contract.md) |
| W3 | Done | Reused four existing epoch-50 checkpoints. Trained compact seeds 43 and 44. Evaluated six individual members and both three-member ensembles. [Paired results](sprint4_results.md) |
| W4 | Done | Registered all 16 prespecified geometries, their originals and two documented parents. [Intake](adam_intake.json) · [Row manifest](adam_pilot_rows.json) |
| W5 | Blocked at source geometry | Two empty reference channels passed. ID 26 did not reproduce the published obstacle field. External labels, errors and source-basis external oracle comparison are deferred. [Solver measurements and recovery](s4_solver_bridge.md) |
| W6 | Done | Dataset and checkpoint selection, live inference, flow-aligned figures, sorting and parent filtering, diagnostic spread and downloadable fields, CSV, Parquet and JSON. [UI check](runs/s4_ui_check.json) · [Actual CPU pilot export](runs/s4_live_ui.json) |""",
        "## Quantities and units",
        """Field errors use every pixel of the stored grid. The model outputs single-channel square-root encoded density. Decode with the registered Smooth bounds and record out-of-range predictions. Under the published D2Q9 convention, gauge pressure is (ρ−1)/3 and lattice Δp is Δρ/3. The upstream-minus-downstream estimator uses fluid-area weights. Domain bands span x=0…11 and 308…319 (nominal separation 308 stored pixels), material planes x=32 and 287 (255 stored pixels). Each row reports its actual weighted separation. A readout with zero fluid support has missing status. Relative drop error is omitted when |Δp_ref| ≤ 3.8146973e-6 lattice units. The legacy inlet statistic has its own name. Pa requires density and velocity calibration. Darcy permeability additionally needs matched superficial flux, viscosity, physical dimensions and a verified Darcy regime. Predicted Adam readouts describe a frozen-model response to a projected geometry under the source protocol.""",
        "## Fixed checkpoints and scores",
        f"All fits use 798 Smooth training rows, scalar decoder C and final epoch 50. The 100 official rows are development data. Compact seeds 42, 43, 44 gave {seeds} encoded RMSE, or {rmse(cmp)} (sample SD across seeds). Standard FNO gave {rmse(std)}. Compact is higher in all three paired comparisons and uses {sizes[1]:.2f} MiB of serialized inference state per member versus {sizes[0]:.2f} MiB for standard ({sizes[0] / sizes[1]:.1f}× size ratio). The model choice depends on the field or drop accuracy needed. With three seeds, the sample SD characterizes only these fits.",
        f"The standard three-member ensemble achieved pooled encoded RMSE {E['encoded_rmse']:.5f}, mean gauge relative L2 {E['gauge_relative_l2']:.4f}, domain drop MAE {E['drop_mae']:.7f}, and material-face drop MAE {E['material_drop_mae']:.7f} (lattice pressure). The ensemble lowered field RMSE below all three standard members. Seed 42 had a smaller domain drop MAE ({results['standard']['standard-42']['drop_mae']:.7f}) than the ensemble. The numerical report compares averaging before decoding with averaging after decoding. Run IDs and weight hashes are in the [model manifests](../data/metadata/s4_models). The two new traces are under [decoder-603fb06c56](runs/decoder-603fb06c56.json). The historical five-epoch study used a different population of checkpoints.",
        "## External intake and solver gate",
        """One CC BY 4.0 release contributed eight cuts from one aluminum foam specimen and eight cuts from one carbon electrode specimen. Sixteen starts, sixteen decoded and connected on both grids, zero format failures, zero disconnected, zero replacements. All six model predictions were exported for every geometry. Solver starts, convergence successes and nonconvergence failures are each zero. Sixteen cases were withheld before solving. Native FVM pressure, velocity and permeability were excluded because the forcing and transverse boundaries differ. The two documented parents limit population-level inference. [Source, license and preprocessing](../research/external_data_review.md) · [Predictions by parent](sprint4/pilot_predictions.parquet)""",
        """Channel heights 16 and 32 passed profile, pressure loss, flux balance and continued iteration checks. The published obstacle API is missing in the tested solver release. A same-library mask callback rebuilt the Geng ID 26 grid with solid IoU 0.942711 (required ≥0.99) and mean fill error 0.037834 (required ≤0.003). No source pressure comparison became eligible. Thus the pilot cannot quantify external field or pressure-drop accuracy or isolate geometry shift.""",
        f"The geometry-only pilot exposed an output-range issue. Compact seed 42 produced negative encoded predictions on {100 * compact42['carbon_electrode_reconstruction']:.2f}% of pixels on the eight carbon slices and {100 * compact42['aluminum_foam_CT']:.2f}% on the eight foam slices. The raw predictions and fractions are retained. The released inverse clips negatives to zero when deriving density. These fractions describe model behavior without a target.",
        "## How field and drop errors relate",
        f"On the official Smooth population, the standard ensemble’s per-geometry encoded field RMSE and absolute domain drop error have Spearman ρ {E['field_error_vs_drop']['rho']:.3f}, and their worst-ten lists overlap on {E['field_error_vs_drop']['top_hits']} rows. The corresponding compact ensemble correlation is {results['compact']['ensemble']['field_error_vs_drop']['rho']:.3f}. Standard ensemble drop spread versus true drop error has ρ {diag['drop_spread_vs_drop_error']['rho']:.3f}, with {diag['drop_spread_vs_drop_error']['top_hits']}/10 overlap. Prioritizing geometries for field error and prioritizing them for drop error can lead to different choices. These associations support diagnosis on Smooth. Their behavior on independently relabeled external parents remains open.",
        "## Run, export and recover",
        """Activate the existing environment in the repository root. The CPU pilot command can be repeated with the same arguments after interruption. The first command restores or verifies the frozen original JPEGs. The all-model export checks completed runs on restart. On a clean machine, restore the expected checkpoint binaries, pinned upstream checkout and source data as described in the [README](../README.md).
```powershell
conda activate porousflow
python scripts/s4_adam.py --fetch
python scripts/s4_infer.py --model data/metadata/s4_models/compact-42.json --data data/metadata/adam_pilot_dataset.json --device cpu --batch 4 --output artifacts/s4_demo --resume
python scripts/s4_exports.py artifacts/s4_jobs/exports --device cuda
python scripts/s4_report.py
python scripts/s4_verify_results.py
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```""",
        "## Verification and measured costs",
        "All 23 automated tests passed, including interrupted export, signature mismatch, transform and tap edge cases. Numerical reports and their figure can be regenerated in an isolated directory from the committed tables, manifests and QA records. The independent batch and ensemble runs were cross-checked against their stored fields and model/data checksums for all six checkpoints. The registered Streamlit page exercised both datasets, domain and material readouts, an eight-row parent filter, worst-row sort and the HDF5, Parquet, CSV and JSON downloads. [Cross-check](runs/s4_crosscheck.json) · [Registered UI](runs/s4_ui_check.json)",
        f"Compact-42 warm GPU forward took {gpu['warm_forward']['1']['ms_per_item']:.2f} ms/input at batch one and {gpu['warm_forward']['4']['ms_per_item']:.2f} at four. CPU (four threads, concurrent background training) gave {cpu['warm_forward']['1']['ms_per_item']:.2f} and {cpu['warm_forward']['4']['ms_per_item']:.2f} ms/input. Loading/verifying the model took {gpu['load_and_verify_to_device_s']:.3f} s on GPU and {cpu['load_and_verify_to_device_s']:.3f} s on CPU. First batch of four including transfers took {gpu['first_batch4_including_transfers_s']:.3f} s and {cpu['first_batch4_including_transfers_s']:.3f} s respectively. On the four parity rows both CPU and CUDA reproduced their historical entry points exactly. The CPU/CUDA maximum absolute difference was {gpu['cpu_cuda_max_abs']:.3g}. The outside-checkout four-row CPU path including I/O took {raw['elapsed_including_io_seconds']:.3f} s. Each 100-row GPU export including validation, load, preprocessing, forward, metrics and writes took {min(times.values()):.2f}–{max(times.values()):.2f} s. A comparable external solver cost and speedup are unavailable. [CPU test](runs/s4_inference_check_cpu.json) · [CUDA test](runs/s4_inference_check_cuda.json)",
        f"Known new download payload was at least {cost['downloaded_known_payload_bytes']:,} bytes. The inference and solver artifact directories occupy {cost['new_local_artifacts_bytes']:,} logical bytes ({cost['new_local_artifacts_bytes'] / 2**30:.2f} GiB), including the isolated solver environment. Free drive space changed from {cost['disk_free_start_bytes'] / 2**30:.2f} to {cost['disk_free_snapshot_bytes'] / 2**30:.2f} GiB. Two-seed training from log creation to the last training output took {cost['training']['wall_seconds'] / 60:.2f} min ({runlist} summed epoch times). Including parity, ensemble and all-pairs exports, measured local GPU jobs used {cost['gpu_job_wall_seconds'] / 60:.2f} min. The completed CPU source and channel probes, including final replay, took {cost['successful_cpu_solver_probe_wall_s']:.1f} job seconds. No paid compute. [Counters, definitions, peak memory and timing](sprint4_resources.json)",
        f"Training for the two new seeds used the predeclared revision aa76ad7. The archived ensemble records numerical implementation {results['code'][:12]} and hashes for the evaluator, data, readouts, checkpoints and output files. The repository's [Sprint 4 index](https://github.com/Techarl/PorousFlow/blob/main/reports/sprint4_index.json) locates the portable results. Restore model binaries from the local artifact paths listed in each manifest.",
        "## Scientific decision",
        """Recover the native NoSlip and density VTI for Smooth ID 26, the exact flag-to-HDF5 resize, the source boundary patch and the Smooth run configuration. One source pair and a CPU preprocessing comparison can test the mismatched grid. If it passes, budget one source solve with a 20-minute cap before releasing external jobs. If the artifacts cannot be obtained, independently specified solver labels would define a new benchmark and require a new protocol. Keep the sixteen inspected pilot geometries in development.""",
    ]
    (r / "sprint4_summary.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
