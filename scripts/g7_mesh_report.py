"""Report finite-mesh shifts separately from model errors and physical eligibility."""

from collections import Counter

from g7_reference_queue import OUT, ROOT, read


def text_fraction(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/{b}"


def fmt(x):
    return f"{x:.2f}%"


def main():
    lock = ROOT / "reports/g7_confirmation_lock.json"
    if not lock.exists():
        raise ValueError("Confirmation lock required")
    report = ROOT / "reports/g7_reference_refined_all_expanded_adaptive.json"
    summary = read(ROOT / "reports/g7_mesh_summary_all_expanded_adaptive.json")
    rows = read(report)["rows"]
    overall = summary["all"]["refinements"]["2_to_4"]
    names = {
        "train": "Training",
        "dev": "Development",
        "test_id": "ID test",
        "test_family": "Familiar Voronoi",
        "test_porosity": "High porosity",
        "real_dev": "Real material development",
        "test_topology": "Coarsening topology challenge",
    }
    blocks = [
        f"""# Mesh sensitivity on the final native cohort

Every assigned geometry received a second uniform native-grid attempt. Both calculations use the same square-pixel solid interfaces, physical length and drive, pressure gauge, sampling planes and readout grid. The primary model field is the x2 reference. The x4 companion was registered after the training-extreme challenge. Changes below compare two finite discretizations and describe numerical sensitivity of the reference. [Protocol](../data/metadata/g7_refinement_protocol.json) · [Final enrollment](../data/metadata/g7_refinement_enrollment.json)

## From two to four cells per native pixel

Of {len(rows)} assignments, {overall["measured"]} supplied both numerical fields and {overall["both_pass_physics"]} passed the physical screens at both levels. Within that intersection, {text_fraction(overall["both_within_five_percent"], overall["both_pass_physics"])} met both the 5% resistance and 5% common-active-core pressure L2 criteria. The table keeps each denominator explicit. The area-weighted pressure field uses the same downstream gauge at both levels. Resistance is tap drop divided by measured downstream velocity flux per unit depth.

| Stratum | Assigned | x2 physics pass | x4 physics pass | Both physics pass | Both numerical changes ≤5% | x8 attempted |
|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for split_name, nicename in names.items():
        a = [r for r in rows if r["split"] == split_name]
        x = summary["by_split"][split_name]["refinements"]["2_to_4"]
        passed = lambda n, a=a: sum(
            r["levels"][str(n)]["status"] == "passed" for r in a
        )
        blocks.append(
            f"| {nicename} | {len(a)} | {passed(2)} | {passed(4)} | {x['both_pass_physics']} | {text_fraction(x['both_within_five_percent'], x['both_pass_physics'])} | {sum('8' in r['levels'] for r in a)} |"
        )
    dist = overall["relative_differences_common_physics_pass"]
    rr = dist["absolute_R_change"]
    ar = dist["active_core_relative_L2"]
    blocks.extend(
        [
            "",
            f"Among common physical passes, the median / 95th percentile / maximum absolute change in resistance was {fmt(100 * rr['p50'])} / {fmt(100 * rr['p95'])} / {fmt(100 * rr['max'])}. The corresponding pressure field differences were {fmt(100 * ar['p50'])} / {fmt(100 * ar['p95'])} / {fmt(100 * ar['max'])}. A geometry that fails a physical gate at a finer resolution remains listed in its original stratum. [Per-geometry references](g7_reference_refined_all_expanded_adaptive.json)",
            "",
            "## Conditional higher resolution",
            "",
        ]
    )
    alloc = read(ROOT / "data/metadata/g7_refine8_all_expanded.json")
    ids = {r["id"] for r in alloc["rows"]}
    reg = [r for r in rows if r["id"] in ids]
    done = [r for r in reg if "8" in r["levels"]]
    common = [
        r["changes"]["4_to_8"]
        for r in done
        if r["changes"].get("4_to_8", {}).get("both_pass_physics")
    ]
    counted = Counter(r["levels"]["8"]["status"] for r in done)
    blocks.append(
        f"The adaptive allocation selected {len(reg)} additional geometries beyond the three pre-existing training extremes, using x2/x4 physical eligibility and measured shifts above 5%. {len(done)} of these assignments reached a terminal x8 worker. Their recorded states were "
        + ", ".join(f"{n} {k}" for k, n in sorted(counted.items()))
        + f". Among {len(common)} common x4/x8 physics passes, {text_fraction(sum(v['below_five_percent'] for v in common), len(common))} met both numerical thresholds. Selection deliberately enriched difficult geometries. These proportions only describe the chosen subset. [Selection and order](../data/metadata/g7_refine8_all_expanded.json) · [Resolution results by stratum](g7_mesh_summary_all_expanded_adaptive.json)"
    )
    ram = read(ROOT / "reports/g7_final_x16_reservation.json")
    blocks.extend(
        [
            "",
            "## Feasibility of sixteen cells per native pixel",
            "",
            f"After x8 finished, the first idle measurement found {ram['available_physical_B'] / 1024**3:.2f} GiB available. Before each potentially eligible new job the scheduler measured physical RAM, preserved 4 GiB of headroom, and checked both CPU time limits. The table includes every x8 geometry. [Complete input measurements, reasons and execution costs](g7_final_x16_reservation.json) · [Registered order and limits](../data/metadata/g7_x16_policy.json)",
            "",
            "| Geometry | x4 / x8 physics | x4→x8 discrepancy¹ | Numerical classification | x16 decision | RAM needed / available² (GiB) |",
            "|---|---|---:|---|---|---:|",
        ]
    )
    for item in ram["candidates"]:
        pair = item["core_relative_L2_4_8"]
        change = (
            f"{100 * max(abs(item['R_signed_change_4_8']), pair):.2f}%"
            if pair is not None
            else "—"
        )
        observation = item.get("reservation")
        memory = (
            f"{(observation['worker_reservation_B'] + observation['physical_reserve_B']) / 1024**3:.2f} / {observation['actual_available_B'] / 1024**3:.2f}"
            if observation
            else "—"
        )
        blocks.append(
            f"| {item['id']} | {item['status4']} / {item['status8']} | {change} | {item['class'].replace('_', ' ')} | {item['execution'].replace('_', ' ')} | {memory} |"
        )
    blocks.extend(
        [
            "",
            "¹ Larger of absolute relative resistance change and common-core relative pressure L2. ² Includes eight times measured x8 peak RSS plus the 4 GiB reserve.",
            "",
            "## Cost and replay",
            "",
        ]
    )
    times = {
        k: sum(read(p)["process_wall_s"] for p in (OUT / k).rglob("result.json"))
        for k in ("refine4", "train_mesh", "refine8", "refine16", "queue_yields")
    }
    blocks.append(
        f"The uniform companion queue used {times['refine4']:.1f} summed CPU-worker seconds. The training-extreme jobs across levels used {times['train_mesh']:.1f} s, the adaptive x8 workers used {times['refine8']:.1f} s, conditional x16 workers used {times['refine16']:.1f} s, and queue handover was charged {times['queue_yields']:.1f} s. The six x4 extreme fields are reused without charging a second solve. Timings include startup, successful and failed attempts. [Resource ledger](g7_resources.json)"
    )
    blocks.extend(
        [
            "",
            "![Native mesh comparison across the assigned strata and adaptive follow-up](g7_reference/native_population_mesh.png)",
            "",
            "Rebuild the summary from the archived raw arrays with the same Conda environment.",
            "",
            "```powershell",
            "python scripts/g7_reference_bundle.py restore",
            "python scripts/g7_reference_bundle.py restore --extension",
            "python scripts/g7_reference_bundle.py restore --mesh",
            "python scripts/g7_reference_bundle.py restore --refined",
            "python scripts/g7_reference_bundle.py restore --refined-extension 024",
            "python scripts/g7_reference_bundle.py restore --adaptive",
            "python scripts/g7_refinement_receipt.py all --expanded --adaptive",
            "python scripts/g7_mesh_summary.py all --expanded --adaptive",
            "python scripts/g7_mesh_figure.py",
            "python scripts/g7_mesh_report.py",
            "```",
            "",
        ]
    )
    file = ROOT / "reports/g7_native_mesh_convergence.md"
    file.write_text("\n".join(blocks), encoding="utf8")
    print(file.relative_to(ROOT))


if __name__ == "__main__":
    main()
