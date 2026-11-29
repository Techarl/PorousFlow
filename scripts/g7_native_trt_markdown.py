"""Render published native fixed-density reference observations and funded limits."""

from g7_reference_queue import ROOT, read


def pct(value):
    return f"{100 * value:.2f}%"


def main():
    doc = read(ROOT / "reports/g7_native_trt_bridge.json")
    rows = doc["rows"]
    nick = {
        "QSGS": "QSGS",
        "RSPM": "RSPM",
        "Voronoi": "Voronoi",
        "aluminum_foam_CT": "Aluminum foam",
        "carbon_electrode_reconstruction": "Carbon",
    }
    out = [
        "# Native fixed-density TRT bridge",
        "",
        "The original D2Q9 kinetic boundary is tested directly on the five frozen native controls. This experiment retains the historical FP64 TRT collision, velocity UBB inlet, density-one outlet, sidewall and pore bounce-back, and the original temporal and flux acceptance windows. The only constructor replacement admits the original 128 × 128 raster at integer refinements. Every solve uses the native geometry with 16 native-pixel buffer columns per end. The frozen G7 checkpoints and MAC label arrays retain their original provenance. [Kinetic control protocol](../data/metadata/g7_native_trt_protocol.json) · [Third-grid policy](../data/metadata/g7_trt_third_grid_policy.json) · [Original boundary code](../scripts/s5b_run.py)",
        "",
        "## Direct temporal solutions",
        "",
        "Here H is the number of numerical cells across the fixed physical height of 32. With S = H/32, the lattice speed is 10⁻⁶/S, lattice length in common units is 1/S, and the numerical pressure used below is S²(ρ−1)/3 after subtraction of the downstream tap mean. The reported Q is outward kinetic-link mass flow divided by the specified outlet density. R is the observed tap pressure difference divided by this measured Q. A separate center-velocity throughflow at the downstream tap is archived along with every streamwise section. The registered probe costs include process startup, compilation and temporal checks. [Per-level raw readouts and fields](g7_native_trt_bridge.json)",
        "",
        "| Control | H | Backend | State | Steps | Worker seconds | Q × 10⁵ | Tap Δp | Hydraulic R |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    total = 0.0
    for row in rows:
        for key, v in row["kinetic_levels"].items():
            q = v["Q"]
            dp = v["drop"]
            r = v["R"]
            values = (
                f"{q * 1e5:.5f} | {dp:.6g} | {r:.6g}"
                if q is not None and r is not None
                else "— | — | —"
            )
            out.append(
                f"| {nick[row['family']]} | {key} | {v['backend']} | {v['status']} | {v.get('step') or 0:,} | {v['process_wall_s']:.1f} | {values} |"
            )
            total += (
                sum(a["process_wall_s"] for a in v["all_backend_attempts"])
                if v.get("all_backend_attempts")
                else v["process_wall_s"]
            )
    out.extend(
        [
            "",
            "## Mesh changes at fixed kinetic boundary",
            "",
            "Every row compares the same image, collision rule and physical fixture at two resolutions. Signed resistance change uses (coarse − fine)/fine. Pressure L2 uses the downstream-gauged common active native core. Observed agreement is conditional on these finite meshes and physical gates.",
            "",
            "| Control | Adjacent H | Resistance change | Core pressure relative L2 | Both pass 5% and physics |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in rows:
        for key, v in row["trt_adjacent"].items():
            out.append(
                f"| {nick[row['family']]} | {key.replace('_to_', ' → ')} | {pct(v['R_relative_change'])} | {pct(v['common_core_relative_L2'])} | {'Yes' if v['both_below_five_percent'] else 'No'} |"
            )
    fine = doc["third_grid_decisions"]["selected_H"]
    support = doc["observed_final_pair_support"]
    out.extend(
        [
            "",
            f"The common 256→{fine} decision has {len(support)}/5 representatives satisfying both thresholds. The registered full-panel three-level status is **{'qualified' if doc['five_controls_three_level_fixed_density_grid_qualified'] else 'reference-limited'}**. Missing levels and observed discrepancies remain in the denominator.",
            "",
            "## MAC and TRT on identical cell grids",
            "",
            "These paired comparisons use each method's measured Q, its pressure with a common downstream tap gauge, and the exact intersection of active cells. Positive signed resistance change means the MAC value is higher. The comparisons measure the combined consequences of kinetic versus incompressible dynamics, different outlet and wall closures, and corner connectivity. They do not isolate a single boundary effect.",
            "",
            "| Control | H | (R_MAC − R_TRT)/R_TRT | Relative core L2 | Different active core pixels |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        for key, v in row["MAC_vs_TRT"].items():
            m, t = key.split("_vs_")
            if m[3:] != t[3:]:
                continue
            out.append(
                f"| {nick[row['family']]} | {m[3:]} | {pct(v['R_relative_change'])} | {pct(v['common_core_relative_L2'])} | {v['support_symmetric_difference_core_pixels']} |"
            )
    out.extend(
        [
            "",
            "All five temporal H128 runs retain the original fixed-density boundary and the same taps. These controls can diagnose cross-protocol differences. They contain no confirmed-population prediction comparison against independent kinetic fields. The reported learned-model effects continue to refer to the MAC-label fixture. [Frozen model study](g7_research.md)",
            "",
            "## Higher-grid costs and replay",
            "",
            f"The unique kinetic control workers used {total:.1f} cumulative process-wall seconds ({total / 3600:.3f} h). The physical height is fixed throughout refinement. More sites per update and more time updates per physical relaxation time both contribute to cost. The CPU estimates below use measured H256 per-step time and actual stopping steps. The minimum-horizon estimate instead uses only the mandatory 6,500 S² updates. Actual outcomes and reservations are listed separately. [Launch decisions](g7_native_trt_bridge.json)",
            "",
            "| Control | Target H | Allocated sites | Expected updates | Estimated minimum-horizon seconds | Forecast seconds | Reservation with headroom |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, group in doc["third_grid_decisions"]["forecasts"].items():
        for v in group:
            out.append(
                f"| {v['id']} | {key} | {v['grid_sites']:,} | {v['estimated_steps']:,} | {v['estimated_minimum_horizon_s']:.0f} | {v['estimated_worker_s']:.0f} | {v['reserve_s']:,} |"
            )
    out.extend(
        [
            "",
            "| Third-grid candidate | Decision | Available process seconds before decision/wave | Reserved seconds |",
            "|---|---|---:|---:|",
        ]
    )
    joint = doc.get("joint_backend_allocation", {})
    backends = {r["id"]: r.get("backend", "cpu") for r in joint.get("assignments", [])}
    for v in doc["third_grid_decisions"]["decisions"]:
        avail = v.get("available_before_wave_s", v.get("available_s"))
        out.append(
            f"| {v['id']} | {backends.get(v['id'], 'cpu')} / {v['decision']} | {avail:.0f} | {v['reserve_s']} |"
        )
    if joint and joint["gpu_offers"]:
        out.extend(
            [
                "",
                "The joint allocation uses measured cross-device parity and inclusive H256 timing. GPU and CPU forecast seconds are charged to the same reference allowance. Each chosen geometry and mesh has one assigned backend. [Allocation policy](../data/metadata/g7_trt_joint_policy.json) · [Resource priority](../data/metadata/g7_trt_reserve_priority.json)",
                "",
                "| Geometry | H | Estimated GPU worker seconds | Reserved GPU seconds |",
                "|---|---:|---:|---:|",
            ]
        )
        for o in joint["gpu_offers"]:
            out.append(
                f"| {o['id']} | {o['H']} | {o['estimated_worker_s']:.0f} | {o['reserve_s']} |"
            )
    out.extend(
        [
            "",
            "Restore the portable raw kinetic fields, traces and decisions in the prepared project checkout before running the verifier.",
            "",
            "```powershell",
            "python scripts/g7_reference_bundle.py restore --native-trt",
            "python scripts/g7_native_trt_report.py --final",
            "python scripts/g7_native_trt_markdown.py",
            "```",
            "",
        ]
    )
    p = ROOT / "reports/g7_native_trt_bridge.md"
    p.write_text("\n".join(out), encoding="utf8")
    print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
