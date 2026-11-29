"""Execute or verify the preregistered finer kinetic followup separately from the formal third panel."""

import argparse

from g7_native_trt_queue import BASE, ROOT, job_folder, mac, read, save
from g7_native_trt_report import paired, value
from g7_refinement_receipt import replay_equal
from g7_trt_joint_execute import gpu_folder, run_joint
from g7_trt_next_plan import ASSIGN, REPORT
from threadpoolctl import threadpool_limits


def render(doc):
    src, tgt = doc["source_H"], doc["selected_H"]
    lines = [
        "# Triggered fixed-density mesh refinement",
        "",
        f"The formal three-grid panel used H{src} as its common finest level. A control entered the H{tgt} follow-up only when H256 and H{src} both passed the temporal and physical checks and at least one spatial change exceeded 5%. This retains all five original geometries in the denominator. [Formal three-grid results](g7_native_trt_bridge.md) · [Preregistered fourth grid](../data/metadata/g7_trt_conditional_next_grid.json)",
        "",
        "| Control | H256 → formal fine meets 5% | Follow-up status | Measured worker s | Finer resistance change | Finer core pressure L2 | Confirmed adjacent pair |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in doc["rows"]:
        v = r.get("new_pair", {})
        a = r.get("worker", {})
        formal = r["formal_pair"]
        values = (
            "— | —"
            if not v
            else f"{v['R_relative_change'] * 100:.2f}% | {v['common_core_relative_L2'] * 100:.2f}%"
        )
        lines.append(
            f"| {r['id']} | {('Yes' if formal['both_below_five_percent'] else 'No') if formal else 'Unavailable'} | {r['decision']} | {a['process_wall_s']:.1f} | {values} | {'Yes' if r['any_accepted_pair_at_formal_or_finer'] else 'No'} |"
            if a
            else f"| {r['id']} | {('Yes' if formal['both_below_five_percent'] else 'No') if formal else 'Unavailable'} | {r['decision']} | — | {values} | {'Yes' if r['any_accepted_pair_at_formal_or_finer'] else 'No'} |"
        )
    lines.extend(
        [
            "",
            f"Across the registered levels, {doc['at_least_one_supported_formal_or_finer_pair']}/5 controls have a qualified pair at the formal finest pair or at the triggered next pair. {doc['partial_or_complete_finer_attempts']} additional solves were launched, totaling {doc['additional_process_wall_s']:.2f} worker seconds. A conditional fourth mesh can establish a finer pair for the geometry measured. The formal common-grid outcome is reported separately. [Verified raw comparisons and nonlaunch reasons](g7_native_trt_followup.json)",
            "",
        ]
    )
    (ROOT / "reports/g7_native_trt_followup.md").write_text("\n".join(lines), "utf8")


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    plan = read(ASSIGN)
    if args.execute:
        run_joint(ASSIGN)
    ledger = read(BASE / "next_grid_pricing.json")
    if not ledger["complete"]:
        raise ValueError("Wait for all funded conditional runs")
    formal = read(REPORT)
    if mac.digest_text(REPORT) != plan["source_report_sha256_lf"]:
        raise ValueError("Formal three-level report changed")
    cases = {r["id"]: r for r in read(ROOT / "data/metadata/g7_controls.json")["rows"]}
    choices = {r["id"]: r for r in ledger["decisions"]}
    jobs = {r["id"]: r for r in plan["assignments"]}
    h = plan["selected_H"]
    src = plan["source_H"]
    rows = []
    for prior in formal["rows"]:
        ident = prior["id"]
        decision = choices[ident]
        base = prior["trt_adjacent"].get(f"256_to_{src}")
        row = {
            "id": ident,
            "formal_pair": base,
            "decision": decision["decision"],
            "allocation": jobs[ident],
            "any_accepted_pair_at_formal_or_finer": bool(
                base and base["both_below_five_percent"]
            ),
        }
        if decision.get("actual_s") is not None:
            case = cases[ident]
            folder = (
                gpu_folder(ident, h, "next")
                if jobs[ident]["backend"] == "gpu"
                else job_folder(case, h)
            )
            r, new = value(folder, case, h, True)
            prev = prior["kinetic_levels"][str(src)]
            _, old = value(ROOT / prev["folder"], case, src, True)
            row["worker"] = {
                k: r.get(k)
                for k in [
                    "status",
                    "kinetic_status",
                    "step",
                    "Q",
                    "drop",
                    "R",
                    "backend",
                    "process_wall_s",
                    "worker_cap_s",
                    "fields_sha256",
                    "common_fields_sha256",
                    "history_sha256",
                    "common_mach",
                    "common_equivalent_density_excursion",
                ]
            }
            row["worker"]["folder"] = folder.relative_to(ROOT).as_posix()
            if new and old:
                new_pair = paired(old, new)
                row["new_pair"] = new_pair
                row["any_accepted_pair_at_formal_or_finer"] |= new_pair[
                    "both_below_five_percent"
                ]
        rows.append(row)
    doc = {
        "purpose": "Fourth-grid experiment at the original kinetic fixed-density outlet; formal three-level receipt remains sealed.",
        "source_H": src,
        "selected_H": h,
        "source_report_sha256_lf": mac.digest_text(REPORT),
        "allocation": plan,
        "decisions": ledger,
        "rows": rows,
        "at_least_one_supported_formal_or_finer_pair": sum(
            r["any_accepted_pair_at_formal_or_finer"] for r in rows
        ),
        "partial_or_complete_finer_attempts": sum("worker" in r for r in rows),
        "additional_process_wall_s": sum(
            r.get("worker", {}).get("process_wall_s", 0) for r in rows
        ),
    }
    dest = ROOT / "reports/g7_native_trt_followup.json"
    if dest.is_file() and not replay_equal(read(dest), doc):
        raise ValueError("Sealed finer-grid receipt changed")
    if not dest.is_file():
        save(dest, doc)
    render(read(dest))
    print(
        doc["at_least_one_supported_formal_or_finer_pair"],
        "/ 5 supported at formal or finer pair",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
