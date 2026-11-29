"""Compare projection at fixed grid and original kinetic/steady schemes at identical shape."""

import numpy as np
from g7_reference_queue import OUT, ROOT, CONTROLS, read, save
from g7_reference_check import checked


def main():
    native = {r["id"]: r for r in read(CONTROLS)["rows"]}
    projections = []
    for row in read(ROOT / "data/metadata/g7_projection_controls.json")["rows"]:
        id_ = row["source_id"]
        r = native[id_]
        result = dict(
            id=id_, projection=row["resolution"], face_spans=row["face_spans"]
        )
        if row["face_spans"]:
            hr = checked(
                OUT / "controls" / id_ / "x2-nominal", np.load(ROOT / r["mask_path"])
            )
            scale = 256 // row["resolution"]
            lr = checked(
                OUT / "projection" / row["id"] / f"x{scale}-nominal",
                np.load(ROOT / row["mask_path"]),
            )
            k = 128 // row["resolution"]
            # lr[0] stores projection-pixel means. Use the common coarser support
            # on blocks altogether inside BOTH active domains, excluding mixed blocks.
            p, act, ref = hr

            def blocks(a):
                return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k)

            shared = lr[1] & blocks(act).all(axis=(1, 3))
            shared[: row["resolution"] // 8] = False
            shared[9 * row["resolution"] // 8 :] = False
            ef = blocks(p).mean(axis=(1, 3))[shared]
            result.update(
                R_native=ref["R"],
                R_projected=lr[2]["R"],
                R_projected_over_native=lr[2]["R"] / ref["R"],
                common_pure_pore_block_count=int(shared.sum()),
                pressure_relative_L2=np.linalg.norm(lr[0][shared] - ef)
                / np.linalg.norm(ef),
                effective_common_sample_shape=int(row["resolution"]),
            )
        projections.append(result)
    bridge = []
    for r in read(ROOT / "data/metadata/g6_reference_geometries.json")["rows"]:
        for k, tag in ((1, "nominal"), (2, "fine")):
            p, active, r1 = checked(
                OUT / "bridge" / r["id"] / f"x{k}-nominal",
                np.load(ROOT / r["mask_path"]),
            )
            with np.load(
                ROOT / "artifacts/g6_reference/controls" / r["id"] / tag / "fields.npz"
            ) as lb:
                lbp = lb["pressure"].reshape(40, k, 32, k).mean((1, 3)) * k**2
                lba = lb["active"][::k, ::k]
                both = lba & active
                both[:4] = False
                both[36:] = False
                # Common volume/unit depth: density-corrected center velocities, diffusive u scaling cancels dy.
                q_stations = np.where(lb["active"], lb["velocity"][:, :, 0], 0).sum(1)
                q = float(q_stations[37 * k : 39 * k].mean())
                drop = float(lbp[1:3].mean() - lbp[37:39].mean())
            bridge.append(
                dict(
                    id=r["id"],
                    shape="G6 majority 32",
                    solver_height=32 * k,
                    R_MAC=r1["R"],
                    R_TRT=drop / q,
                    MAC_over_TRT_R=r1["R"] / (drop / q),
                    relative_core_pressure=np.linalg.norm((p - lbp)[both])
                    / np.linalg.norm(lbp[both]),
                    MAC_volume_Q=r1["Q"],
                    TRT_volume_Q_at_downstream_tap=q,
                    common_active_core=int(both.sum()),
                    differences_in_active_cells=int((active != lba).sum()),
                )
            )
    out = dict(
        projection_comparison=projections,
        cross_scheme=bridge,
        corner=read(OUT / "corner/observation.json"),
        note="Projection flows all use identical physical mesh height 256 and common ports, units and NS protocol. Pressure is compared only on common pure blocks at projection resolution. MAC/kinetic readouts compare observed responses and selected masks, accounting for measured Q. Neither reference nor kinetic outlet/pressure are assumed equivalent.",
    )
    save(ROOT / "reports/g7_geometry_response.json", out)


if __name__ == "__main__":
    main()
