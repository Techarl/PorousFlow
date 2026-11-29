"""Run the original kinetic worker on a native-pixel domain; one process per job."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import g6_reference as kinetic
import numpy as np
from scipy.ndimage import label

ROOT = kinetic.ROOT
SPEC = ROOT / "data/metadata/g7_native_trt_protocol.json"


def native_domain(core, scale):
    if core.shape != (128, 128) or core.dtype != np.bool_ or scale % 4:
        raise ValueError(
            "Expected native 128x128 Boolean mask and integer pixel replication"
        )
    f = scale // 4
    labels, _ = label(~core)
    through = bool((set(labels[0]) & set(labels[-1])) - {0})
    solid = np.pad(core, ((16, 16), (0, 0))).repeat(f, 0).repeat(f, 1)
    groups, _ = label(~solid, np.ones((3, 3), bool))
    active = np.isin(groups, list((set(groups[0]) | set(groups[-1])) - {0}))
    return solid, active, through


def fingerprint():
    return {
        **kinetic.fingerprint(),
        SPEC.name: kinetic.sha_text(SPEC),
        Path(__file__).name: kinetic.sha_text(Path(__file__)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    args = p.parse_args()
    j = json.loads(args.job.read_bytes())
    out = args.job.parent
    scale = j["H"] // 32
    # Only replace the geometry constructor in this isolated one-job process.
    # All kernels, gates, time scaling, link measurements and stopping logic
    # execute in the archived reference worker verbatim.
    with patch.object(kinetic, "domain", native_domain):
        d = kinetic.solve(j["row"], scale, 1.0, out)
    d["code_and_protocol_sha256_lf"] = fingerprint()
    d["H"] = j["H"]
    d["kinetic_status"] = d["status"]
    if d["fields_sha256"]:
        with np.load(out / "fields.npz", allow_pickle=False) as raw:
            f = scale // 4

            def restrict(a):
                return a.reshape(160, f, 128, f, *a.shape[2:]).mean((1, 3))

            active = raw["active"]
            pressure = raw["pressure"] * scale**2
            volume_x = np.where(active, raw["velocity"][:, :, 0], 0.0).sum(1)
            q_face = (
                float(raw["face_mass_flux"][-1]) / kinetic.base.CFG["solver"]["rho_out"]
            )
            q_tap = float(volume_x[37 * scale : 39 * scale].mean())
            dp = float(
                pressure[scale : 3 * scale].mean()
                - pressure[37 * scale : 39 * scale].mean()
            )
            phi = float(np.max(abs(raw["rho"][active] - 1)) * scale**2)
            mach = float(
                np.max(np.linalg.norm(raw["velocity"][active], axis=1))
                * np.sqrt(3)
                * scale
            )
            vel = np.where(active[:, :, None], raw["velocity"] * scale, 0.0)
            common = out / "common_fields.npz"
            np.savez_compressed(
                common,
                pressure=restrict(pressure),
                velocity=restrict(vel),
                solid=raw["solid"][::f, ::f],
                active=active[::f, ::f],
                Q_center=volume_x,
                Q_mass_faces=raw["face_mass_flux"],
            )
            d.update(
                Q=q_face,
                Q_center_downstream_tap=q_tap,
                Q_command=32e-6,
                drop=dp,
                R=dp / q_face if q_face > 0 else None,
                R_center=dp / q_tap if q_tap > 0 else None,
                common_equivalent_density_excursion=phi,
                common_mach=mach,
                common_fields_sha256=kinetic.base.sha(common),
            )
            if d["kinetic_status"] == "passed":
                d["status"] = (
                    "passed"
                    if phi < 0.01
                    and mach < 0.03
                    and 0 < q_face
                    and 0 < q_tap
                    and 0 < dp
                    else "common_drive_gates_failed"
                )
    kinetic.base.save(out / "worker.json", d)


if __name__ == "__main__":
    main()
