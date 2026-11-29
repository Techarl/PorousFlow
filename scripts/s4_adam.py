"""Restore the frozen Adam pilot JPEGs and build the geometry-only model projection."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import requests
from PIL import Image
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "data/metadata/adam_v2_selection.json"
STAGE = ROOT / "artifacts/adam-v2"
MANIFEST = ROOT / "data/metadata/adam_pilot_dataset.json"
ROWS = ROOT / "reports/adam_pilot_rows.json"
BC = "D2Q9-TRT-u8e-5-rho1-noslip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    contents = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"Existing manifest differs: {path}")
        return
    path.write_text(contents, encoding="utf-8")


def read_jpeg(item, fetch):
    path = STAGE / "original" / item["folder"] / item["filename"]
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        res = requests.get(item["url"], timeout=(15, 60))
        res.raise_for_status()
        if len(res.content) != item["size"] or digest(res.content) != item["sha256"]:
            raise ValueError(f"Release hash mismatch for {path}")
        path.write_bytes(res.content)
    data = path.read_bytes()
    if len(data) != item["size"] or digest(data) != item["sha256"]:
        raise ValueError(f"Release hash mismatch for {path}")
    return data


def geometry(data):
    with Image.open(io.BytesIO(data)) as image:
        a = np.asarray(image)
    channels = a.shape[2] if a.ndim == 3 else 1
    if channels != 1:
        if channels != 3 or np.ptp(a, axis=-1).any():
            raise ValueError("Missing verified grayscale interpretation")
        a = a[:, :, 0]
    if a.dtype != np.uint8 or a.shape != (128, 128):
        raise ValueError(f"Unexpected raw grid {a.shape} {a.dtype}")
    # Cartesian x follows the source image's columns. y increases up the image.
    solid = np.rot90(a >= 150, k=3)
    core = solid.repeat(2, axis=0).repeat(2, axis=1)
    field = np.pad(core, ((32, 32), (0, 0))).astype(np.float32)
    return solid, field, channels


def through(solid):
    # Nonperiodic walls; require a face-connected fluid path along x through the core.
    components, _ = label(~solid)
    left = set(components[0]) - {0}
    return bool(left.intersection(components[-1]))


def build(fetch):
    frozen = json.loads(SELECTION.read_bytes())
    rows, names, fields = [], [], []
    for i, item in enumerate(frozen["selection"]):
        name = item["folder"] + "/" + item["filename"]
        row = dict(
            **item,
            original_sample_id=name,
            attempt=i + 1,
            role="development_pilot",
            material_id=item["parent_id"],
            generator_family="unknown",
            generator_seed="unknown",
            slice_axis="unknown",
            slice_index="unknown",
            crop="none",
            native_CFD_labels="not ingested",
            solver_config_hash=None,
            target_transform_id=None,
            solver_status="not_run",
        )
        # Network/integrity failures are retriable acquisitions, never converted to valid arrays.
        data = read_jpeg(item, fetch)
        try:
            solid, field, channels = geometry(data)
        except ValueError as exc:
            row.update(import_status="format_failed", reason=str(exc), h5_row=None)
        else:
            connected = through(solid)
            core = field[32:-32].astype(bool)
            row.update(
                import_status="geometry_ready",
                reason=None,
                h5_row=len(fields),
                native_shape=list(solid.shape),
                jpeg_channels=channels,
                model_shape=list(field.shape),
                fill_semantics="intensity >= 150 is solid",
                flow_axis="image left to right, model +x",
                transforms="rotate clockwise to [x,y], repeat pixels 2x each axis, add 32 empty x-planes at each end",
                native_connected_x=connected,
                model_core_connected_x=through(core),
                pore_fraction=float((~solid).mean()),
                projected_fill_sha256=digest(field.tobytes()),
            )
            fields.append(field[None])
            names.append(name)
        rows.append(row)
    if not fields:
        raise ValueError("No usable pilot geometries")
    path = STAGE / "pilot.h5"
    if not path.exists():
        temp = STAGE / "pilot.tmp.h5"
        with h5py.File(temp, "w") as f:
            f.create_dataset(
                "input/fill",
                data=fields,
                compression="gzip",
                shuffle=True,
                track_times=False,
            )
            f.create_dataset(
                "name", data=names, dtype=h5py.string_dtype("utf-8"), track_times=False
            )
        temp.replace(path)
    with h5py.File(path) as f:
        if list(f["name"].asstr()[:]) != names or not np.array_equal(
            f["input/fill"][:], fields
        ):
            raise ValueError("Existing HDF5 does not match the frozen projected fields")
    write_json(
        ROWS,
        {
            "dataset": frozen["dataset"],
            "license": frozen["license"],
            "selection_hash": digest(SELECTION.read_bytes().replace(b"\r\n", b"\n")),
            "samples": rows,
        },
    )
    manifest = {
        "dataset_id": "adam-576dvrrsdx-v2-pilot16",
        "source": "https://doi.org/10.17632/576dvrrsdx.2",
        "role": "development_pilot",
        "h5_path": path.relative_to(ROOT).as_posix(),
        "sha256": digest(path.read_bytes()),
        "axes": ["row", "channel", "x", "y"],
        "fill_semantics": "solid_fraction",
        "flow_axis": "+x",
        "geometry_origin": "external",
        "bc": "unknown",
        "label": None,
        "counterfactual_requested_bc": BC,
        "native_fvm": "pressure-driven with periodic transverse boundaries in published code",
        "row_manifest": ROWS.relative_to(ROOT).as_posix(),
    }
    write_json(MANIFEST, manifest)
    print(
        f"{len(fields)} geometry rows, {len(rows)} frozen attempts, {path.stat().st_size} HDF5 bytes, SHA-256 {manifest['sha256']}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing release JPEGs listed in the frozen selection",
    )
    build(p.parse_args().fetch)
