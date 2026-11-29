"""Describe native Adam development slices on four explicit pixel-link graphs."""

import json

import numpy as np
from s4_adam import ROOT, SELECTION, geometry, read_jpeg
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label


def link_graph(fluid, neighbors, periodic_y):
    """Components, x-spanning components, and spanning fraction of all fluid cells."""
    if neighbors not in (4, 8):
        raise ValueError("Expected 4 or 8 neighbors")
    labels, count = label(
        fluid, generate_binary_structure(2, 1 if neighbors == 4 else 2)
    )
    parent = list(range(count + 1))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if periodic_y:
        for dx in (0,) if neighbors == 4 else (-1, 0, 1):
            start, end = max(0, -dx), min(len(fluid), len(fluid) - dx)
            for a, b in zip(labels[start:end, 0], labels[start + dx : end + dx, -1]):
                if a and b:
                    parent[root(a)] = root(b)
    merged = np.asarray([root(i) for i in range(count + 1)])[labels]
    spanning = (set(merged[0]) & set(merged[-1])) - {0}
    return {
        "components": len(set(np.unique(merged)) - {0}),
        "spanning_components": len(spanning),
        "spanning_fluid_fraction": float(
            np.isin(merged, list(spanning)).sum() / max(1, fluid.sum())
        ),
    }


def periodic_clearance(fluid):
    """Center-to-nearest-solid-center distance, x open and y periodic."""
    if fluid.all():
        raise ValueError("Clearance undefined without a solid pixel")
    ny = fluid.shape[1]
    return distance_transform_edt(np.tile(fluid, (1, 3)))[:, ny : 2 * ny]


def widest_path(clearance):
    """Largest minimum clearance along a four-link, y-periodic left-to-right path."""
    values = np.unique(clearance[clearance > 0])
    lo, hi = 0, len(values)
    while lo < hi:
        mid = (lo + hi) // 2
        if link_graph(clearance >= values[mid], 4, True)["spanning_components"]:
            lo = mid + 1
        else:
            hi = mid
    return float(values[lo - 1]) if lo else None


def describe(item):
    solid, _, _ = geometry(read_jpeg(item, fetch=False))
    fluid = ~solid
    distance = periodic_clearance(fluid)
    graphs = {
        f"{n}_{bc}": link_graph(fluid, n, bc == "periodic_y")
        for n in (4, 8)
        for bc in ("closed_y", "periodic_y")
    }
    return {
        "sample_id": item["folder"] + "/" + item["filename"],
        "parent_id": item["parent_id"],
        "geometry_sha256": item["sha256"],
        "native_shape_xy": list(fluid.shape),
        "fluid_fraction": float(fluid.mean()),
        "graphs": graphs,
        "clearance_p10_p50_p90_px": np.quantile(
            distance[fluid], [0.1, 0.5, 0.9]
        ).tolist(),
        "widest_4_link_periodic_y_clearance_px": widest_path(distance),
        "interface_faces_x": int(np.count_nonzero(np.diff(fluid, axis=0))),
        "interface_faces_y_periodic": int(
            np.count_nonzero(fluid != np.roll(fluid, 1, axis=1))
        ),
    }


if __name__ == "__main__":
    inputs = json.loads(SELECTION.read_bytes())["selection"]
    report = {
        "schema": "adam-native-geometry-v1",
        "role": "development_pilot",
        "convention": "128x128 native core, +x right, +y up, grayscale <150 fluid, open x ends",
        "graph": "4 uses faces; 8 permits diagonal fluid endpoints, including corner-only contacts. "
        "Closed y forbids links outside the core. Graphs describe the mask before solver preprocessing.",
        "clearance": "Euclidean distance in native pixels between centers of fluid and solid cells. "
        "Widest path is a bottleneck radius proxy, without subpixel wall correction.",
        "rows": [describe(item) for item in inputs],
    }
    (ROOT / "reports/adam_native_geometry.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
