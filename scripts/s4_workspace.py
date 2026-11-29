"""Manifest-driven geometry inspection; the CLI and UI share the same export."""

import json
import uuid

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from smoke import ROOT


def plot_fields(fill, pred, truth, bands, unit):
    arrays = [(fill, "Solid fill", "Greys", 0, 1)]
    lo = float(pred.min())
    hi = float(pred.max())
    if truth is not None:
        lo = min(lo, float(truth.min()))
        hi = max(hi, float(truth.max()))
    arrays.append((pred, "Prediction", "viridis", lo, max(hi, lo + 1e-9)))
    if truth is not None:
        err = pred - truth
        bound = max(float(np.max(abs(err))), 1e-9)
        arrays.extend(
            [
                (truth, "Reference", "viridis", lo, max(hi, lo + 1e-9)),
                (err, "Signed residual", "RdBu_r", -bound, bound),
            ]
        )
    fig, axes = plt.subplots(
        len(arrays) // 2, 2, figsize=(11, 3.8 * len(arrays) // 2), layout="constrained"
    )
    for ax, (a, title, cmap, vmin, vmax) in zip(axes.flat, arrays, strict=True):
        im = ax.imshow(
            a.T,
            origin="lower",
            interpolation="nearest",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
        )
        for key, pair in bands.items():
            color = "#e78623" if key == "domain" else "#c34f95"
            for left, right in pair:
                ax.axvspan(
                    left - 0.5,
                    right - 0.5,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=1.3,
                )
        ax.set(title=title, xlabel="Flow direction x (pixel)", ylabel="y")
        fig.colorbar(
            im,
            ax=ax,
            shrink=0.8,
            label="solid fraction" if title == "Solid fill" else unit,
        )
    return fig


def show():
    from s4_infer import read_artifact, read_data_manifest, run_export
    from s4_protocol import PROTOCOL, REGIONS, decode_density

    st.title("Registered geometries")
    meta = ROOT / "data/metadata"
    sources = [
        x
        for x in [meta / "s4_smooth.json", meta / "adam_pilot_dataset.json"]
        if x.exists()
    ]
    models = sorted((meta / "s4_models").glob("*.json"))
    a, b, c = st.columns([2, 2, 1])
    source = a.selectbox("Dataset manifest", sources, format_func=lambda x: x.stem)
    artifact = b.selectbox("Frozen checkpoint", models, format_func=lambda x: x.stem)
    device = c.selectbox(
        "Inference device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    )
    dataset = read_data_manifest(source)
    st.caption(f"{dataset['dataset_id']} · {dataset['role']} · {dataset['source']}")
    st.write(
        "Model output in Smooth square-root encoded density. Orange outlines mark the domain bands; magenta outlines mark the material planes."
    )
    key = source.stem + "/" + artifact.stem
    archived = json.loads(
        (ROOT / "reports/sprint4_index.json").read_text(encoding="utf-8-sig")
    ).get("exports", {})
    loc = st.session_state.get("s4_" + key, archived.get(key))
    if st.button("Evaluate and export all rows", type="primary"):
        with st.spinner("Checking the manifest and writing predictions"):
            out = ROOT / "artifacts" / ("s4-ui-" + uuid.uuid4().hex[:10])
            run_export(artifact, source, out, device=device)
            loc = str(out)
            st.session_state["s4_" + key] = loc
    if not loc or not (ROOT / loc / "summary.json").exists():
        st.info("Evaluate this pair to inspect its fields and readouts.")
        return
    out = ROOT / loc
    df = pd.read_parquet(out / "index.parquet")
    st.caption(f"{len(df)} rows · {out}")
    if dataset.get("row_manifest"):
        metadata = json.loads(
            (ROOT / dataset["row_manifest"]).read_text(encoding="utf-8-sig")
        )
        provenance = pd.DataFrame(metadata["samples"])[
            ["h5_row", "parent_id", "folder"]
        ]
        df = df.drop(columns=["parent_id", "folder"], errors="ignore").merge(
            provenance, left_on="row", right_on="h5_row", validate="one_to_one"
        )
        parent = st.selectbox(
            "Parent material", ["All", *sorted(df.parent_id.unique())]
        )
        if parent != "All":
            df = df[df.parent_id == parent]
    statuses = ["All", *sorted(df.physics_status.dropna().unique())]
    state = st.selectbox("Physical comparability", statuses)
    if state != "All":
        df = df[df.physics_status == state]
    issues = [k for k in df if "fraction" in k or "below_zero" in k or "above_one" in k]
    flags = [k for k in issues if pd.api.types.is_numeric_dtype(df[k])]
    anomaly = st.selectbox("Prediction range flag", ["All", *flags])
    if anomaly != "All":
        df = df[df[anomaly] > 0]
    errors = [
        k
        for k in (
            "raw_encoded_rmse",
            "pressure_drop_lattice_ae",
            "material_pressure_drop_lattice_ae",
        )
        if k in df and df[k].notna().any()
    ]
    sort = st.selectbox("Order samples", ["Row", *errors])
    if sort != "Row":
        df = df.sort_values(sort, ascending=False, kind="stable")
        st.bar_chart(df.set_index("row")[[sort]], height=160)
    if df.empty:
        st.info("No samples match these filters.")
        return
    selected = st.selectbox(
        "Geometry",
        list(df.row),
        format_func=lambda i: f"{i} · {df.loc[df.row == i, 'name'].iloc[0]}",
    )
    row = df[df.row == selected].iloc[0]
    with (
        h5py.File(dataset["h5_path"], "r") as f,
        h5py.File(out / "predictions.h5", "r") as p,
    ):
        model = read_artifact(artifact)
        label = (
            dataset["label"] if row.evaluation_status == "labeled_comparable" else None
        )
        encoded_comparable = label is None or (
            label["quantity"] == "encoded_density"
            and label.get("transform_id") == model["target_transform_id"]
            and label.get("bounds") == model["source_bounds"]
        )
        choices = (["Encoded density"] if encoded_comparable else []) + [
            "Lattice density",
            "Lattice gauge pressure",
        ]
        space = st.selectbox("Field quantity", choices)
        y = None if label is None else f[label["path"]][selected, 0]
        pred = p["prediction"][selected, 0]
        if st.checkbox("Inspect negative encoded predictions"):
            from s5a_diagnostics import range_figure

            inspection = range_figure(f["input/fill"][selected, 0], pred, model)
            st.pyplot(inspection)
            plt.close(inspection)
        if space != "Encoded density":
            pred = decode_density(
                pred, model["source_bounds"], model["target_transform_id"]
            )
            if label is not None and label["quantity"] == "encoded_density":
                y = decode_density(y, label["bounds"], label["transform_id"])
            if space == "Lattice gauge pressure":
                base = PROTOCOL["gauge_reference_density"]
                factor = PROTOCOL["lattice_cs_squared"]
                pred = (pred - base) * factor
                if y is not None:
                    y = (y - base) * factor
        fig = plot_fields(f["input/fill"][selected, 0], pred, y, REGIONS, space)
        st.pyplot(fig)
        plt.close(fig)
    st.caption(
        str(row.get("physics_status", ""))
        + " · "
        + str(row.get("evaluation_status", ""))
    )
    cols = st.columns(3)
    for col, (field, label) in zip(
        cols,
        [
            ("density_difference_lattice", "Domain Δρ (lattice)"),
            ("pressure_drop_lattice", "Domain Δp (lattice)"),
            ("material_pressure_drop_lattice", "Material Δp (lattice)"),
        ],
        strict=True,
    ):
        v = row.get(field)
        col.metric(label, f"{v:.6g}" if pd.notna(v) else "Unavailable")
    st.caption(
        "Pa requires physical calibration. Permeability also requires matched flow, viscosity, length, cross-section and a verified Darcy regime."
    )
    family = artifact.stem.split("-")[0]
    diagnostics = (
        ROOT
        / "reports/sprint4"
        / (
            "pilot_disagreement.parquet"
            if dataset["geometry_origin"] == "external"
            else family + ".parquet"
        )
    )
    if diagnostics.exists():
        diag = pd.read_parquet(diagnostics)
        matched = diag[
            (diag.family == family)
            & (diag.row == selected)
            & (diag.name == row["name"])
        ]
        if "member" in matched:
            matched = matched[matched.member == "ensemble"]
        if len(matched) == 1:
            d = matched.iloc[0]
            st.caption(
                f"Three frozen {family} members · uncalibrated disagreement · "
                f"encoded field RMS spread {d.encoded_field_spread:.5g} · "
                f"domain drop SD {d.drop_spread:.5g} lattice pressure"
            )
    st.dataframe(df, hide_index=True)
    for col, filename in zip(
        st.columns(3), ["index.csv", "index.parquet", "summary.json"], strict=True
    ):
        path = out / filename
        col.download_button(filename, path.read_bytes(), file_name=filename)
    st.code(str(out / "predictions.h5"))
    if st.checkbox("Prepare HDF5 download"):
        st.download_button(
            "Download prediction fields",
            (out / "predictions.h5").read_bytes(),
            file_name="predictions.h5",
        )
