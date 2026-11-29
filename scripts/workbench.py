"""Streamlit workbench for local Sandstone experiments. Run with streamlit run."""

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from g6_workspace import show as geometry_generalization
from inference import checkpoint_path, export_batch, model_for, predict_fields
from model_catalog import MODELS, benchmark_rows
from smoke import ROOT
from s4_workspace import show as registered_geometries

DATA = ROOT / "data/raw/smooth_validation_2D.h5"
st.set_page_config(page_title="PorousFlow", layout="wide")


def select_model(key):
    model = st.selectbox("Model", list(MODELS), key=key + "model")
    member = MODELS[model]
    choices = ["pod_mlp"] if model == "POD + MLP" else ["latest", "best"]
    checkpoint = st.selectbox(
        "Checkpoint",
        choices,
        key=key + "checkpoint",
        help="Best minimizes weighted validation MSE. Latest is the final epoch.",
    )
    device = st.selectbox(
        "Device",
        (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]),
        key=key + "device",
    )
    return member, checkpoint, device


def lab():
    st.title("Research lab")
    st.caption(
        "Official Smooth validation · 100 geometries · final checkpoint, seed 42"
    )
    table = pd.DataFrame(benchmark_rows())
    st.dataframe(
        table.drop(columns=["Member", "Evaluation"]).style.format(
            {
                "Field RMSE": "{:.5f}",
                "Field MAE": "{:.5f}",
                "Latency (ms)": "{:.2f}",
                "State (MiB)": "{:.2f}",
                "Parameters": "{:,}",
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Latency is a warm batch-one GPU forward pass. POD uses the earlier timing session and a 30-epoch coefficient fit. Its state includes the spatial basis."
    )
    import altair as alt

    plot = (
        alt.Chart(table)
        .mark_circle(opacity=0.8)
        .encode(
            x=alt.X("Latency (ms):Q", scale=alt.Scale(zero=False)),
            y=alt.Y("Field RMSE:Q", scale=alt.Scale(zero=False)),
            size=alt.Size(
                "State (MiB):Q", scale=alt.Scale(type="sqrt", range=[80, 1000])
            ),
            color=alt.Color("Model:N", scale=alt.Scale(scheme="tableau10")),
            tooltip=["Model", "Field RMSE", "Latency (ms)", "State (MiB)"],
        )
    )
    st.altair_chart(plot, width="stretch")

    with st.expander("Checkpoint and evaluation records"):
        st.dataframe(table[["Model", "Member", "Evaluation"]], hide_index=True)


def fields_figure(x, y, p):
    residual = p - y
    bound = max(float(np.max(abs(residual))), 1e-9)
    low = min(float(y.min()), float(p.min()))
    high = max(float(y.max()), float(p.max()), low + 1e-9)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (field, title, cmap, lo, hi) in zip(
        axes.flat,
        [
            (x, "Solid fill", "Greys", 0, 1),
            (y, "Reference · encoded", "viridis", low, high),
            (residual, "Prediction − reference", "RdBu_r", -bound, bound),
            (p, "Prediction · encoded", "viridis", low, high),
        ],
        strict=True,
    ):
        im = ax.imshow(
            field.T,
            origin="lower",
            vmin=lo,
            vmax=hi,
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set(title=title, xlabel="Flow direction x (stored pixels)", ylabel="y")
        fig.colorbar(im, ax=ax, shrink=0.78)
    return fig


@st.cache_resource(max_entries=2)
def cached_model(member, checkpoint, device, modified_ns):
    return model_for(member, checkpoint, device)


def explorer():
    st.title("Flow field explorer")
    st.caption(
        "Official Smooth validation · common reference and prediction scale · signed residual"
    )
    member, checkpoint, device = select_model("explorer")
    with h5py.File(DATA, "r") as f:
        i = st.number_input("Validation row", 0, len(f["name"]) - 1, 0)
        st.caption(f["name"].asstr()[i])
        x = f["input/fill"][i]
        y = f["output/p"][i, 0]
    path = checkpoint_path(member, checkpoint)
    net = cached_model(member, checkpoint, device, path.stat().st_mtime_ns)
    p = predict_fields(net, x[None], device)[0, 0]
    fig = fields_figure(x[0], y, p)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Encoded field RMSE {np.sqrt(np.mean((y - p) ** 2)):.5f} · {member}")


def batch_page():
    st.title("Batch inference")
    st.caption(
        "Supply Smooth-compatible solid fill in /input/fill with shape [N, 1, 320, 256]. Optional /output/p supplies encoded reference fields."
    )
    member, checkpoint, device = select_model("batch")
    kind = st.radio("Geometry source", ["Local HDF5", "Upload HDF5"], horizontal=True)
    source = (
        st.text_input("HDF5 path on this computer", str(DATA))
        if kind == "Local HDF5"
        else st.file_uploader("HDF5 geometry", type=["h5", "hdf5"])
    )
    limit = st.number_input("Maximum rows (0 processes all)", min_value=0, value=4)
    if st.button("Run batch", type="primary", disabled=not source):
        with st.spinner("Predicting and saving fields"):
            if kind == "Upload HDF5":
                source.seek(0)
            out = export_batch(
                source,
                member,
                checkpoint,
                device,
                limit=limit or None,
                source_name=source.name if kind == "Upload HDF5" else None,
            )
            st.session_state["last_batch"] = str(out)
    if "last_batch" in st.session_state:
        out = Path(st.session_state["last_batch"])
        meta = json.loads((out / "metadata.json").read_text())
        st.subheader("Last completed batch")
        st.caption(f"{meta['member']} · {meta['rows']} rows · {meta['device']}")
        st.code(str(out))
        st.write(
            "predictions.h5 contains the encoded fields. index.parquet contains row metadata and any reference-based errors."
        )
        st.dataframe(pd.read_parquet(out / "index.parquet").head(100), hide_index=True)


def tracking():
    from mlflow import MlflowClient

    st.title("Experiment management")
    db = ROOT / "artifacts/tracking/runs.db"
    if not db.exists():
        st.info(
            "The local MLflow database is empty. Import a completed training run with scripts/record_run.py."
        )
        return
    client = MlflowClient(tracking_uri="sqlite:///" + db.as_posix())
    experiments = {
        e.name: e.experiment_id
        for e in client.search_experiments()
        if e.name != "Default"
    }
    if not experiments:
        st.info("No tracked experiments yet.")
        return
    experiment = st.selectbox("Experiment", list(experiments))
    runs = client.search_runs(
        [experiments[experiment]], max_results=1000, order_by=["start_time DESC"]
    )
    if not runs:
        st.info("No runs in this experiment.")
        return
    by_id = {r.info.run_id: r for r in runs}
    selected = st.selectbox(
        "Tracked run",
        list(by_id),
        format_func=lambda k: by_id[k].data.tags.get("source", k) + " · " + k[:8],
    )
    r = by_id[selected]
    st.caption(f"{r.info.status} · {selected}")
    st.write("Training or evaluation commit")
    st.code(r.data.tags.get("commit", "Not recorded"))
    st.write("Checkpoint or source run")
    st.code(
        r.data.tags.get("checkpoint_relative_path")
        or r.data.tags.get("source_checkpoint_run")
        or r.data.tags.get("source", "Not recorded")
    )
    a, b = st.columns(2)
    a.subheader("Parameters")
    a.dataframe(
        pd.DataFrame(list(r.data.params.items()), columns=["Name", "Value"]),
        hide_index=True,
    )
    b.subheader("Latest metrics")
    b.dataframe(
        pd.DataFrame(list(r.data.metrics.items()), columns=["Metric", "Value"]),
        hide_index=True,
    )


st.sidebar.title("PorousFlow")
pages = {
    "Research lab": lab,
    "Registered geometries": registered_geometries,
    "Geometry generalization": geometry_generalization,
    "Flow field explorer": explorer,
    "Batch inference": batch_page,
    "Experiment management": tracking,
}
page = st.sidebar.radio("Workspace", list(pages))
try:
    pages[page]()
except (FileNotFoundError, KeyError, OSError, ValueError, RuntimeError) as exc:
    st.error(str(exc))
