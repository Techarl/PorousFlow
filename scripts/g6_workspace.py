"""Inspect the sealed fixed-grid study using the same verified exports as the batch CLI."""

import json

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from g6_export import StudyExport
from g6_models import DOWN, REPORT, UP, sha


@st.cache_resource(max_entries=4)
def load_member(model, seed, evaluation_hash):
    return StudyExport(model, seed)


def show():
    st.header("Geometry generalization")
    path = REPORT / "evaluation.json"
    if not path.is_file():
        st.info("The completed evaluation is required to view benchmark predictions.")
        return
    seal = json.loads((REPORT / "selection.json").read_bytes())
    col1, col2 = st.columns(2)
    model = col1.selectbox(
        "Predictor", list(dict.fromkeys(m["model"] for m in seal["members"]))
    )
    seed = col2.selectbox(
        "Training seed", [m["seed"] for m in seal["members"] if m["model"] == model]
    )
    job = load_member(model, seed, sha(path))
    split = st.selectbox("Evaluation population", job.rows.population.unique().tolist())
    rows = job.rows[job.rows.population == split]
    metric = st.selectbox(
        "Order cases",
        ["drop_abs_error"] if model == "scalar" else ["drop_abs_error", "core_rmse"],
    )
    rows = rows.sort_values([metric, "sample_id"], ascending=[False, True])
    ids = rows.sample_id.tolist()
    key = st.selectbox("Case", ids)
    result = job.case(key)
    col1, col2, col3 = st.columns(3)
    col1.metric("Reference Δp (lattice)", f"{result['reference_drop']:.3g}")
    col2.metric("Predicted Δp (lattice)", f"{result['predicted_drop']:.3g}")
    col3.metric(
        "Signed error (lattice)",
        f"{result['predicted_drop'] - result['reference_drop']:.3g}",
    )
    mask = ~result["active"].T
    observed = np.ma.array(result["pressure"].T, mask=mask)
    panels = [("Solid mask", result["solid"].T, "gray_r", (0, 1))]
    if model == "scalar":
        panels.append(
            (
                "Reference pressure",
                observed,
                "viridis",
                (observed.min(), observed.max()),
            )
        )
    else:
        pred = np.ma.array(result["prediction"].T, mask=mask)
        limits = min(observed.min(), pred.min()), max(observed.max(), pred.max())
        bound = max(float(abs(pred - observed).max()), 1e-16)
        panels.extend(
            [
                ("Reference pressure", observed, "viridis", limits),
                ("Predicted pressure", pred, "viridis", limits),
                ("Predicted − reference", pred - observed, "RdBu_r", (-bound, bound)),
            ]
        )
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.4 * len(panels), 3), constrained_layout=True
    )
    for ax, (title, field, cmap, limits) in zip(axes, panels):
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad("#dddddd")
        image = ax.imshow(
            field, origin="lower", cmap=palette, vmin=limits[0], vmax=limits[1]
        )
        if title != "Solid mask":
            fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.8)
        for band in (UP, DOWN):
            ax.axvspan(
                band.start - 0.5, band.stop - 0.5, fc="none", ec="#df842d", lw=0.8
            )
        ax.set_title(title)
        ax.set_xlabel("x (cell)")
    axes[0].set_ylabel("y (cell)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Orange outlines mark the two pressure taps. Fields use lattice pressure relative to the outlet tap. Gray cells are outside the active pressure mask."
    )
    if st.button("Recompute this case on CPU"):
        with st.spinner("Running the selected checkpoint"):
            live = job.verify_live(key)
        st.metric(
            "Max absolute CPU/export difference", f"{live['max_abs_difference']:.3g}"
        )
    st.dataframe(
        rows[["sample_id", "family", "porosity", "drop_true", "drop_pred", metric]],
        hide_index=True,
    )
    st.download_button(
        "Download population metrics",
        job.csv(ids),
        f"{model}-{seed}-metrics.csv",
        "text/csv",
    )
    if st.checkbox("Prepare population fields"):
        st.download_button(
            "Download population HDF5",
            job.hdf(ids),
            f"{model}-{seed}-fields.h5",
            "application/x-hdf5",
        )
