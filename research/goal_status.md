# Unified 2D geometry-generalization study

Start 2026-11-29 12:58:57 +08:00 from reviewed, clean main `c31e20c`. Elapsed deadline 2026-11-30 00:58:57 +08:00. The execution section authorizes 24 cumulative CPU solver process-hours including at most 6 hours for reference feasibility, at most 2 simultaneous solver processes, 8 serial GPU job-hours and 20 GiB each for new downloads and new artifacts. The accompanying commentary gives a more conservative 12 CPU-hour example. Aim to fit the smaller allowance where measured costs permit. All jobs are local.

| Work | Evidence at start | Next measurement |
|---|---|---|
| Numerical reference | Two analytic velocity-driven channels passed and a reduced obstacle met the preregistered terminal time window. [Prior review](../reports/s5b_research_review.md) | Register low-drive and spatial sensitivity, inclusive flux/mass checks, and per-case gating. |
| Geometry pool | Sixteen published material slices were inspected as development data. Their FVM labels remain a separate protocol. | Inspect public synthetic families, duplicate/lineage groups, actual connectivity and porosity overlap. Freeze the panel after reference timing. |
| Pressure representation | Existing centered POD uses the full Smooth square-root encoded field. | Estimate an observed-fluid pressure decomposition and the relation to drop amplitude before and after trend removal. |
| Model comparison | Historical Smooth baselines are independent of this benchmark. | Fit paired input/loss ablations, tuned multiscale CNN and predictive baselines using train/development only; freeze selection before locked evaluation. |
| Decision | No unified-label training or test outcomes yet. | Compare field and drop errors by held-out geometry and family, numerical sensitivity, reliability ranking and cost. |

At launch the job counters for this goal are zero. Six historical checkpoints, original data and prior publications remain registered at their existing hashes. The study will track benchmark v1 at a fixed discrete resolution when grid sensitivity prevents a continuum interpretation. Cost updates are based on worker ledgers.

## Qualification and labeling

Updated 2026-11-29T13:15+08:00. The actual panel is frozen at 251 attempts from 203 conservative groups: 126 train, 17 development, 35 same-family test, 35 porosity-matched Voronoi test, 22 same-family porosity extrapolation and 16 previously inspected material slices. Three QSGS controls passed all nine production/half-drive/refinement checks. Maximum half-drive normalized field change is 0.094%; grid refinement changed pressure drop by 46–54%. The learning claim is restricted to the 40 × 32 discrete problem. [Reference](../reports/g6_reference.md) · [Pool and split](../reports/g6_geometry_pool.md)

The queue has 50 terminal production attempts at this update; completed CPU solve process time across probe, validation and production is 0.249 h. Two fixed Smooth scalar models and the independent fluid-only POD study are complete. SDF reduced historical development ridge drop MAE by 22.4%. The new study's three-seed comparisons and untouched test scores are still pending. Next, after all training/development workers report, fit the sealed comparison; use held-out outcomes only after model selection. [Historical diagnostics and fits](../reports/g6_smooth_pressure_modes.md) · [Selection rules](g6_model_comparison.md)
