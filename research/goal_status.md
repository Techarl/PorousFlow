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
