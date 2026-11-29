# Sprint 5A — external validation feasibility

**The historical Smooth protocol remains unrecovered.** The search found a Boolean-fill preprocessing variant and a later 3D obstacle fix, but no authenticated native files or 2D solver patch for Smooth ID 26. The previous geometry measurements remain solid IoU 0.94271 (required ≥0.99) and mean fill error 0.03783 (required ≤0.003). No new geometry gate was scored. Source solver trials and external solver jobs started this sprint: zero each. Comparable external field errors, pressure-drop errors and relative degradation remain unmeasured. [Recovery ledger](../research/source_artifact_recovery.md) · [Source gate](s4_solver_bridge.md)

## Location of negative predictions

Used all 16 frozen geometries and all six epoch-50 predictions. The four disjoint regions cover every pixel. Buffers are x<32 or x≥288. Inside the core, a pore pixel sharing an edge with solid belongs to the adjacent-pore region. Each percentage below divides negative pixels by all pixels **in that region**, pooled over the eight equal-size slices from one parent. Overall percentages use the full stored grid.

| Compact seed 42 | Full grid | Buffers | Core solid | Core adjacent pore | Core other pore |
|---|---:|---:|---:|---:|---:|
| Aluminum foam | 1.07% | 4.47% | 0.19% | 0.38% | 0.23% |
| Carbon electrode | 12.48% | 20.92% | 9.95% | 12.19% | 10.37% |

Of the 7,040 negative pixels on foam, 83.20% lie in the buffers. On carbon, 33.52% of 81,793 negatives lie in the buffers and 44.97% in the non-adjacent core pores. The carbon effect therefore extends well into the material. Across both parents the compact negative counts for seeds 42/43/44 were 88,833 / 28,871 / 37,633. All three standard members had zero negative pixels on these slices. The sign check detects violation of the encoding range. Its relationship to external physical error is unknown. [Counts for every row, member and region](s5a_negative_regions.csv)

Each example uses the first registered row of its parent, chosen by row order. Panels show geometry, raw prediction, sign mask and density after the released inverse clips negative encoded values to zero. Dashed lines bound the material core. Continuous colors are scaled per panel.

![Aluminum foam, compact seed 42](figures/s5a_aluminum_foam_CT.png)

![Carbon electrode, compact seed 42](figures/s5a_carbon_electrode_reconstruction.png)

## Pressure-drop diagnostics

Median predicted domain drops across eight slices per parent, in lattice pressure units. Ensemble spread is the median across slices of the population SD of the three member drops on each slice.

| Member or diagnostic | Foam | Carbon |
|---|---:|---:|
| Standard 42 | 0.001361 | 0.001063 |
| Standard 43 | 0.003120 | 0.001589 |
| Standard 44 | 0.001686 | 0.001138 |
| Compact 42 | 0.000772 | 0.000490 |
| Compact 43 | 0.000888 | 0.000752 |
| Compact 44 | 0.001151 | 0.000611 |
| Standard ensemble spread | 0.000742 | 0.000233 |
| Compact ensemble spread | 0.000190 | 0.000148 |

The compact ensemble has less drop spread on both parents while its members produce more out-of-range pixels. Neither observation supplies an accuracy ranking. On the labeled Smooth development set, the archived ensemble domain-drop MAEs were 0.0007788 (standard) and 0.0012101 (compact). Source-protocol encoded density, lattice density, gauge pressure and lattice drops are supported. SI pressure lacks a calibration and Darcy permeability also requires matched flux, viscosity, dimensions and flow-regime evidence. [Physical definitions](../research/physical_semantics.md) · [Member and ensemble data](sprint4)

## Reproduce and inspect

From the repository root with the porousflow environment and the authenticated Sprint 4 artifacts:

```powershell
python scripts/s4_verify_results.py
python scripts/s5a_diagnostics.py
python -m pytest -q tests
python scripts/s4_ui_check.py
python -m streamlit run scripts/workbench.py --server.address 127.0.0.1
```

Select **Registered geometries**, then **Inspect negative encoded predictions**. The same four-panel function renders the report and UI. The existing field quantity and pressure-drop controls remain available. Verified six checkpoint hashes, twelve export sets, and 96 external member–geometry predictions. Independent batch and ensemble paths agreed on all stored source member fields. Streamlit checks exercised both datasets with the inspection enabled. All 24 tests passed. Analyses used archived predictions on local CPU. The recovery mirror, API caches and search files occupied approximately 17 MiB at inspection. No training or paid compute was used.

**Decision.** A native artifact handoff could reopen the original bridge. If that material cannot be supplied, the next scientific decision is whether to authorize an independent LBM reference problem and source-like controls. A bounded timing trial and parent-held-out evaluation are specified in the [benchmark proposal](../research/independent_lbm_benchmark_proposal.md).
