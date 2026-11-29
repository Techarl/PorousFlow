# Frozen FNO results on Smooth and the Adam development pilot

The official development file has 100 rows. Each individual predictor uses the final epoch 50 after fitting 798 Smooth rows. The table below gives the arithmetic mean and sample SD over three initialization and shuffle seeds. It uses one validation population.

| Capacity | Encoded field RMSE | Domain drop MAE | Material drop MAE |
| --- | --- | --- | --- |
| standard | 0.0241181 ± 0.0012850 | 0.0007929 ± 0.0000658 | 0.0006715 ± 0.0000357 |
| compact | 0.0356445 ± 0.0004033 | 0.0012246 ± 0.0000351 | 0.0011255 ± 0.0000127 |

## Members and ensembles

Domain bands use x=0…11 and 308…319. Material planes use x=32 and 287. Each tap uses fluid-fraction weights and the upstream-minus-downstream sign. Gauge relative L2 uses density relative to one. The correlation and worst-ten overlap compare per-row encoded RMSE with absolute domain drop error. Inference state MiB excludes optimizer state.

| Capacity | Member | Encoded RMSE | Gauge rel. L2 | Domain MAE | Material MAE | Field/drop ρ | Worst-ten overlap | State MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standard | standard-42 | 0.02343 | 0.1226 | 0.0007333 | 0.0006366 | 0.770 | 8 | 160.03 |
| standard | standard-43 | 0.02560 | 0.1473 | 0.0008635 | 0.0007080 | 0.649 | 8 | 160.03 |
| standard | standard-44 | 0.02332 | 0.1279 | 0.0007818 | 0.0006700 | 0.716 | 8 | 160.03 |
| standard | ensemble | 0.02328 | 0.1236 | 0.0007788 | 0.0006554 | 0.767 | 8 | three members |
| compact | compact-42 | 0.03609 | 0.2214 | 0.0012075 | 0.0011365 | 0.865 | 6 | 2.03 |
| compact | compact-43 | 0.03531 | 0.2140 | 0.0012013 | 0.0011116 | 0.843 | 6 | 2.03 |
| compact | compact-44 | 0.03553 | 0.2128 | 0.0012650 | 0.0011285 | 0.856 | 7 | 2.03 |
| compact | ensemble | 0.03450 | 0.2050 | 0.0012101 | 0.0011132 | 0.901 | 6 | three members |

Each ensemble row scores the arithmetic mean in the indicated space. Member fields are decoded before averaging density. The local ensemble HDF5 also contains the mean encoded field and its separate decoded result. The following are differences between the two orders, averaged over rows.

| Capacity | Absolute domain drop difference | Density RMSE between orders |
| --- | --- | --- |
| standard | 1.5850516e-06 | 5.9948755e-06 |
| compact | 2.7979092e-06 | 1.18136e-05 |

![Per-geometry field and drop errors](figures/s4_field_drop.png)

| Capacity | Selection | Released geometry | Field rank | Drop rank | Field RMSE | Absolute domain drop error |
| --- | --- | --- | --- | --- | --- | --- |
| standard | largest domain drop error | 2D_porous_4_01500000.vti | 1 | 1 | 0.11249 | 0.0106452 |
| standard | largest field RMSE | 2D_porous_4_01500000.vti | 1 | 1 | 0.11249 | 0.0106452 |
| compact | largest domain drop error | 2D_porous_4_01500000.vti | 6 | 1 | 0.07002 | 0.0088628 |
| compact | largest field RMSE | 2D_porous_405_00740000.vti | 1 | 4 | 0.09778 | 0.0066670 |

Ranks are within the same 100 Smooth development geometries, largest error first. Each pair of rows identifies cases one would prioritize under each loss.

## Disagreement

Each diagnostic uses three final members, population SD and frozen descending top-decile ranks. Field spread is spatial RMS of pointwise SD over all stored pixels. Drop spread is SD of the three member drops. Top-ten overlap has an expected value of one under independent random rankings. Positive correlation alone does not establish a safe deployment threshold.

| Capacity | Score and error | Spearman ρ | Top overlap |
| --- | --- | --- | --- |
| standard | encoded_spread_vs_encoded_rmse | 0.361 | 4/10 |
| standard | gauge_spread_vs_gauge_error | 0.693 | 6/10 |
| standard | drop_spread_vs_drop_error | 0.372 | 6/10 |
| compact | encoded_spread_vs_encoded_rmse | 0.241 | 3/10 |
| compact | gauge_spread_vs_gauge_error | 0.674 | 5/10 |
| compact | drop_spread_vs_drop_error | 0.424 | 4/10 |

## External geometry-only readouts

Each entry summarizes predictions on slices of one documented parent, using the frozen source model and source bounds. These values describe the outputs under an assumed source-protocol use of the geometry. The Adam FVM values do not enter this table. Error and accuracy cannot be calculated without comparable references.

| Member | Parent | Rows | Domain min | Domain median | Domain max | Material median | Negative encoded pixels (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compact-42 | aluminum_foam_CT | 8 | 0.0004144 | 0.0007720 | 0.0009213 | 0.0012026 | 1.0742 |
| compact-42 | carbon_electrode_reconstruction | 8 | 0.0000745 | 0.0004901 | 0.0007712 | 0.0006607 | 12.4806 |
| compact-43 | aluminum_foam_CT | 8 | 0.0005259 | 0.0008877 | 0.0013573 | 0.0004989 | 0.2411 |
| compact-43 | carbon_electrode_reconstruction | 8 | 0.0002883 | 0.0007522 | 0.0010710 | 0.0005499 | 4.1643 |
| compact-44 | aluminum_foam_CT | 8 | 0.0004737 | 0.0011505 | 0.0017323 | 0.0012665 | 0.7480 |
| compact-44 | carbon_electrode_reconstruction | 8 | 0.0001317 | 0.0006110 | 0.0014617 | 0.0005524 | 4.9944 |
| standard-42 | aluminum_foam_CT | 8 | 0.0012151 | 0.0013614 | 0.0015310 | 0.0021414 | 0.0000 |
| standard-42 | carbon_electrode_reconstruction | 8 | 0.0008919 | 0.0010626 | 0.0011304 | 0.0013840 | 0.0000 |
| standard-43 | aluminum_foam_CT | 8 | 0.0026098 | 0.0031195 | 0.0036591 | 0.0023950 | 0.0000 |
| standard-43 | carbon_electrode_reconstruction | 8 | 0.0012630 | 0.0015887 | 0.0018120 | 0.0015434 | 0.0000 |
| standard-44 | aluminum_foam_CT | 8 | 0.0014953 | 0.0016864 | 0.0019196 | 0.0018945 | 0.0000 |
| standard-44 | carbon_electrode_reconstruction | 8 | 0.0009558 | 0.0011376 | 0.0014430 | 0.0012798 | 0.0000 |

For each pilot row the exported member table records the failed source-geometry gate, held solver status and absence of a reference. The three-member [pilot disagreement table](sprint4/pilot_disagreement.parquet) includes RMS encoded and gauge spread, domain drop SD and material drop SD. The [source bridge report](s4_solver_bridge.md) describes the recovery evidence.

[Protocol](../research/sprint4_protocol.md) · [Index and checkpoint manifests](sprint4_index.json) · [Row-level measurements](sprint4)
