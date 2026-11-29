# Independent replay of the native pressure study

The public CPU command started with no local `artifacts` directory, restored its inputs from the committed packages, and regenerated the published analyses. It exited **0 in 374.6 seconds** on the existing Windows Conda environment. The science checkout was `99fb504d0bed0a1209e400639f974e393c978497`. The pinned upstream FNO checkout was `96d63f67c333e46840f0c3b4f1bdfff2ab9b9085`. Python socket connections and CUDA discovery were disabled. A prior isolated restore was kept outside the checkout for comparison. Against the earlier isolated installation, 6,591 restored files (915,826,450 bytes) matched by SHA-256. The sole differing file logged the durations of cached geometry acquisition passes, each with zero downloaded bytes. Both temporary QA locations together occupied 3,000,781,053 logical bytes at the final measurement. [Combined replay, per-file checks, directories and timings](g7_clean_replay.json) · [Model and precision replay](g7_clean_native_replay.json) · [Portability instructions](../research/g7_reproduction.md)

```powershell
python scripts/g7_replay.py --restore --recompute
```

## Generated tables and figures

The verifier moved the existing native and paired mesh CSV and Parquet files and all 10 native PNGs out of the checkout before regeneration. It compared row order, every column, missing values, identifiers and numerical values with the immutable Git blobs. 10/10 images matched at every decoded pixel and 10/10 also matched byte for byte.

| Table directory or analysis | Tables | Rows | Cells | Numerically different cells |
|---|---:|---:|---:|---:|
| Native primary, coverage, risk and residual diagnostics | 28 | 27,252 | 620,865 | 0 |
| Paired meshes and finest supported physics | 10 | 18,957 | 244,465 | 0 |
| CPU versus original CUDA impact | 2 | 1,922 | 28,798 | 0 |

The earlier 251-case regression replay reconstructed 394,713 table cells across 16 historical tables. It used the original G6 memberships and predictions. [Historical regression receipt](g7_coarse_replay.json)

## Numerical findings checked independently

- **Fields and flow** — After SHA checks on targets and exports, NumPy reconstructed 111,090 individual member and baseline values, 31,500 ensemble values, and 130,410 values for three pressure-amplitude ablations. Independent whole-group resampling used 5,000 draws for the paired effects and 1,440 baseline skill intervals. The zero field produced ordinary core relative L2 of 1.
- **Mesh dependence** — 206 of 230 geometries passed the individual physics gates at both x2 and x4. Scoring 3,708 identical fixed arrays against both references reproduced 51,912 engineering and field values. Rebuilding the finest consecutive-pair gate from the archived pressure, flow and active pixels retained 201 geometries. The highest admitted factors were x4 on 171, x8 on 30. All 25,326 finest-reference member values and 112 primary contrast rows were checked. Four cases exceeded the 5% x4→x8 threshold and failed the registered x16 RAM reservation check. Their unresolved status is retained. [Physics and mesh report](g7_native_mesh_convergence.md) · [Final x16 reservations](g7_final_x16_reservation.json)
- **Training and mechanisms** — The verifier reconstructed 18 seed/recipe initial states and checked all 30 distinct native fits and both training-size decisions. On development data the maximum mesh-induced absolute-endpoint shift was 9.8472%, with no qualifying direction reversals. The independently selected eight training quartile cases reproduced the 32 frozen interpolation fields and both tables exactly. Reclassifying wall-distance bands by enumerating native pixel offsets independently checked 4,998 member/band observations. [Development trigger](g7_refined_dev_decision_independent.json) · [Eight-case training diagnostic](g7_models/interpolation/report.md)
- **Mask-only inference** — With reference-file reads denied and a copied, renamed core mask as the only sample input, the CPU neural CLI and geometry regression/POD CLI both emitted gauged pressure fields and hydraulic resistance. On the prescribed development and confirmation masks, the neural `--id` and `--mask` paths agreed in every bit across all 16 exported fields for the three ordinary FNO seeds. [Standalone inference usage](../research/g7_reproduction.md)

## Reproducibility failures and their outcome

The original CUDA export exceeded the prespecified per-case field peak threshold of 10⁻⁴ on 2,369 of 2,394 train/dev member-cases. The dedicated public-CLI audit still exits 1 on that historical comparison. Over 1,890 primary member-cases, the CPU replay reproduced every predicted drop sign, every paired mean and seed direction, and all registered favorable-effect decisions. An independent second comparison regenerated 2,520 individual CPU forecasts on the three primary FNOs and the multiscale CNN. Against the archived original CUDA forecasts, 2,459 exceeded the threshold. Against the strict CUDA companions, 0 exceeded it, with maximum peak ratio 2.24347e-05 and maximum absolute drop difference 1.25315e-09. The original GPU arrays remain the source of the primary analyses. [Original failure and quantitative impact](g7_device_impact/README.md) · [Precision settings and raw probe hashes](g7_models/native/precision/receipt.json)

At `8f28891`, a one-thread BLAS replay rebuilt the stored mesh arrays. The mesh-receipt checker rejected 73 final-bit differences in common-core relative L2. The largest absolute discrepancy was 9.72×10⁻¹⁷. Commit `34e9cd6` permits a 32-machine-epsilon relative difference on that derived scalar only. The corrected check kept every discrete physics decision, raw hash, and original receipt byte and passed on all 230 cases. An earlier QA invocation used a positional CLI argument and exited 2. The documented `--stage controls` form passed. [Command receipts](g7_clean_native_replay.json) · [Startup correction](g7_clean_replay.json)
