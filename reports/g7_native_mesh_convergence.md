# Mesh sensitivity on the final native cohort

Every assigned geometry received a second uniform native-grid attempt. Both calculations use the same square-pixel solid interfaces, physical length and drive, pressure gauge, sampling planes and readout grid. The primary model field is the x2 reference. The x4 companion was registered after the training-extreme challenge. Changes below compare two finite discretizations and describe numerical sensitivity of the reference. [Protocol](../data/metadata/g7_refinement_protocol.json) · [Final enrollment](../data/metadata/g7_refinement_enrollment.json)

## From two to four cells per native pixel

Of 230 assignments, 230 supplied both numerical fields and 206 passed the physical screens at both levels. Within that intersection, 171/206 (83.0%) met both the 5% resistance and 5% common-active-core pressure L2 criteria. The table keeps each denominator explicit. The area-weighted pressure field uses the same downstream gauge at both levels. Resistance is tap drop divided by measured downstream velocity flux per unit depth.

| Stratum | Assigned | x2 physics pass | x4 physics pass | Both physics pass | Both numerical changes ≤5% | x8 attempted |
|---|---:|---:|---:|---:|---:|---:|
| Training | 121 | 111 | 108 | 108 | 86/108 (79.6%) | 23 |
| Development | 27 | 22 | 21 | 21 | 13/21 (61.9%) | 8 |
| ID test | 21 | 16 | 16 | 16 | 11/16 (68.8%) | 5 |
| Familiar Voronoi | 21 | 21 | 21 | 21 | 21/21 (100.0%) | 0 |
| High porosity | 18 | 18 | 18 | 18 | 18/18 (100.0%) | 0 |
| Real material development | 14 | 14 | 14 | 14 | 14/14 (100.0%) | 0 |
| Coarsening topology challenge | 8 | 8 | 8 | 8 | 8/8 (100.0%) | 0 |

Among common physical passes, the median / 95th percentile / maximum absolute change in resistance was 1.56% / 8.49% / 14.68%. The corresponding pressure field differences were 1.57% / 8.61% / 15.47%. A geometry that fails a physical gate at a finer resolution remains listed in its original stratum. [Per-geometry references](g7_reference_refined_all_expanded_adaptive.json)

## Conditional higher resolution

The adaptive allocation selected 33 additional geometries beyond the three pre-existing training extremes, using x2/x4 physical eligibility and measured shifts above 5%. 33 of these assignments reached a terminal x8 worker. Their recorded states were 33 passed. Among 33 common x4/x8 physics passes, 30/33 (90.9%) met both numerical thresholds. Selection deliberately enriched difficult geometries. These proportions only describe the chosen subset. [Selection and order](../data/metadata/g7_refine8_all_expanded.json) · [Resolution results by stratum](g7_mesh_summary_all_expanded_adaptive.json)

## Feasibility of sixteen cells per native pixel

After x8 finished, the first idle measurement found 37.13 GiB available. Before each potentially eligible new job the scheduler measured physical RAM, preserved 4 GiB of headroom, and checked both CPU time limits. The table includes every x8 geometry. [Complete input measurements, reasons and execution costs](g7_final_x16_reservation.json) · [Registered order and limits](../data/metadata/g7_x16_policy.json)

| Geometry | x4 / x8 physics | x4→x8 discrepancy¹ | Numerical classification | x16 decision | RAM needed / available² (GiB) |
|---|---|---:|---|---|---:|
| adam-qsgs1-00074 | passed / passed | 5.40% | numerically unresolved | ram limit | 39.81 / 37.09 |
| adam-qsgs1-00133 | passed / passed | 2.61% | within five percent | not eligible | — |
| adam-qsgs1-00172 | passed / passed | 2.97% | within five percent | not eligible | — |
| adam-qsgs2-00029 | passed / passed | 1.87% | within five percent | not eligible | — |
| adam-qsgs2-00042 | passed / passed | 2.42% | within five percent | not eligible | — |
| adam-qsgs2-00107 | passed / passed | 2.78% | within five percent | not eligible | — |
| adam-qsgs2-00259 | passed / passed | 5.37% | numerically unresolved | ram limit | 44.65 / 37.11 |
| adam-qsgs3-00099 | passed / passed | 4.23% | within five percent | not eligible | — |
| adam-qsgs3-00231 | passed / passed | 2.19% | within five percent | not eligible | — |
| adam-qsgs3-00270 | passed / passed | 2.32% | within five percent | not eligible | — |
| adam-qsgs4-00135 | passed / gates_failed | 4.53% | physics gate crossed | not eligible | — |
| adam-qsgs4-00228 | passed / passed | 5.38% | numerically unresolved | ram limit | 46.75 / 37.15 |
| adam-qsgs4-00233 | passed / passed | 3.17% | within five percent | not eligible | — |
| adam-qsgs4-00236 | passed / passed | 3.30% | within five percent | not eligible | — |
| adam-qsgs4-00263 | passed / passed | 1.87% | within five percent | not eligible | — |
| adam-qsgs4-00274 | passed / passed | 1.80% | within five percent | not eligible | — |
| adam-qsgs5-00033 | passed / passed | 4.01% | within five percent | not eligible | — |
| adam-qsgs5-00149 | passed / passed | 2.15% | within five percent | not eligible | — |
| adam-qsgs5-00191 | passed / passed | 4.26% | within five percent | not eligible | — |
| adam-qsgs5-00234 | passed / passed | 2.30% | within five percent | not eligible | — |
| adam-qsgs5-00285 | passed / passed | 5.58% | numerically unresolved | ram limit | 55.07 / 37.12 |
| adam-rspm1-00067 | passed / passed | 2.10% | within five percent | not eligible | — |
| adam-rspm1-00143 | passed / passed | 1.85% | within five percent | not eligible | — |
| adam-rspm2-00018 | passed / passed | 2.68% | within five percent | not eligible | — |
| adam-rspm2-00179 | passed / passed | 2.99% | within five percent | not eligible | — |
| adam-rspm2-00269 | passed / passed | 2.98% | within five percent | not eligible | — |
| adam-rspm3-00058 | passed / passed | 4.54% | within five percent | not eligible | — |
| adam-rspm3-00273 | passed / passed | 2.90% | within five percent | not eligible | — |
| adam-rspm4-00054 | gates_failed / gates_failed | 5.01% | both physics gates failed | not eligible | — |
| adam-rspm4-00076 | passed / passed | 2.02% | within five percent | not eligible | — |
| adam-rspm4-00206 | passed / passed | 2.73% | within five percent | not eligible | — |
| adam-rspm4-00221 | passed / passed | 2.87% | within five percent | not eligible | — |
| adam-qsgs1-00245 | passed / passed | 2.39% | within five percent | not eligible | — |
| adam-qsgs4-00218 | passed / passed | 2.35% | within five percent | not eligible | — |
| adam-rspm4-00138 | passed / passed | 2.01% | within five percent | not eligible | — |
| adam-qsgs5-00199 | passed / passed | 2.45% | within five percent | not eligible | — |

¹ Larger of absolute relative resistance change and common-core relative pressure L2. ² Includes eight times measured x8 peak RSS plus the 4 GiB reserve.

## Cost and replay

The uniform companion queue used 9775.5 summed CPU-worker seconds. The training-extreme jobs across levels used 482.4 s, the adaptive x8 workers used 5457.7 s, conditional x16 workers used 0.0 s, and queue handover was charged 33.6 s. The six x4 extreme fields are reused without charging a second solve. Timings include startup, successful and failed attempts. [Resource ledger](g7_resources.json)

![Native mesh comparison across the assigned strata and adaptive follow-up](g7_reference/native_population_mesh.png)

Rebuild the summary from the archived raw arrays with the same Conda environment.

```powershell
python scripts/g7_reference_bundle.py restore
python scripts/g7_reference_bundle.py restore --extension
python scripts/g7_reference_bundle.py restore --mesh
python scripts/g7_reference_bundle.py restore --refined
python scripts/g7_reference_bundle.py restore --refined-extension 024
python scripts/g7_reference_bundle.py restore --adaptive
python scripts/g7_refinement_receipt.py all --expanded --adaptive
python scripts/g7_mesh_summary.py all --expanded --adaptive
python scripts/g7_mesh_figure.py
python scripts/g7_mesh_report.py
```
