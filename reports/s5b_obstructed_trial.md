# Independent LBM v1 — one obstructed control

**Status: step_limit. Phase 2 recommendation: no-go.** The one authorized worker completed 160,000 steps in 34.09 s wall time, inside the 1,200 s limit. Zero eligible windows passed all criteria. The continuation check was never triggered. The final snapshot is diagnostic only.

The control is a projection of Smooth train row 3, geometry ID 644, chosen by the frozen first-connected rule. A 4×4 block average and ≥0.5 solid threshold produced a native 80×64 grid with 49.08% solid across the buffered domain. The first three candidate rows lacked a four-neighbor through-path at this resolution. Only ID 644 was simulated. The solver's actual interior wall bits matched the frozen mask. The native solver and grid are independent of the historical dataset production path.

| Final window measurement | Observed | Frozen gate |
|---|---:|---:|
| Relative change in density field, normalized by density excess | 7.8281e−5 | <0.005 |
| Relative change in velocity field | 7.4610e−5 | <0.005 |
| Relative change in fluid mass | **1.13476e−6** | **<1e−7** |
| Relative change in buffer Δp | 7.4489e−5 | <0.01 |
| First/last interior flux mismatch | 0.52764% | <2% |
| Flux in / out | 0.00129855 / 0.00130540 | both positive |
| Buffer plane Δp at x=3 and 76 | 0.00916542 lattice | positive |

Fluid mass drift fell from 1.217e−4 at step 40,000 to 2.557e−5 at 80,000 and 5.386e−6 at 120,000. At 160,000 it was still 11.35 times the tolerance. Fluid density ranged from 0.999982 to 1.027528. The section flux imbalance fell to 0.216% at step 120,000 and rose to 0.528% at the cap. Continued mass relaxation is plausible; these observations cannot establish eventual convergence. The sampled macroscopic section fluxes are not an exact discrete link-by-link mass ledger.

The [161-point history](s5b_v1/B/history.jsonl) includes initialization and every scheduled observation. The [native snapshot](s5b_v1/B/snapshot.npz) preserves the solid flag, density, both velocity components, lattice gauge pressure and x-wise fluid pressure and mass flux. Mask solids when interpreting these fields. No Adam simulation or cross-protocol accuracy estimate was produced.

**Next decision.** If another Phase 1 trial is authorized, freeze a v1.1 protocol for this same geometry and grid with a larger step budget (suggested 320,000), the same 20-minute wall limit and all original stability tolerances. Track actual boundary-link mass exchange in addition to section fluxes. This can distinguish slow relaxation from boundary or measurement bias. Keep the present failed trial as evidence. Grid sensitivity for the obstruction still requires a subsequent matched-geometry refinement.
