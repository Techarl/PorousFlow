# Sprint 5B research review and numerical evidence

## What can be used now

| Evidence | Measured outcome | Supported use |
|---|---|---|
| Frozen native FVM references | 16/16 JPEGs matched 16 PUV maps, 16 convergence histories and one unique row each in three summaries. Geometry matches the field mask at all 262,144 coordinates. | Auditable, native 2D pressure/velocity fields and solver diagnostics on two development parents. |
| Carbon label quality | 8/8 stopped at a K plateau. Final continuity residuals are 1,865–7,708 times the deck tolerance. In 7/7 identifiable cases, reconstructed K differs from the published value by at most 0.030%. In 5/8, the exterior face-flow difference exceeds the rounding bound. | The active formula and its labels can be reproduced to export precision. These observations limit their use as conservation-verified ground truth. |
| Aluminum foam label quality | 8 matched slices, 201–2,501 active iterations. Each trace was padded to 5,000 entries. Both halves lack a folder-specific run deck and source. | Use verified native arrays, scalar values as released, and the observed histories. Physical scaling and exact stop criteria remain unknown. |
| Geometry shift | Every external core exceeds the maximum training core fluid fraction. Smooth unique training range 0.2310–0.5106, carbon 0.6962–0.7642, foam 0.8350–0.8930. | Establishes an input shift in the stored model representation. Its effect on accuracy remains unmeasured. |
| Source label consistency | Of 898 Smooth rows, two training pairs have identical input bytes. Only ID 188 has differing targets. Largest difference 0.039416 at a solid core pixel, domain-drop difference 0.0219%. Both pairs stayed grouped in all three historical holds. | Retain original rows and add regional error readouts. File names alone cannot authenticate native step identity or convergence. |

The published carbon K equals the two-dimensional Darcy effective permeability divided by the calculation-domain area H·W, under the deck's extrusion convention. The native solver's Q uses all x-face planes. The field map exports center averages of staggered velocities. Independent reconstruction separates scalar normalization from the quality of the underlying steady solution. Smooth density, decoded lattice gauge pressure and tap pressure drops remain available under the established source protocol. A Smooth FNO error against Adam pressure, an SI permeability prediction and a population-level cross-material accuracy estimate all require additional evidence.

[Native archive and restoration](adam_fvm_recovery.md) · [Per-sample numerical audit and maps](adam_fvm_numerical_audit.md) · [Duplicate audit and spatial differences](smooth_duplicate_labels.md) · [Geometry evidence and controlled model design](../research/geometry_generalization_protocol.md)

## Matched-boundary slit

The two solvers received the same 32 × 32 synthetic raster, a twelve-cell aperture across the periodic seam, the same pressure difference and the same two tap locations. At the registered midlink wall coordinates the continuum permeability is 4.5 in squared synthetic grid spacings. These numbers are measured from the internal gradient and superficial velocity. The native FVM CSV reports a differently normalized quantity.

| Result | Independent pressure-driven LBM | Publisher CUDA FVM build |
|---|---:|---:|
| Global iterations | 2,000 | 2,401 |
| Interior Δp (analytic 0.00075) | 0.000750072 | 0.000485648 |
| K from interior taps | 4.51536 | 5.65542 |
| Relative K error | 0.341% | 25.68% |
| Relative velocity profile L2 | 0.0111% | 22.45% |
| Wall time | 0.877 s CPU | 387.96 s GPU worker |

The inter-solver K difference was 25.33% of the continuum K (gate <5%). The FVM's full-domain face-flux range divided by its mean was 54.22% (gate <1%). Its outlet-minus-inlet flux alone hides that both are far below the interior. Equal geometry pixels and matching pressure nodes do not establish the same effective wall location. A fully developed one-dimensional stencil with zero velocity at the first solid-center nodes predicts K=5.6875, close to the observed FVM tap value. That sensitivity is diagnostic; port and continuity failures remain observable even if the effective aperture is changed. The LBM passed on this simple synthetic geometry. The joint bridge failed. These heterogeneous runtimes do not measure neural-surrogate speedup. [Protocol, native fields and replay](matched_slit_control.md)

## Obstruction, mass balance and the external decision

The earlier A16 and A32 velocity-driven channel controls already passed and were reused. One predeclared B repeat on the original 80 × 64 source-like obstacle doubled the maximum budget from 160,000 to 320,000 steps. Every overlapping observation through 160,000 agreed with v1, and the fluid fields at that step agreed exactly. Eight successive 1,000-step windows eventually passed. Across the required 5,000-step confirmation the relative mass change was 4.02538 × 10⁻⁷ (gate <10⁻⁷). The trial stopped at 230,000 with `continuation_failed`. The boundary distribution-function accounting closes to within 2.46 × 10⁻¹⁵ over 230 sampled single steps. The last sampled step shows net inward exchange of 1.934 × 10⁻⁷ in lattice mass, with zero wall exchange. That supports a real open-boundary mass change and explains why a steady-state label was withheld. This first attempt ended before the full 320,000-step budget. [Original obstacle and frozen gates](s5b_obstructed_trial.md) · [Retest specification](../data/metadata/independent_lbm_v1_1.json)

We therefore registered a fixed endpoint in commit 00064b2 before observing any steps past 230,000. One independent CPU repeat tested exactly the eight intervals ending at steps 313,000 through 320,000 and the complete 315,000–320,000 interval, using the same numerical gates. The 231 overlapping macroscopic observations and 230 sampled boundary-link records matched v1.1 exactly. All specified late windows passed. The 5,000-step relative mass change fell to 1.21094 × 10⁻⁸, final section-flux mismatch was 0.4961%, and final lattice pressure drop was 0.00918258. The v1.1 first-confirmation failure and this later pass describe two distinct tests. This single coarse geometry now has evidence of sustained late-time stability. Native-grid sensitivity and historical Smooth equivalence remain open. [Fixed-window preregistration](../data/metadata/independent_lbm_B_fixed_horizon.json) · [Failed first confirmation and passed terminal test](s5b_obstacle_retest.md) · [Terminal observations](s5b_B_fixed_horizon/run.json)

**Decision.** No real external geometry was simulated in this round. The two complementary experiments each identify a specific obstacle to treating external errors as geometry transfer. The pressure-driven native FVM needs port-flux and effective-wall verification. The velocity-driven obstruction now passes the late-time stability check at one resolution. Neither the 16-image batch nor an external FNO error estimate is defensible from these results. First isolate wall placement versus port flux on the manufactured geometry and specify how a common effective aperture and ports will be validated. For the velocity-driven branch, compare the same obstruction across at least two resolutions with physical lengths, Reynolds number, boundary placement, tap locations and stopping horizon fixed in comparable units. Keep the recorded gates and failed trials in the evidence chain.

## Local resource measurements

The successful Phase 0 restoration downloaded 12,706,044 bytes in 38.234 s. Counting separate diagnostic HTTP reads, explicitly metered response bodies total 13,175,846 bytes. The native numerical audit took 1.07 s CPU. Across the new numerical jobs the single GPU FVM worker used 387.96 s wall time; the CPU slit, first-confirmation repeat and fixed-horizon repeat used 0.877 s, 57.218 s and 72.250 s respectively. The two B workers reached peak working sets of 245,522,432 and 246,362,112 bytes. Maximum observed FVM process working set was at least 122,818,560 bytes. Per-process GPU VRAM was unavailable under WDDM. The local FVM build first failed on MSVC's handling of the original OpenMP scheduling directive; the single-image static schedule built in 11.55 s with the numerical header unchanged. No paid compute, new training or external solver labels. The SHA-256 and length of all six existing model checkpoints were independently rechecked.

## Reproduction

Use the project root and the existing porousflow environment. All Phase 0 steps below are independent of training and require no GPU.

```powershell
conda activate porousflow
python scripts/recover_adam_fvm.py --fetch
python scripts/audit_adam_fvm.py
python scripts/plot_adam_convergence.py
python scripts/plot_adam_fields.py
python scripts/audit_native_geometry.py
python scripts/audit_duplicate_labels.py
python scripts/repeat_s5b_obstacle.py reports/s5b_v1_1 --verify
python scripts/s5b_fixed_horizon.py reports/s5b_B_fixed_horizon --verify
python -m pytest -q tests
```

The native release files are retained locally with exact publisher hashes and stable file IDs under `artifacts/adam_fvm_reference_v1/raw` and `artifacts/adam-v2/original`. A new checkout can use `scripts/fetch_sandstone.py` for the two historical Smooth HDF5 inputs. The frozen geometry-only model registration and six existing FNO checkpoints were preserved. Additional FNO predictions and training jobs in this review numbered zero. [File and sample manifest](../data/metadata/adam_fvm_reference_v1.json) · [Portable numerical results](adam_fvm_numerics.json) · [Publisher, Adam et al., v2](https://data.mendeley.com/datasets/576dvrrsdx/2)

A fresh Windows checkout with CRLF conversion rebuilt the acquisition index offline from cached publisher bytes, regenerated the same numerical and geometry tables, and reproduced the identical slit result data with the expected failed-bridge exit code 2. Both archived obstacle checks passed offline verification. The complete project test suite passed 36 tests in 24.49 s in the existing porousflow environment.
