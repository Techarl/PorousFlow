# Native-geometry reference at prescribed flow

The production reference uses each original 128 × 128 segmented mask. The solver subdivides every native pixel into 2 × 2 cells. On five preselected controls the worst discrepancies against a further subdivision to 4 × 4 were 4.226% for hydraulic resistance and 4.223% for the common-sampled active-core pressure field. Both meet the study's 5% target. The registration used the finer solution as denominator. The five controls characterize this reference at specified representative geometries; their discrepancies are not a confidence bound on all geometries or a continuum error estimate. [Frozen protocol](../data/metadata/g7_reference_protocol.json) · [Control selection](../data/metadata/g7_controls.json) · [Checks and actual costs](g7_reference_qualification.json)

| Control | Porosity | Native H=128 to H=256, abs. R change | H=256 to H=512, abs. R change | H=256 to H=512, core field relative L2 | H=256 worker | H=512 worker |
|---|---:|---:|---:|---:|---:|---:|
| QSGS3/00161 | .498 | 7.62% | 3.08% | 3.11% | 3.93 s | 11.41 s |
| RSPM1/00077 | .857 | 0.84% | 0.35% | 0.35% | 14.00 s | 97.51 s |
| Voronoi5/00121 | .253 | 10.21% | 4.23% | 4.22% | 3.21 s | 9.36 s |
| Aluminum foam Half1/00175 | .858 | 1.55% | 0.62% | 0.65% | 10.06 s | 69.84 s |
| Carbon reconstruction /00131 | .750 | 4.13% | 1.62% | 1.84% | 6.17 s | 36.52 s |

Per-grid pressure, imposed and measured flow, resistance, mass-flux spread, Mach estimates, equivalent density excursion, solver updates, memory, timing and field hashes are retained. No convergence order was used to extrapolate labels. The chosen production discretization is the less expensive member of the last pair, where it has direct comparison evidence. Material boundaries stay fixed across these three numerical meshes.

## Equations and readouts

In the historical lattice length/time units, H=32, U=10⁻⁶, ρ=1 and ν=1/6 give Re=0.000192. The steady incompressible equations retain advective acceleration, the pressure gradient and viscous diffusion. The solver uses the face-staggered MAC arrangement with cell pressure, face-normal velocity and centered momentum fluxes. It factors the coupled viscous/continuity matrix and iterates the nonlinear advection defect. Controls compare the creeping-flow start, the converged nonlinear state, halved drive and a time-dependent restart. [Implementation](../scripts/g7_mac.py) · [Staggered finite-difference Stokes solver context, Räss et al.](https://doi.org/10.1002/2016GC006727)

The rectangular fixture is 40 × 32 in common length units. The native core occupies x=[4,36]. Both sidewalls and geometry are no-slip. Face-normal flux is zero at material walls. Transverse no-slip uses reflected tangential ghost velocity. The left port imposes uniform axial velocity and zero tangential velocity. The outlet prescribes reference pressure zero with normal flow. Its tangential trace is zero, and its normal momentum equation on the half-volume carries zero specified external normal traction. For a smooth divergence-free normal outlet, the normal viscous stress vanishes there, yielding zero outlet pressure. This closure differs from prescribing density on D2Q9 kinetic boundary links. The comparison with the old TRT solver below measures the aggregate effect of those discretizations and closures.

Pressure is stored relative to the downstream slab mean. The two tap slabs occupy x=[1,3) and [37,39) in common length units. Positive Δp is the upstream minus downstream mean pressure, Q is the actual integrated outlet face velocity per unit out-of-plane depth, and R=Δp/Q. Q is sampled at every normal-face plane. With the production uniform inlet Q_command=UH=3.2×10⁻⁵. The H=256 worker solves a 320 × 256 grid then averages pressure and centered velocity conservatively to 160 × 128 native pixels. The mask is identical in each 2 × 2 averaging cell. Isolated components disconnected from both ports are excluded from the pressure target. Sealed pressure has a conventional zero filler. The two port-connected domain buffers remain available for readouts. These quantities refer to a two-dimensional fixture and have no measured SI calibration.

Each geometry must satisfy a nonlinear fixed-point update <10⁻⁸, momentum residual <10⁻⁷ in cell viscous units, local discrete divergence <10⁻⁸ in inlet velocity units, positive throughflow on all planes, section spread <10⁻⁷ of the inlet flow and positive Δp. Mach based on √3 times speed must remain <0.03. An equivalent weak-compressibility check uses 3 max|p|<0.01 on the outlet-pressure reference. The incompressible solver does not evolve a density field. On each native control, five backward-Euler steps with explicit advective forcing started from half the steady velocity; dt=10H²/ν. Each recovered both pressure and velocity to within 10⁻⁷ of the steady solve. This is an actual transient perturbation calculation on the controls. Full production solves use algebraic steady-state residuals. The developed Poiseuille control uses the sampled exact parabolic inlet; at H=32 resistance differed from the analytical continuum value by 0.243% and the sampled core field by 0.153%. [Numerical checks](g7_reference_qualification.json)

## Geometry loss at identical flow-solver resolution

All eligible 32²-majority, 64²-majority and native 128² representations of each control were solved at the same 256 cells across the fixture. The QSGS mask's 32² projection gave 0.496 times the native resistance; the RSPM, foam and carbon ratios were 1.136, 0.963 and 0.674. The 32² Voronoi mask lost through connectivity. Its 64² projection remained connected but gave 2.120 times the native resistance. The pressure comparison restricted to geometrically common wholly open core blocks at the 64² sampling scale gave 108.4% relative L2. A higher pixel count or a preserved spanning path alone does not guarantee a faithful resistance. [Per-geometry comparisons](g7_geometry_response.json)

![A Voronoi through-path, its two geometric projections, and the five fixed-shape resistance checks](g7_reference/native_geometry_and_mesh.png)

A manufactured pulse using the original compressible TRT code tested diagonally adjoining chambers with zero shared face length. There were two four-neighbor components and a single eight-neighbor component. Adding 10⁻⁵ to the source node's outgoing diagonal population transported 10⁻⁵ mass to the opposite chamber in one step, relative to an identical unperturbed run. This directly shows a point-contact path in the historical discrete streaming operator. The MAC grid only transports finite flux across positive-length open faces. The original D2Q9 collision and streaming directions remain intact. This test cannot assign a fraction of the historical geometry errors to corner transport. [Manufactured probe](../scripts/g7_corner_probe.py)

On the *same G6 majority masks*, MAC versus the archived TRT resistance was 1.083, 1.270 and 1.225 at H=32; at H=64 the ratios were 1.068, 1.159 and 1.127. TRT Q here integrates actual center velocities over the downstream tap and maps them back to the common units. The pressure comparisons use a common active core. The remaining 6.8–15.9% resistance discrepancies on the H=64 mesh preclude identifying old and new pressure-label protocols. The native MAC panel qualification rests on its own solved equations, controls and area-sampled refinements. [Original TRT fields and numerical record](g6_reference.md) · [Per-case cross-scheme readouts](g7_geometry_response.json)

The reference study consumed 363.274 new CPU process-wall seconds through geometry comparisons and the corner test. The earlier goal had used 177.501 feasibility seconds. Production jobs use at most two single-threaded processes. Per-job files include the input identity, solver identity, actual runtime, status, nonlinear residuals, field SHA and Q at every section. [Queue and fingerprint verification](../scripts/g7_reference_queue.py)

## Reproduction

From the repository root in the porousflow environment, the following checks read published arrays and residual records. Re-solving uses the same versioned worker and the hardware's sparse LU implementation. A new numerical run should use an isolated checkout. Existing terminal jobs in the current checkout are reused only after input, source and output hashes agree.

```powershell
python scripts/g7_reference_check.py
python scripts/g7_geometry_response.py
python scripts/g7_reference_queue.py labels data/metadata/g7_split.json --factor 2 --cap 360
python scripts/g7_reference_receipt.py
```

To regenerate the native controls, run the queue's `analytic --restart`, `controls --factor 1 --restart`, `controls --factor 1 --half`, `controls --factor 2` and `controls --factor 4 --cap 600` stages before the qualification check. Generate the cross-scheme cases with `bridge --factor 1` and `bridge --factor 2`. The matched geometry comparison uses `python scripts/g7_projection_check.py` and the queue's `projection --factor 4` and `projection --factor 8` modes, both resulting in 256 solver cells in height. The original-TRT pulse test runs under the previously pinned lbmpy environment using `python scripts/g7_corner_probe.py`. These reference commands and the production queue share a single local two-worker budget.

## Production qualification and a failed training case

The first frozen panel attempted 206 production cases. The workers accepted 189 and retained 17 terminal gate failures; no replacement occurred. The production solver consumed 777.128 summed worker seconds. Of 97 assigned training rows 90 qualified; of 27 assigned development rows 22 qualified. The resulting error estimates are conditional on reference eligibility. A withheld array is retained with its numerical diagnostics, excluded from model fitting and evaluation, and included in the attempted denominator. [Training/development receipts](g7_reference_development.json)

Among the failed training geometries, RSPM3/00072 had the highest equivalent density excursion. A secondary fixed-geometry experiment repeated the production mesh at half and quarter speed. The nominal, half and quarter responses all yielded R=271.093523 to the reported precision. Their outlet-referenced equivalent density excursions were 2.605%, 1.302% and 0.651%; only the quarter-speed run satisfied the 1% gate. Residual and face flux convergence were already adequate at the nominal drive. The cause of exclusion in this case is the nominal driving protocol's weak-compressibility screen for a high-resistance structure. Its original failure remains in the primary panel. The two extra workers cost 4.462 s. Across all new qualification and supplementary diagnostics the total was 367.736 process seconds.

The archived reference release includes nominal and failed production runs, all original control grids, declared masks and cross-checks, the manufactured corner input/output construction, and both secondary drive runs. Restore with `python scripts/g7_reference_bundle.py restore`. Its manifest checks every raw entry as well as each archive. [Reference release index](../data/releases/g7/reference.json)

## Additional training extremes

We froze six successful training rows using lowest resistance, highest resistance and narrowest native widest-path clearance within each family. All six received the same nominal drive and a 4× solve. The original five-control result remains the qualification of the registered panel. The larger changes on these training extremes show where that panel gave limited coverage. [Frozen deterministic enrollment](../data/metadata/g7_train_mesh_panel.json) · [Per-row x2/x4 data](g7_training_mesh_sensitivity.json)

| Training geometry | Selection | x2 → x4 change in R¹ | Core pressure relative L2 | x4 physics |
|---|---|---:|---:|---|
| QSGS2/00004 | Lowest R | −0.16% | 0.19% | Pass |
| QSGS4/00135 | Highest R | −11.53% | 11.67% | Pass |
| QSGS1/00074 | Narrowest | −14.63% | 14.90% | Pass |
| RSPM1/00050 | Lowest R | −0.10% | 0.14% | Pass |
| RSPM4/00054 | Highest R | −10.84% | 10.93% | Failed density gate |
| RSPM1/00034 | Narrowest | −4.52% | 4.48% | Pass |

¹ Signed (coarse − fine) / fine on the same native raster. Pressure L2 uses the same active native core cells and the downstream gauge. An x2 pass and a small solver residual alone do not bound the discretization error.

Three native geometries above the 5% threshold also received x8 solves. For QSGS1/00074, x4→x8 changed R by −5.31% and core pressure by 5.40%. The x8 physics gates passed. For QSGS4/00135 the changes were −4.48% and 4.53%, but x8 crossed the equivalent-density ceiling (1.0175%). For RSPM4/00054 the changes were −4.92% and 5.01%, with x8 density excursion 1.0657%. The six x4 and three x8 checks cost 140.987 and 341.369 summed worker seconds. On the two cases still above 5%, reserving eight times prior peak resident memory for x16 requires 35.8 and 44.5 GiB per worker. The measured system had 33.2 GiB free before the 4 GiB safety reserve. Both finer checks remain unverified. [x8 receipts](g7_training_mesh_x8.json) · [Supplementary archive](../data/releases/g7/reference_mesh.json)

We registered an independent uniform x4 companion for all 206 original geometries, keeping the x2 references, sampling, physical gates and model-selection record. The queue reuses identical supplementary fields. Model comparisons against a finer target must report paired eligibility and preserve the original attempted denominator. [Refinement protocol](../data/metadata/g7_refinement_protocol.json)

## Full native cohort and finer references

The development-triggered 24 independent training groups brought the final enrollment to 230. All 230 have x2 and x4 numerical fields. At x2, 210 passed the physical screens. At x4, 206 passed. Of those 206 joint passes, 171 met the 5% limits on both resistance and core pressure between x2 and x4. Of the 35 unresolved joint passes, 30 subsequently met both numerical and physical limits at x4/x8, four remained above 5%, and one crossed the equivalent-density gate at x8. Together 201/230 assignments have at least one observed adjacent pair satisfying all physical and numerical criteria. A finite-mesh comparison cannot establish a continuum error bound. The additional x8 challenge of a training geometry that failed x4 is retained separately. [Per-stratum counts, all x16 decisions, cost and replay](g7_native_mesh_convergence.md) · [Primary field receipts](g7_reference_dataset_expanded.json) · [Final paired fields and measurements](g7_reference_refined_all_expanded_adaptive.json)
