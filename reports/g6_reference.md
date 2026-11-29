# Velocity-driven pressure reference for the geometry study

The three prespecified training-pool controls and the two archived analytical channels qualify the 40 × 32 **fixed-grid** operator for this study. Halving inlet velocity changes normalized pressure and pressure drop by less than 0.1% on all three controls. Refining the already-voxelized geometry from H=32 to H=64 changes normalized pressure drop by 46–54%. A model improvement of a few percent on the 40 × 32 target therefore measures agreement with that discrete solver. Extending that improvement to a continuum or native-128 material response would need further resolution evidence. [Frozen gates](../data/metadata/g6_lbm_protocol.json) · [Checked fields, convergence and resource records](g6_reference_qualification.json)

| Geometry | Core pore fraction | Peak Mach, base | Max density excursion, base | Δp, base | Relative Δp/U change on halving U | Relative Δp change on 2× refinement | Relative field L2 change on 2× refinement |
|---|---:|---:|---:|---:|---:|---:|---:|
| QSGS3/00006 (low) | .422 | 5.62e−5 | 7.55e−4 | 2.47790e−4 | −0.0930% | +50.05% | 50.42% |
| QSGS1/00245 (high) | .733 | 1.26e−5 | 7.57e−5 | 2.42856e−5 | −0.0067% | +46.20% | 47.11% |
| QSGS5/00213 (narrow) | .665 | 2.38e−5 | 1.72e−4 | 5.57520e−5 | −0.0713% | +53.99% | 56.62% |

The base absolute grid effects on Δp were 1.24028e−4, 1.12202e−5 and 3.01011e−5 in coarse lattice pressure units. The corresponding absolute field RMSEs over active cells were 7.47087e−5, 6.69246e−6 and 2.11659e−5. All three controls come from different QSGS folders. The two-grid changes characterize these particular slices. They give neither a bound for every other geometry nor an order of convergence. For the half-drive checks, the largest relative pressure-field change was 0.0938%. [Representative mask selection](../data/metadata/g6_reference_geometries.json)

## Equations, geometry and units

The independent solver uses the existing single-thread FP64 lbmpy D2Q9 compressible TRT setup, relaxation rates 1 and 8/7, kinematic viscosity 1/6, lattice sound-speed squared 1/3. It imposes a uniform UBB velocity inlet in the x-min ghost layer, density 1 in the x-max ghost layer and halfway bounce-back at the y walls and pore/solid links. Initial density is one and axial velocity is U. Nominal U=10⁻⁶ gives Re_H = UH/ν = 0.000192. Both model training and evaluation share these conditions. [Base solver](../scripts/s5b_run.py) · [Reference worker](../scripts/g6_reference.py)

Input is a frozen 32² Boolean core with four empty columns on each side. A conservative four-face x-spanning path through the core is required before solving. On the buffered grid, D2Q9 fluid-to-fluid links include diagonals. Cavities without an eight-link connection to either port are excluded from the solver fluid index and supervised pressure. The saved `solid` retains the input flags; `active` is the participating fluid. Native output includes density, two velocity components, pressure (ρ−1)/3, macroscopic mass-flux profiles and the discrete face-flux profile. Tensor axes are x, y and (for velocity) component. Per-case target pressure subtracts the outlet tap mean, and stores a conventional zero on inactive cells. The upstream and downstream taps are full-height pore means over x=[1,3) and [37,39). Positive upstream minus downstream drop is a computed response to geometry. All values are in lattice units.

Fine-grained controls duplicate each voxel in both directions, scale buffers/taps and replicate the same domain and walls. Diffusive scaling halves lattice velocity and quadruples the number of steps per observation interval. We restrict the fine fields by area averages over each 2 × 2 block and multiply pressure by four to return to common units. Both preliminary and confirmation windows have the same physical duration on the two grids. This comparison preserves the chosen coarse voxel shape. It cannot restore lost native pore features.

## Time and conservation checks

Every 500 coarse steps the solver checks positive drop, positive mass flux over all faces, peak local Mach <0.03, max density excursion <1%, and global one-step population-balance closure <10⁻¹⁰ in lattice mass. The section profile includes the two open boundaries and every interior x face. For each interior face we sum opposite-moving postcollision populations on the actual fluid-to-fluid east and diagonal links that cross it. Wall bounce-back returns the blocked population to its source cell. The boundary entries use measured incoming minus outgoing populations with the downstream sign reversed. The full-profile range must be below 2% of inlet transport. The archived, cell-centered Σρuₓ profile is an additional diagnostic.

All cases must pass eight successive checks and a five-window difference between saved states. Gates apply to active-pressure and velocity relative changes (<0.5%), relative mass change (<10⁻⁷), and relative drop change (<1%). A prematurely quiet interval can be followed by further integration within a fixed cap of 160,000 coarse steps. The first of the eight eligible observations ends at step 3,000 or later. The numerical worker records every observation and archives fields at a pass or step cap. The queue retains failed/preflight-disconnected cases, verifies input and cached-output hashes and allows at most two single-threaded workers. [Queue](../scripts/g6_reference_queue.py) · [Independent terminal QA](../scripts/g6_reference_receipt.py)

## Analytical readouts, costs and replay

Applying the finite-volume-style center quadrature and internal pressure taps to the archived periodic-slit solution gives K=4.515359, against 4.515625 for a sampled exact parabola (−0.00588%) and 4.5 for a continuous integral. On the reused velocity-driven A16 and A32 controls, the measured mean velocity sets the amplitude of a cell-center sampled parabola. Relative pressure-line discrepancies are 0.01044% and 0.00134%. The old ID 644 buffer density jump was 0.02755 in lattice units. The much smaller inlet speed and per-case compressibility gates in the present data address this observable directly. No third-party FVM rerun or historical Smooth relabeling was involved.

The nine successful representative workers used 137.032 summed CPU process-wall seconds. An additional startup probe on historical Carbon/00018 took 28.250 s, including compilation. Two simultaneous first-time MSVC JIT jobs originally collided while writing the same object file, costing another 12.219 s for the failed attempt. The queue now isolates each lane's compiler cache. Solver settings and compiler flags match across caches. The retained compiler log identifies the execution failure separately from physics exclusions. Total registered feasibility cost was 177.501 s (0.0493 process-hours). Controls ran on CPU with the pinned local solver environment.

Run from the project root after restoring the frozen geometries. Use the existing porousflow Python for the queue and qualification; it launches the separate pinned solver executable at `artifacts/s4_solver/env/Scripts/python.exe`. These commands resume successful/terminal cases after checking their fingerprints. Actual native fields and histories remain in `artifacts/g6_reference`.

```powershell
python scripts/g6_reference_queue.py data/metadata/g6_reference_geometries.json feasibility
python scripts/g6_reference_check.py
python scripts/g6_reference_queue.py data/metadata/g6_split.json labels
python scripts/g6_reference_receipt.py
python -m pytest -q tests/test_g6_reference.py
```

## Production labeling

All 251 enrolled geometries passed the preregistered numerical gates. The cohort contained 126 training, 17 development, 35 held-out same-family, 35 porosity-matched held-family, 22 extrapolation and 16 real-material development cases. Acceptance is conditional on this frozen, geometry-screened panel. The 16 stress slices retain their two parent groups. No failed frozen label was replaced. Production used 3,792.091 summed CPU process-wall seconds, with a peak single-worker working set of 245,047,296 bytes. Including the feasibility workers and failed compiler attempt, total CPU solver time was 3,969.592 s (1.103 process-hours). The largest observed Mach number was 5.70816×10⁻⁵, maximum density excursion 0.00157584 and maximum native all-plane flux spread 0.09028% of inlet flux. Offline verification checked every array checksum, geometry, active mask, tap, stored density/pressure relation, flux profile and terminal history window. [Per-case receipts and resources](g6_reference_dataset.json)
