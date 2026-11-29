# Independent LBM v1 — analytical controls

**Both empty channels passed.** These new FP64 CPU runs used the same channel-height Reynolds number, 0.00768. Halving the inlet speed at double the resolution preserved Re. The central pressure line and midpoint velocity were compared with the fully developed planar Poiseuille solution at lattice cell centers. Normalization uses the measured section mean. Uniform inlet forcing creates an entrance region, so the analytical comparison uses the central half of each channel. The absolute inlet and outlet mass fluxes are checked separately.

| Measurement at 22,000 steps | 128 × 16 | 256 × 32 | Acceptance |
|---|---:|---:|---:|
| Inlet speed | 0.000080 | 0.000040 | prescribed |
| Midpoint velocity profile relative L2 | 0.19510% | 0.04907% | <5% |
| Central pressure line relative L2 | 0.18452% | 0.04747% | <5% |
| Central Δp, lattice units | 3.909985e−5 | 9.891630e−6 | positive |
| Central Δp relative analytical error | 0.18451% | 0.04746% | <5% |
| First-to-last interior section flux mismatch | 0.00147% | 0.00222% | <2% |
| Relative fluid mass change over extra 5,000 steps | 2.98e−14 | 1.67e−11 | <1e−7 |
| Relative Δp change over extra 5,000 steps | 3.52e−8 | 4.78e−7 | <0.01 |

The measured-to-analytical pressure-drop ratios were 0.998155 and 0.999525. Their difference was 0.001371 against the frozen 0.05 limit. Both cases completed three consecutive acceptable windows and then five additional windows. All density, velocity, mass, drop and flux criteria held. Each history contains 23 observations including initialization. Two resolutions support this sensitivity check; they do not determine an asymptotic convergence order.

![Velocity, pressure and obstructed mass-drift checks](figures/s5b_controls.png)

**Startup fault.** The first A16 invocation stopped before its first integration step. lbmpy 1.3.7 initialized zero velocity despite the constructor argument, so the analytical pressure ratio was 0/0 at step zero and JSON serialization rejected it. The repair explicitly fills the velocity component, initializes PDFs and checks the initial field against the frozen protocol. A separate preflight corrected the Windows process handle for peak memory. The original error log and manifest are archived. No obstacle worker was launched in that invocation. [Error](s5b_v1/initialization_error.txt) · [Frozen specification](../research/independent_lbm_protocol_v1.md)

**Reproduction.** From the project root, run `artifacts/s4_solver/env/Scripts/python.exe scripts/s5b_run.py artifacts/s5b-v1-replay` with the pinned environment and an unused directory. Read `run.json` for each scientific status. The delivered CLI also exits nonzero on a failed scientific gate. The archived experiment used numerical revision 28c5762. The runner uses a fresh worker for each case and launches B only on both channel passes and mesh agreement. To verify stored native fields, histories and the figure without solving, run `python scripts/s5b_verify.py` in the porousflow environment. [A16 raw fields and trace](s5b_v1/A16) · [A32 raw fields and trace](s5b_v1/A32) · [Run and code hashes](s5b_v1/run.json)
