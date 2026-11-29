# Independent LBM v1 — Phase 1 cost and feasibility

**Decision: hold Phase 2.** Empty-channel verification passed. The one source-like obstruction did not achieve the specified fluid-mass stability by the step cap. There is no measured cost per successful obstructed label.

| Worker | Grid | Steps | Process wall time | Peak working set |
|---|---:|---:|---:|---:|
| A16, pass | 128×16 | 22,000 | 13.78 s | 232.24 MiB |
| A32, pass | 256×32 | 22,000 | 17.01 s | 234.48 MiB |
| B, step cap | 80×64 | 160,000 | 34.09 s | 235.00 MiB |

Windows x64, local i7-12800H, CPU target, single-thread kernels and BLAS. Times include interpreter start, setup, code generation/cache access, diagnostics and field writes. Peak working set is the worker's lifetime peak; compiler child processes and other system memory are excluded. The corrected suite consumed 64.89 worker-seconds. The earlier initialization error consumed another 16.38 seconds. Native snapshots, traces, environment inventory and machine records in the portable evidence directory total 619,568 bytes. [Run ledger](s5b_v1/run.json) · [Environment inventory](s5b_v1/environment.json)

**Cost scenario.** Sixteen sequential attempts with exactly B's grid, stopping step and measured runtime would occupy about 9.1 minutes. At the full 20-minute per-attempt ceiling, sixteen workers could occupy about 5 h 20 min. Neither scenario estimates usable label count. External masks may lose connectivity under coarsening, narrow throats change resistance and mass relaxation, and resolution changes lattice work and the convergence time. The local CPU handled all Phase 1 grids comfortably. GPU solver timing, peak VRAM and agreement with the CPU were not measured. Training jobs, cloud usage and external solver starts were all zero. All 26 repository tests passed, including a manufactured channel readout and a mesh-failure test that verifies the obstacle worker is withheld. The offline verifier reproduced the stored terminal metrics and validated SHA-256 for all three raw snapshots and histories.

**Comparison contract.** Verify obstacle raster, Reynolds-number convention, buffer lengths, inlet and outlet forcing, gauge reference, scale, coordinate orientation, mask and tap alignment before comparing FNO readouts to this benchmark. Here B uses H=64, U=2e−5 and buffer taps at x=3 and 76; the historical source settings cite U=8e−5, with different native geometry processing. Native LBM rho and the Smooth inverse can both express lattice gauge pressure. That common coordinate alone leaves the boundary-value problems unmatched. Preserve raw FNO output, decode only with the pinned model bounds, and define a reviewed mapping to common fluid cells and weighted taps before reporting any error. The inspected sixteen slices remain development-only; any future final set requires separate, untouched parents.

[Protocol and commands](../research/independent_lbm_protocol_v1.md) · [Analytical results](s5b_analytical_controls.md) · [Obstruction and proposed follow-up](s5b_obstructed_trial.md)
