# Obstructed LBM control at longer integration times

On the 80 × 64 reduction of Smooth ID 644, the first eligible confirmation failed at step 230,000. In a separate, preregistered fixed-horizon test, the same numerical trajectory passed the final eight 1,000-step windows and the full 315,000–320,000 confirmation. The source-like reduced geometry therefore reaches the stated temporal stability tolerances by the prescribed late interval. Spatial convergence for this obstruction remains untested. [Original geometry and gates](../research/independent_lbm_protocol_v1.md) · [Fixed endpoint registration](../data/metadata/independent_lbm_B_fixed_horizon.json)

| Control and frozen stopping rule | Status | Final step | Last 1,000-step relative mass change | Confirmation relative mass change | Final section flux mismatch | Buffer Δp, lattice units |
|---|---|---:|---:|---:|---:|---:|
| v1, first eligible confirmation before 160k | Step limit | 160,000 | 1.13476e−6 | Never reached | 0.52764% | 0.00916542 |
| v1.1, first eligible confirmation before 320k | Confirmation failed | 230,000 | 7.43641e−8 | 4.02538e−7 | 0.60665% | 0.00918149 |
| Fixed horizon, preselected 313k–320k window ends | Passed | 320,000 | 2.23708e−9 | 1.21094e−8 | 0.49606% | 0.00918258 |

Each repeat initialized from the frozen source geometry. The v1 snapshots contain macroscopic fields. Resuming a discrete population update requires the PDFs, so both repeats started from the original initialized PDFs. Through 160,000 steps all 161 original v1 observations agreed exactly on every non-timing item; at 160,000 steps the native solid mask, fluid density and both velocity components agreed exactly with v1. Through 230,000 steps the fixed-horizon diagnostic reproduced all 231 v1.1 observations, all 230 boundary measurements and the native mask and fluid fields. [v1 baseline](s5b_obstructed_trial.md) · [v1.1 overlap](s5b_v1_1/overlap_fields.json) · [Fixed-horizon overlap](s5b_B_fixed_horizon/overlap_fields.json)

The v1.1 worker retained the first-confirmation rule. Individual windows first passed at 223,000, 224,000 and 225,000 steps. The five subsequent individual windows passed too. Mass changed by 4.02538e−7 relative to the 225,000-step fluid mass over their combined interval, exceeding 1e−7. Density, velocity, drop and flux met their gates. This triggered the required stop with 90,000 steps left under the cap. [v1.1 registration](../data/metadata/independent_lbm_v1_1.json) · [v1.1 numerical verification](s5b_v1_1/verification.json)

For the next diagnostic, registered before launch, the only evaluated window ends were 313k, 314k and 315k, followed by 316k through 320k. The relative changes from the 315k reference to the 320k endpoint were 8.33751e−7 for the fluid density field, 1.55708e−5 for velocity, 1.21094e−8 for total fluid mass and 7.93377e−7 for Δp. Their tolerances were 0.005, 0.005, 1e−7 and 0.01, respectively. Final inlet and outlet section fluxes were positive. Reused A16 and A32 supplied the checked analytical controls. Neither repeat ran an external geometry. The separate pressure-driven FVM/LBM slit comparison retains its own outcome. [Fixed-horizon ledger](s5b_B_fixed_horizon/run.json) · [Matched slit comparison](matched_slit_control.md)

## Boundary mass accounting

For the last individual step in each 1,000-step window, we read the two retained CPU PDF buffers after the normal pull stream-and-collide update. For each actual boundary link, we subtracted its outgoing population at the adjacent fluid cell from the populated incoming value in the reverse direction. We then compared the sum of the exchanges with the change in the sum of all fluid-cell populations between the two buffers. Static background offsets cancel. The observer accesses the generated link lists and field arrays read-only. Each observation includes 190 inlet links, 190 outlet links and 5,676 no-slip links. [Population observer and synthetic sign test](../scripts/repeat_s5b_obstacle.py) · [Test fixture](../tests/test_s5b_pdf_links.py)

At 230k, fluid mass rose by 1.93388436e−7 during the measured step. The signed open-link exchange was +1.93388439e−7. At 320k the corresponding quantities were +6.17432041e−9 and +6.17432251e−9. All 320 sampled steps had zero net no-slip exchange. Their maximum absolute closure error was 2.45115e−15 in lattice mass units. The first/last interior macroscopic sections at 320k had Σρuₓ = 0.00130195 and 0.00130841, giving 0.4961% imbalance and an opposite-signed difference. These are different discrete measurements. The sampled PDF accounting explains positive mass change through net open-boundary exchange and shows its late-time decline. The ledger samples one step per 1,000-step window. [v1.1 link history](s5b_v1_1/boundary_links.jsonl) · [Fixed-horizon link history](s5b_B_fixed_horizon/boundary_links.jsonl)

## Resources and reproduction

Both new runs used one CPU worker with one thread, no GPU, 1,200 s wall limit and the pinned v1 packages and physics. v1.1 used 57.218 s worker-launch wall time and 245,522,432 bytes peak process working set. The fixed-horizon run used 72.250 s and 246,362,112 bytes. The corresponding complete local run directories, including verification outputs where generated, occupied 344,799 and 575,249 file bytes. Only one worker ran per protocol. [v1.1 ledger](s5b_v1_1/run.json) · [Fixed-horizon ledger](s5b_B_fixed_horizon/run.json)

Run these commands in the repository root with the existing `porousflow` Python to check hashes, frozen mask identity, histories and field-derived metrics. They use the archived evidence and require no new solve. At the fixed endpoint, the verifier recomputes the full confirmation from both saved field snapshots.

```powershell
python scripts/repeat_s5b_obstacle.py reports/s5b_v1_1 --verify
python scripts/s5b_fixed_horizon.py reports/s5b_B_fixed_horizon --verify
```

To regenerate the experiments with the existing pinned solver environment and original Smooth input, use fresh output directories. The v1.1 command returns process exit code 1 for the measured scientific gate failure, with full evidence in its output directory. The fixed-horizon worker exits 0 on its passing result. Both directories retain raw-byte hashes and normalized text hashes. Scoped Git attributes preserve the original JSONL and NPZ bytes.

```powershell
artifacts/s4_solver/env/Scripts/python.exe scripts/repeat_s5b_obstacle.py artifacts/replay-obstacle-v1-1
artifacts/s4_solver/env/Scripts/python.exe scripts/s5b_fixed_horizon.py artifacts/replay-obstacle-fixed
```
