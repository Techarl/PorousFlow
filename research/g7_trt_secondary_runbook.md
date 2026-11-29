# Running the conditional fixed-prediction study

Start in the repository root with the existing `porousflow` environment. The main scheduler owns dispatch and the single GPU. All scientific quantities use the common fixture units per unit depth. The [geometry preregistration](g7_trt_secondary_panel.md) and [24 frozen identities](../data/metadata/g7_trt_secondary_panel.json) determine membership and order.

```powershell
python scripts/g7_secondary_queue.py status
```

The terminal five-control report supplies the two physical statuses and signed resistance and shared-core pressure changes for every control on each adjacent pair. All five passing on the same bracket opens production at its lower height. A pending follow-up keeps fallback on hold. If the completed follow-up leaves every common bracket unqualified, only QSGS2/00052 and Voronoi1/00229 enter individual feasibility on the highest adjacent bracket with a recorded timed finer attempt. The order, model and input digests remain available for independent replay.

The following commands accept the seconds reserved for outstanding main numerical work and outstanding GPU work, including commissioned worktree jobs. Set the two PowerShell variables to the scheduler's current reservations. They must be supplied explicitly. The quote prints cumulative costs of the registered balanced prefixes from actual control and completed prefix timings. A production prefix of 2 means four geometries, two per role. The later prefixes are 4, 8 and 12 per role. The fallback prefix is 1 per role and includes two grids per case. Complete the earlier increment before reserving the next one.

```powershell
python scripts/g7_secondary_queue.py quote --reserve-reference-s $otherReferenceSeconds --reserve-gpu-s $otherGpuSeconds
python scripts/g7_secondary_queue.py reserve --prefix $prefix --reserve-reference-s $otherReferenceSeconds --reserve-gpu-s $otherGpuSeconds
python scripts/g7_secondary_queue.py run-next --prefix $prefix --reserve-reference-s $otherReferenceSeconds --reserve-gpu-s $otherGpuSeconds
```

Before the third command, the main scheduler must have allocated the existing kinetic GPU slot and restricted concurrent host solvers to at most one. Each invocation starts at most one bounded worker through the central Windows process-tree timeout and GPU meter. Repeat at the next natural dispatch point, using the then-current reservations. Each completed attempt keeps its position, wall seconds, exit status and output digests. An interrupted allocation recovers through its original meter. After recovery, the next invocation moves on. A budget deferral exits with status 3 and saves the remaining individual IDs, costs and balances; a subsequent reserve or run can reassess them. A scientific failure remains in the denominator.

The cumulative numerical ledger charges a fallback attempt against both the six-hour qualification allowance and the 24-hour solver allowance. Once all five controls establish one common bracket, signed production orders charge their solver time against the 24-hour allowance. Both modes also consume the same eight-hour GPU allowance. The resource reader verifies the five actual controls, policy and geometry fingerprints, issuing order, original dispatch, meter identity and time. An unsigned or unverifiable result in the production directory is conservatively charged to qualification. Reserved seconds support admission. The ledgers charge terminal actual seconds or the original explicitly marked interruption bound. No data download is needed. [Charge verification](../scripts/g7_secondary_accounting.py) · [Scheduler](../scripts/g7_secondary_queue.py)

For an analyzed prefix, write into a fresh directory. The same command can be repeated into another fresh directory for comparison.

```powershell
python scripts/g7_secondary_score.py --prefix $prefix --output reports/g7_trt_secondary/first-score
python -m pytest -q tests/test_g7_secondary_trt.py
```

The scorer verifies the original arrays, native mask and signed order before reading or scoring a qualified new field. Raw density, common pressure, measured downstream flux, the final eight passing windows and tap gauge are checked again. The archived CUDA model exports are used wherever available. When the original MAC case failed and therefore has no archived prediction, the frozen CPU weights can supply a separately tagged TRT-only prediction. The five-feature profile and POD predictions use their frozen geometry-only coefficients. Common-mask paired scores use each reference's own outlet gauge, the same two taps and the unchanged floors from the 111-fit geometries.

`enrollment.csv` and `coverage.csv` retain assigned cases, physical and numerical failures, deferred stages and MAC availability. `predictions.csv` stores individual signed and absolute prediction errors, observed and commanded flow, resistance and floors per reference and support. `reference_changes.csv` records numerical changes and marks same-grid MAC comparisons. `case_contrasts.csv`, `seed_contrasts.csv`, `seed_group_effects.csv` and `group_contrasts.csv` show model comparisons and the change of those comparisons from MAC to TRT. Whole-group means follow the three-member per-case mean. At 8 and 12 assigned cases per role the table includes descriptive 95% whole-group bootstrap intervals when at least two groups contribute. `receipt.json` stores the actual population, sources, units, thresholds and table hashes. The earlier MAC-driven choice of these populations limits the interpretation to secondary reference sensitivity.

The [CPU test](../tests/test_g7_secondary_trt.py) constructs synthetic control/dispatch ledgers and checks mixed-bracket rejection, resource classification and resumption, per-case fallback gates, own/common masks, commanded versus measured flow, seed averages and group intervals. These fixtures do not consume a newly enrolled case or execute the solver.
