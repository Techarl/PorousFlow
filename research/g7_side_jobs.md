# Running a reviewed G7+ worker

The primary operator inspects the inbox at natural checkpoints. The dispatcher handles one explicitly named request per invocation. It uses the existing G7 device lock and ledger. Use the project's Windows Conda interpreter and the primary checkout at `C:/PorousFLow/repo`.

```powershell
$py = "C:/Users/10664/.conda/envs/porousflow/python.exe"
$req = "C:/PorousFLow/parallel_jobs/g7_plus/request_example.json"
& $py scripts/g7_side_job.py inspect $req --worktree C:/PorousFLow/repo/.worktrees/example
```

The inbox accepts the requesting team's JSON schema. Inspect prints its content, SHA-256, and the Git HEAD and tree digest of the supplied working directory. Review the code, input paths, intended computation, expected runtime, hard limit, and pending primary jobs. The approved underlying worker runs exactly the given argv with the reviewed Git worktree as its working directory. Use a worker entry point that performs the calculation directly and delegates GPU accounting to the parent. The checker also holds the two standard side-worktree meter locks during execution. This workflow runs reviewed project code with the operator's Windows privileges.

Store the normalized approval separately. This example uses placeholders for all fingerprints and estimates.

```json
{
  "kind": "gpu",
  "request_sha256": "<raw incoming file SHA-256>",
  "worktree": "C:/PorousFLow/repo/.worktrees/example",
  "head": "<reviewed Git HEAD>",
  "tree_sha256": "<reviewed working-tree digest from inspect>",
  "unmetered_worker": true,
  "argv": ["python", "scripts/example_worker.py", "--config", "configs/example.json"],
  "estimated_seconds": 60,
  "hard_seconds": 90,
  "outputs": ["artifacts/example/result.json"],
  "network": "none"
}
```

The tree digest binds HEAD and the bytes of modified or untracked nonignored files. Include an `inputs_sha256` mapping for external or Git-ignored scientific inputs, including indirect dependencies read by the worker. Literal ignored or external scripts and configuration arguments require their keyed hashes. The alias `python` selects the dispatching interpreter. A different executable outside the reviewed checkout requires `executable_sha256`. The worker owns only the reviewed output paths. A reviewed output directory is inventoried recursively. Outputs can also use the shared inbox or explicitly listed `extra_product_roots`. Paths in the primary checkout are reserved apart from an independently verified nested worktree.

An online job also declares `downloads` with retained paths, and `transfer_counter` with a path, dotted JSON integer field and mode. For example, `{"path":"artifacts/fetch.json","key":"transport.bytes_received","mode":"per_job"}` reads the worker's measured bytes received for this job, including failed attempts. The `cumulative` mode subtracts the counter's value at dispatch. A missing fetch receipt leaves the byte count null. Once the missing receipt is available, repeat the same invocation to finish accounting. The main operator reviews the transport counter's scope and that it covers failed transfers.

```powershell
$approved = "C:/PorousFLow/parallel_jobs/g7_plus/approved_example.json"
$checksum = (Get-FileHash -LiteralPath $approved -Algorithm SHA256).Hash
# Set the actual reservation for the existing primary jobs before dispatch.
$reserveMainSeconds = 1800
& $py scripts/g7_side_job.py run $req --review $approved --review-sha256 $checksum --reserve-main-s $reserveMainSeconds
```

The hard cap plus ten seconds of cleanup must fit the 7,200-second side allowance, the shared eight-hour envelope (including G6, existing G7 jobs, the existing five-minute reserve and the operator's main reservation), and the study deadline. GPU work uses the sole primary meter stage `side-g7plus-<job_id>`. Windows binds the suspended process to a kill-on-close Job Object before execution. The hard timeout or loss of the parent kills the process tree. `cpu_qa` hides CUDA and bypasses the GPU meter. `cpu_solver` is deferred to the existing single-worker primary numerical queue.

Read `receipt_<job_id>.json` and `log_<job_id>.txt` in the shared inbox. The authoritative receipt is also published at `artifacts/g7_plus/receipts/receipt_<job_id>.json`. It records version, argv, process exit, main meter path, log and output SHA-256, new retained bytes and actual network accounting. `product_bytes` is the sum of positive file-size changes across reviewed outputs and downloaded files, counted once per resolved path. `download_bytes` is the transport counter difference and can exceed retained bytes. The receipt's GPU seconds point to the accounting already present in the main ledger.

An unlaunched deferred or rejected request can receive a new review of the same incoming bytes. A completed request verifies its original outputs on replay. Failed, timed-out or interrupted jobs retain their evidence. To continue such a worker, submit a new reviewed ID pointing to its recovery checkpoint and record that input hash. If an external interruption left the primary meter open, repeating the original invocation reconciles the record under the primary lock. Where elapsed time is unknowable, a conservative budget charge is marked `wall_seconds_is_upper_bound` in the meter and `gpu_charge_upper_seconds` in the receipt. `gpu_wall_seconds` then remains null.

Run the CPU-only verification with `python -m pytest -q tests/test_g7_side_job.py`. The tests create temporary Git trees, synthetic inboxes and a mock GPU meter, including a real Windows process-tree timeout.
