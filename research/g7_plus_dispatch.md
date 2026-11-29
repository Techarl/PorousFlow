# Independent modeling requests during G7

The main G7 checkout owns dispatch, the existing GPU lock and the cumulative resource ledger. Requests live at `C:/PorousFLow/parallel_jobs/g7_plus/request_<job_id>.json`. The scheduler reads new files at natural checkpoints and reports the actual exit state, time, output identities and diagnostic log in `receipt_<job_id>.json` beside the request. The requesting window can prepare an independent worktree and read receipts while G7 is running.

Include the worktree and code revision or digest, worker entry point and arguments, required inputs, expected output paths, and estimated and maximum GPU time. Include expected RAM, disk, downloads and any reference solver use. A short description of the question and which training and development groups enter fitting makes it possible to check the scientific boundary. The scheduler can interpret equivalent field names. Write the request through a temporary file and rename it when complete.

An example for a prepared worker looks like this. Substitute actual existing paths, revision and estimates.

```json
{
  "job_id": "pressure-head-dev",
  "worktree": "C:/PorousFLow/worktrees/g7-plus",
  "revision": "<actual Git commit>",
  "command": ["python", "scripts/example_experiment.py", "--split", "train-dev"],
  "inputs": ["<frozen split>", "<training/development references>"],
  "outputs": ["<separate experiment output directory>"],
  "estimated_gpu_seconds": 240,
  "max_gpu_seconds": 360,
  "reference_solver_processes": 0
}
```

The 2 GPU job-hours allocated to modeling are part of the original cumulative 8 hours. One GPU job can run at a time. Primary reference and verification jobs keep their reserved resources. Current numerical workers own the central solver queue, with two lanes for the whole host. Model training and inference use a reviewed worker launched by this main scheduler. The worker's outputs belong to the exploration worktree or its own results directory. Its runtime is charged once to the main GPU ledger. A scheduling deferral records the reason and can be reconsidered when resources become available. The frozen G7 split, models, primary predictions, thresholds and conclusions retain their original identities. [Cumulative resources](../reports/g7_resources.json)
