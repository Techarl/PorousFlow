# Independent verification of study inputs

Run `python scripts/g6_verify_study_inputs.py --stage controls` from the project root in the training environment. It checks the frozen geometry split, source bytes and native projections, then independently reconstructs active pores with an explicit eight-neighbor traversal from both open ports. It loads no LBM package. The default controls stage verified all nine synthetic geometry × grid/drive references.

Each passed solver directory contains its registered core identity, implementation/configuration digest, complete monitor history and final native tensors. The verifier checks those identities and replays the stop rule for every recorded window. It reconstructs lattice pressure from density, applies the outlet reference and fixed taps, checks the mass and Mach number, recomputes center-based mass flux and compares the final face-flux range and ports to the link ledger. A five-window mass/drop change can be independently recovered from the trace. Stored historical pressure/velocity change norms and interior transported face values are checked for consistency with the rule. Direct reconstruction of those historical norms and population fluxes would require additional archived fields or the full lattice distributions.

Use `--stage development` for train/dev job progress. Terminal failures count by their recorded reason. Missing terminal records are reported as pending. The all-stage command verifies every label, checks that all evaluation reference hashes equal the audited artifact hashes, and emits the row-level audit at `reports/g6_input_verification_all.json`. It requires a finished model-selection seal and the matching completed evaluation record before accessing locked references.

```powershell
python scripts/g6_check_split.py
python scripts/g6_verify_study_inputs.py --stage controls
python scripts/g6_verify_study_inputs.py --stage development
python scripts/g6_verify_study_inputs.py --stage all
```

To regenerate the environment inventory, use `python scripts/g6_environment.py` in the existing porousflow environment. It records both Python versions, the 141 training and 154 numerical-environment package entries, physical memory, processor, GPU, driver, compute capability and PyTorch CUDA build. The numerical queue separately enforces the pinned solver packages. [Execution environments](g6_environment.json) · [Control verification](g6_input_verification_controls.json)
