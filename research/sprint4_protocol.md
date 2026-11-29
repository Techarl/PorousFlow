# External geometry development pilot

Start from the clean main checkout at a51f4bd. No repository AGENTS.md was present. The preceding physical readout and workbench remain available. This extension uses official Smooth development data and frozen scalar decoder C. Pilot files used for integration or analysis are ineligible for the final external test.

| Work | Preregistered protocol |
|---|---|
| Compact repeat | Reuse decoder-b3f03600e6/C-42. Train only seeds 43 and 44 using identical 798 rows, 50 epochs, 8×8 modes, width 32, padding 8, two layers, batch 4, FP32 AdamW, LR 0.0025, weight decay 0.0001, gradient clipping 0.1, two warmup epochs and cosine decay. Fixed epoch 50. Check archived config and members before aggregation. |
| Standard ensemble | Seeds 42, 43, 44, 80×64 modes, fixed epoch 50. Average encoded fields and decoded fields separately. Population SD of member predictions, spatial RMS over full stored grid. Population SD of individual drops. Compare ranks with per-row field and absolute drop errors, reporting Spearman and top-ten overlap with stable row-order ties. No probability calibration. |
| Geometry | Target 16, ceiling 32 starts including failures. Freeze source selection before scores. Record original hash, polarity, transforms and parents. Use geometry-only inference when physical references are absent. |
| Solver | Require original D2Q9/TRT protocol, simple reference and historical bridge. Register numerical conditions before solving. Do not substitute the external FVM pressure or a new solver. |
| Resource limits | Local only. New downloads 2 GiB, 6 GPU job-hours, derived files 10 GiB warning levels. Solver jobs initially capped at 20 min each. Stop starting expensive work near a limit. Initial free C: 83,862,052,864 bytes. Single long GPU slot. |
| Physical quantities | Source predictions always use source bounds. Compare in common units only with declared compatible references. Separate full-domain buffer drop, material-face proxy, density difference, historical inlet statistic and encoded metrics. Pa and permeability require calibration and flow evidence. |

At entry Python 3.11.18, torch 2.11.0+cu128, CUDA runtime 12.8, PyArrow 20.0.0, driver 596.47 and RTX 3070 Ti Laptop 8192 MiB were verified. See the execution plan for dependencies and acceptance criteria.
