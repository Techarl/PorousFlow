# PorousFlow

**How much does a flow surrogate depend on the pore geometries it sees during training?** Adding 513 Rough geometries to a pressure-field model reduced its error on held-out Rough geometries by **74.45%**. In a separate permeability study, withholding one entire geometry family raised error on that family from **11.84% to 131.61%**. Both comparisons kept the evaluation images fixed.

[Interview talk and Q&A poster (PDF)](reports/interview/PorousFlow.pdf) · [PowerPoint](reports/interview/PorousFlow.pptx) · [中英讲稿与问答](reports/interview/speaker_notes.md) · [One-page poster](reports/interview/PorousFlow-overview.pdf) · [Experiments and limitations](reports/research_summary.md) · [中文研究报告](reports/final_presentation/README.md)

![A released Rough pore geometry, the simulated pressure field, and predictions from two training sets on the same lattice pressure scale.](reports/final_presentation/figures/pressure_example.png)

The example uses the middle row of the official Rough validation file. It shows the field before and after expanding the training set, using the original seed-42 fits. The study result below uses three seeds with matched starting weights. [Three-seed figure](reports/final_presentation/figures/pressure_matched_initialization.png)

## Two experiments

| | A · Where does pressure fall? | B · How well does geometry predict permeability? |
|---|---|---|
| Training data | 798 Smooth and 513 Rough geometry–field pairs | 3,147 eligible synthetic geometry–property pairs from three generator families |
| Target | A full 2D field of lattice gauge pressure, decoded using the bounds supplied with each LBM file | One effective permeability value per geometry from the publisher's finite-volume solver |
| Controlled comparison | Same FNO, starting weights and 1,640 updates. Seeds 42, 43 and 44 | Nine frozen model/target combinations. Compare raw K with ln K, then repeat on a held-out generator family |
| Main result | On 57 Rough validation images, field RMSE fell from 0.003681 to 0.000941 and pressure-drop MAE fell 62.30%. On 100 Smooth images the field change was small and inconsistent across seeds. | Internal MAPE on 675 images fell from 72.69% to 38.65% with log-target LightGBM. On the same 225 Voronoi test images, this model's MAPE was 11.84% with that family represented in training and 131.61% with it held out. |

The two supervised tasks use different physical targets and source protocols. The pressure study changes sample count and domain coverage together. The permeability study measures agreement with published numerical labels. None met the study's independent physical-validation standard. The 700 external slices come from two material specimens. [Pressure controls and confidence intervals](reports/final_a/README.md) · [Permeability results by family, material and K range](reports/final_b/README.md) · [Split and label audit](reports/final_audit/README.md)

## Read or reproduce a result

1. **See the experiments.** The six-slide talk introduces the filtration question, the papers that motivated each prediction target, and the two datasets before showing either result. Slide 7 brings the experiments together for questions. The same poster prints at 800 × 450 mm. The results report compares two archived models on the same image, `Voronoi1/00001`. [Talk and poster files](reports/interview/) · [Try one geometry](reports/research_summary.md#try-one-geometry-with-the-released-models)
2. **Check the archive.** From a Git checkout, run the command below with Python 3.11 or later. It verifies the frozen evidence, baseline Git objects, cohort sizes and checkpoint-replay coverage. It uses the Python standard library and needs no GPU or raw-data download.
3. **Inspect the individual cases.** The A table pairs the same geometries across conditions. B's prediction table joins to its geometry manifest on `sample_id`, so each error can be traced to a source, split and label tier. [A per-geometry scores](reports/final_a/init_matched_validation_groups.csv) · [B predictions](reports/final_b/matched_predictions.csv.gz) · [B geometry manifest](reports/final_b/eval_geometries.csv.gz)
4. **Run the models or rebuild a figure.** The reproducibility guide lists source downloads, the pinned FNO revision, CPU inference from checkpoints, full refits and the commands that regenerate the figures. Run jobs that regenerate reports in a separate checkout. [Reproduction commands](reports/final_presentation/REPRODUCE.md)

```sh
git clone --branch research/dual-task-expansion https://github.com/Techarl/PorousFlow.git
cd PorousFlow
python scripts/final_freeze.py
```

## How this could guide a filtration experiment

For two candidate media at the same fluid viscosity and face velocity, the first engineering question might be whether their clean pressure drops can be distinguished within the test tolerance. A useful pilot would hold out **whole specimens** of the target medium, compare predicted and measured pressure drops at the required flow rates, and send unfamiliar geometries or unresolved rankings to CFD or a bench test. The published 2D geometries provide a controlled way to study that validation design. Product-scale pressure loss, particle capture, fouling and service life would require additional evidence.

## Repository map

| Path | Contents |
|---|---|
| [reports/interview](reports/interview/) | Six-slide talk, bilingual speaker notes, slide images and a standalone research poster |
| [reports/final_presentation](reports/final_presentation/) | Scientific figures in PNG/PDF, Chinese report, commands and release checksums |
| [reports/final_a](reports/final_a/) and [reports/final_b](reports/final_b/) | Seed, model and cohort results with pointers to checkpoints and per-case predictions |
| [data/metadata](data/metadata/) | Source inventories, geometry IDs and reference qualifications |
| [scripts](scripts/) | Data preparation, fitting, scoring, plotting and verification |
| [Historical experiments and workbench](research/historical_experiments.md) | Earlier pressure benchmarks, interactive explorer, batch inference and their original protocols |
