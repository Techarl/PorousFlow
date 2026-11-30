# Which pore geometries does a flow surrogate cover?

Adding 513 Rough examples to a Smooth-trained pressure model reduced error on the 57 Rough validation fields by **74.45%** at fixed model size, initial weights and update count. A second experiment exposed the cost of a gap in coverage. A permeability regressor scored **11.84% MAPE** on Voronoi images when it had trained on other Voronoi images, and **131.61%** on the same images when its training set excluded that family. For a filtration engineer deciding whether to simulate a new medium, the source of the geometry matters as much as the headline test score.

## A · Predict the pressure field

1. Read the four published sandstone HDF5 files. Keep the original two-dimensional grid and fractional solid fill. Each training example pairs one geometry with one simulated full pressure field. Fit on 798 Smooth examples alone or 798 Smooth plus 513 Rough. The official evaluation contains 100 Smooth and 57 Rough geometries. Detected geometry groups are disjoint across fitting and official evaluation. The original parent-specimen lineage is unresolved. [Dataset and grouping](dual_a_cpu/README.md)
2. Undo the publisher’s encoding for each source file. For encoded density `z`, compute `rho = low + (high − low) × z²`, then lattice gauge pressure `p = (rho − 1) / 3`. Smooth train and validation both store density bounds [0.9999266267, 1.1068234444]. Rough train and validation both store [0.9995691180, 1.0525214672]. The training target is always `p / 0.01`; inference multiplies the network output by 0.01. The local pipeline uses the published bounds and a fixed scale, with no scaler fitted to validation labels. The publisher’s original choice of extrema and an SI pressure calibration remain unknown. [Data loader and loss](../scripts/dual_a_deep_train.py) · [Inverse transform](../scripts/s4_protocol.py)
3. Fit the same 531,009-parameter Fourier neural operator (FNO) for 1,640 AdamW updates at batch size four. Pair the training conditions at seeds 42, 43 and 44. An upstream import consumed random numbers in the original experiment. The matched comparison reconstructs each combined run’s starting weights and checks the actual Smooth-only starting weights against their digest before training. [Initial-state evidence](final_a/init_audit.json)
4. For each image, weight squared field errors by the fluid fraction and take the square root. Average those per-image RMSEs within each domain. Pressure drop uses the difference between fluid-weighted mean pressures in the first and last 12 grid columns. Resample matched geometry groups within each domain 4,000 times to obtain the 95% intervals. Each interval holds the three fitted seed pairs fixed. [Paired metrics and intervals](final_a/init_matched_paired_changes.csv)

| Official validation | Mean field RMSE, Smooth only → combined | RMSE reduction (95% interval) | Pressure-drop MAE, Smooth only → combined |
|---|---:|---:|---:|
| Rough · 57 | 0.003681 → 0.000941 | 74.45% (65.49% to 80.85%) | 0.003428 → 0.001292 |
| Smooth · 100 | 0.000922 → 0.000917 | 0.58% (−13.78% to 16.20%) | 0.001452 → 0.001397 |

The Rough RMSE reductions by seed were 76.50%, 73.82% and 72.70%. The change in Smooth RMSE varied in sign. On Rough, the combined FNO’s mean per-image relative L2 error remained 1.093, compared with 1.000 for predicting zero everywhere. Absolute error fell substantially while small-amplitude fields remained difficult in relative terms. The experiment changes both training count and Rough representation. It establishes the benefit of adding this particular sample set. [Seed results](final_a/init_matched_seed_metrics.csv) · [Example field and predictions](final_presentation/figures/pressure_example.png)

## B · Predict publisher-reported effective permeability

1. Match each geometry image to the publisher’s FVM result. Exclude three inconsistent records from 4,500 synthetic candidates. Group across folders by release ordinal before splitting into 3,147 fit, 675 development and 675 internal test images. The 675 test images cover three generator families and 45 release ordinals. Historical studies had already allocated 55 of these images. The current fit and model-selection steps exclude all 675. [Sample and group audit](final_audit/README.md)
2. Compare nine frozen predictors, including a five-feature LightGBM regressor using porosity, minimum and harmonic open fraction, interface density and clearance. Fit separate regressors to K and natural-log K. The latter returns `exp(predicted_log_K)` with no residual smearing or other bias correction. Exponentiating a fitted conditional mean of log K generally estimates a conditional geometric mean. A conditional arithmetic mean on the original scale would require a further distributional assumption or calibration. [Training implementation](../scripts/dual_b_models.py)
3. Report errors on identical held-out rows. MAE and R² use the publisher’s numerical K scale. APE uses published K as its denominator, including when a raw-target model predicts a nonpositive value. Log-MAE averages the absolute natural-log prediction error over positive predictions; both LightGBM fits have 675 valid rows. [Nine-model comparison](final_b/cohort_metrics.csv)

| LightGBM target | MAE | R² | Log-MAE | Mean APE (MAPE) | Median APE | 90th percentile APE |
|---|---:|---:|---:|---:|---:|---:|
| K | 2.65 × 10⁻⁵ | 0.971 | 0.401 | 72.69% | 21.26% | 160.22% |
| ln K | 2.75 × 10⁻⁵ | 0.967 | 0.300 | 38.65% | 15.39% | 77.41% |

Low K values explain part of the gap between mean and median percentage errors. For log-LightGBM, the five images in [10⁻⁷, 10⁻⁶) have a mean APE of 547.08% and a median of 154.87%. The next decade contains 148 images with a mean APE of 76.54%. The archive includes every observed family–decade combination for all nine predictors. [Family and K-decade counts and metrics](final_b/internal_family_k_decade.csv)

### Target choice and family coverage on the same 225 Voronoi images

| LightGBM training target | Other Voronoi images in training | Entire Voronoi family withheld |
|---|---:|---:|
| K | 32.95% MAPE | 176.87% MAPE |
| ln K | 11.84% MAPE | 131.61% MAPE |

The evaluation IDs, published K values, percentage-error denominator and all 225 rows match in each cell. Excluding the family also reduces the fit set from 3,147 to 2,097 images. Both target choices perform worse under this change. Geometry descriptors, connectivity and shifts in the K distribution are plausible contributors; this comparison does not isolate a mechanism. [Family results](final_b/synthetic_family.csv) · [Family-withheld results](final_b/out_of_family_or_folder.csv)

The 4,497 eligible synthetic labels and 400 aluminum-foam slices meet the project’s Tier 2 checks for publisher-value consistency. None meets its Tier 1 independent physical-validation standard. All 300 carbon-electrode slices exceed the published continuity-residual tolerance (Tier 3). Foam and carbon each come from one parent. On the 392 foam slices outside the original eight-slice audit, the VGG19 architecture control achieved 9.62% MAPE against published K. Agreement on slices from one specimen leaves open how well a new filter medium will be predicted. [External comparisons](final_b/README.md)

## Reproduce the checks

### Try one geometry with the released models

This example runs two fitted estimators on the first internal Voronoi image in sample-ID order. It uses only files in the checkout. In the project Python environment, install LightGBM 4.6.0 (`python -m pip install lightgbm==4.6.0`), then run the following Python from the repository root. The inputs are five measurements from the same image. The two numbers estimate K on the publisher's scale.

```python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

base = Path("reports/dual_b_models/final_stb")
cases = pd.read_csv(base / "split_features.csv").set_index("sample_id")
case = cases.query("family == 'Voronoi' and split == 'internal'").sort_index().iloc[:1]
columns = ["porosity", "min_open", "harmonic_open", "interfaces", "clearance"]
print(case.index[0])
for training in ["group_holdout", "unseen_Voronoi"]:
    path = base / "log_target/fits" / f"published_sensitivity_{training}_lightgbm_log.joblib"
    predicted_k = np.exp(joblib.load(path).predict(case[columns]))[0]
    print(f"{training:16s} {predicted_k:.6g}")
```

For `Voronoi1/00001`, the model trained with Voronoi gives **0.000426051** and the model trained without it gives **0.000412487**. The published value is **0.0004113**. On this particular image the family-withheld prediction is closer, even though that model has much higher mean error across the 225-image panel. [Per-image targets and scores](final_b/matched_predictions.csv.gz)

### Audit the full comparison

From the repository root, use the project’s `porousflow` environment with LightGBM 4.6.0 and the four sandstone HDF5 files. Point `--sandstone` at the directory containing those files. The check runs on CPU, reads the archived outputs and fits no models.

```sh
python scripts/final_freeze.py
python scripts/check_research_summary.py --sandstone data/raw
```

The second command checks all 1,468 stored fields against the targets supplied to the training loader, re-pairs the case IDs and recalculates the uncertainty intervals for both pressure protocols. It also recomputes the nine-model internal error strata and recreates the four Voronoi comparisons from saved estimators. For full weight replay, data acquisition and training commands, use the [reproduction guide](final_presentation/REPRODUCE.md). The [field comparisons](final_presentation/figures/pressure_matched_initialization.pdf) and [permeability transfer figure](final_presentation/figures/permeability_transfer.pdf) are available as vector PDFs.
