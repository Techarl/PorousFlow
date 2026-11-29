# Does Smooth pressure variation mostly follow the pressure drop?

On the 798 historical Smooth training rows, one weighted spatial mode explains **99.11%** of the centered, outlet-referenced fluid-pressure variation at 4 × 4 aggregation. Its fitted coefficient correlates with signed domain pressure drop (absolute Spearman ρ=0.99971 on training and 0.99929 on 100 development rows). Subtracting each geometry's measured linear pressure-drop trend cuts the centered energy to **0.980%** of its previous value; one mode then explains **67.15%** of what remains. The amplitude dominates this historical dataset, while the residual needs more spatial degrees of freedom. [Measured results and stopping histories](g6_smooth_pod.json)

| Representation | Centered train variance explained at rank 1 / 2 / 4 / 8 | Development rank-1 true-label reconstruction RMSE (lattice pressure) |
|---|---|---:|
| Entire decoded grid including solids | 99.39 / 99.51 / 99.60 / 99.68% | 0.00025782 |
| Active-fluid axial mean profile at 320 x stations | 99.78 / 99.90 / 99.95 / 99.98% | 0.00015253 |
| Active-fluid block means, weighted by observed cells | 99.11 / 99.72 / 99.82 / 99.87% | 0.00032763 |
| Same block means after linear trend removal | 67.15 / 77.59 / 83.54 / 88.52% | 0.00020186 |

The first two rows use standard centered snapshot POD. The last two use separately fitted weighted low-rank models at each rank. With varying masks, a single fully observed Gram matrix would include artificial solid values. We keep all 4 × 4 blocks, weight each block by its active fluid count and give empty blocks weight zero. Center using only observed training values at each location. Alternating weighted least squares estimates coefficients and modes with the same observation weights. Fractions describe the observed block means and exclude unresolved within-block fluctuations. The 30-iteration limit was reached for the rank-8 detrended fit, so its reported fraction is an attained value. The whole-grid row describes the released solid values as well as the pores.

Active cells belong to an eight-link connected component spanning both x ends on the stored mask. The analysis excluded 2,456 nonspanning pore-cell observations in training and 312 in development. All 898 geometries had a spanning path. Decode the published square-root target using the verified bounds, convert density to lattice gauge pressure, and subtract the active-fluid mean over the registered downstream tap. The linear trend passes through each row's two weighted domain taps at their actual mean x coordinates. The historical encoded-space 98.936% first-mode result used another observable. [Historical POD measurements](experiment_summary.md) · [Stored-grid readouts](../data/metadata/s4_readouts.json)

The development coefficients use the reference pressure and therefore give reconstruction diagnostics. They provide no geometry-only predictions. In the unified study, geometry must predict pressure and its amplitude without any reference-derived test scaling. A scalar predictor trained to predict drop and a low-rank coefficient predictor test whether the predictable variation is as compact as the observed pressure variation. Run `python scripts/g6_smooth_pod.py` in porousflow; the recorded CPU analysis took 30.08 s with three linear-algebra threads.

## Can geometry predict the amplitude?

Two prespecified scalar ridge fits used the original 798 training rows with their released weights and 100 official development rows. Both used 16 × 16 average pooling, train-only feature standardization and the same ridge penalty. One received fill and a zero second channel; one received fill and its signed distance. The measured target was the published-domain lattice pressure drop. There was no tuning. Both predictors accept geometry alone.

| Geometry representation | Drop MAE | Signed bias | p90 absolute error | R² | Spearman ρ |
|---|---:|---:|---:|---:|---:|
| Pooled fill | 0.0032163 | +0.0000318 | 0.0066419 | 0.417 | 0.751 |
| Pooled fill + SDF | 0.0024954 | −0.0003335 | 0.0049808 | 0.611 | 0.816 |

SDF lowered development MAE by 22.4% for this fixed linear predictor while increasing the magnitude of signed bias. This historical trial motivates measuring both field and drop errors on the new numerical reference. It does not identify a cross-family effect. The two CPU fits took 0.084 and 0.042 s excluding preprocessing, and the full worker took 21.0 s. Run `python scripts/g6_smooth_scalar.py`. [Trained weights, every development prediction and costs](g6_smooth_scalar/) · [Frozen specification](../data/metadata/g6_smooth_scalar.json)
