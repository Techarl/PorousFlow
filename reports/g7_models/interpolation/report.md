# Can the pressure model fit eight known training geometries?

The amplitude-balanced FNO fitted the eight training fields to a mean ordinary relative core L2 of **4.51%** and a mean relative tap-drop error of **0.00665%**. The absolute-loss FNO reached 19.11% and 0.0391% on those same observations. Each eight-case fit reduced both core RMSE and absolute tap-drop error on every case relative to its corresponding formal 111-geometry checkpoint. All errors use weights loaded from disk after fitting. [Frozen inputs, scales and sample IDs](protocol.json) · [Per-case measurements](per_case.csv)

## Matched setup

Within each of 56 qualified QSGS and 55 qualified RSPM training groups, the first, second, third and fourth quartile-center ranks supplied one geometry each. Sorting used the numerical double-precision pressure drop and sample ID. Reference drops span 4.44805 × 10⁻⁶ to 1.82580 × 10⁻³. The two seed-42 runs used identical initial weights and the same eight-row permutations for 3,200 AdamW updates. Their terminal states were fixed in advance. Both retained the full training pressure scale 5.64884 × 10⁻⁴ and the mixed-loss drop floor 1.06402 × 10⁻⁵ in physical fixture units. Ordinary relative errors here use the actual denominator, including on the weakest case. [Absolute-loss fit](fill_drop-fit.json) · [Mixed-loss fit](fill_mixed-fit.json)

| Recipe and fit | Mean core RMSE | Mean ordinary core relative L2 | Mean absolute drop error | Mean ordinary relative drop error |
|---|---:|---:|---:|---:|
| fill_drop, formal selected | 4.8762e-05 | 206.868% | 1.4602e-06 | 3.06207% |
| fill_drop, eight terminal | 5.9406e-06 | 19.112% | 5.5942e-09 | 0.03906% |
| fill_mixed, formal selected | 0.00010014 | 55.939% | 1.5039e-05 | 3.79537% |
| fill_mixed, eight terminal | 7.3868e-06 | 4.507% | 1.8636e-08 | 0.00665% |

Means weight the eight geometries equally. Core errors use port-connected fluid between x = 16 and 143 inclusive. Tap means use x = 4…11 and x = 148…155. Field RMSE and absolute drop error share the benchmark's common pressure units. [Unrounded means](means.csv)

![Matched in-sample pressure errors](interpolation.png)

## Casewise comparison by true drop

Each numeric pair is the formal selected checkpoint followed by the eight-case terminal checkpoint. Percentages use ordinary per-geometry denominators.

### Absolute loss

| Geometry | True drop | Core RMSE | Core relative L2 | Absolute drop error | Relative drop error |
|---|---:|---:|---:|---:|---:|
| adam-rspm1-00140 | 4.448e-06 | 2.81e-05 → 2.6e-06 | 1341.19% → 124.03% | 8.49e-07 → 1.29e-08 | 19.0803% → 0.2903% |
| adam-qsgs5-00141 | 3.828e-05 | 2.95e-05 → 2.46e-06 | 110.25% → 9.17% | 1.42e-07 → 3.19e-09 | 0.3713% → 0.0083% |
| adam-rspm1-00286 | 5.076e-05 | 3.31e-05 → 2.59e-06 | 84.59% → 6.62% | 3.3e-07 → 2.24e-09 | 0.6505% → 0.0044% |
| adam-rspm3-00160 | 0.0001724 | 3.69e-05 → 2.46e-06 | 34.24% → 2.28% | 1.18e-06 → 5e-09 | 0.6857% → 0.0029% |
| adam-qsgs4-00132 | 0.0001735 | 3.35e-05 → 4.04e-06 | 30.70% → 3.70% | 5.25e-06 → 8.52e-09 | 3.0254% → 0.0049% |
| adam-qsgs1-00178 | 0.0003689 | 5.44e-05 → 6.61e-06 | 20.49% → 2.49% | 2.16e-06 → 2.87e-09 | 0.5862% → 0.0008% |
| adam-rspm2-00179 | 0.0005898 | 9.38e-05 → 1.18e-05 | 27.11% → 3.43% | 3.92e-09 → 2.89e-09 | 0.0007% → 0.0005% |
| adam-qsgs3-00099 | 0.001826 | 8.08e-05 → 1.49e-05 | 6.37% → 1.18% | 1.76e-06 → 7.14e-09 | 0.0965% → 0.0004% |

### Amplitude-balanced loss

| Geometry | True drop | Core RMSE | Core relative L2 | Absolute drop error | Relative drop error |
|---|---:|---:|---:|---:|---:|
| adam-rspm1-00140 | 4.448e-06 | 3.62e-06 → 2.56e-07 | 173.05% → 12.22% | 4.74e-08 → 2.81e-10 | 1.0663% → 0.0063% |
| adam-qsgs5-00141 | 3.828e-05 | 1.13e-05 → 1.03e-06 | 42.02% → 3.86% | 9.31e-07 → 1.38e-09 | 2.4330% → 0.0036% |
| adam-rspm1-00286 | 5.076e-05 | 1.76e-05 → 1.1e-06 | 45.02% → 2.82% | 9.3e-07 → 1e-09 | 1.8319% → 0.0020% |
| adam-rspm3-00160 | 0.0001724 | 3.97e-05 → 2.76e-06 | 36.78% → 2.56% | 7.33e-06 → 1.91e-09 | 4.2508% → 0.0011% |
| adam-qsgs4-00132 | 0.0001735 | 2.78e-05 → 5.11e-06 | 25.50% → 4.69% | 1.57e-05 → 3.05e-08 | 9.0569% → 0.0176% |
| adam-qsgs1-00178 | 0.0003689 | 7.05e-05 → 9.2e-06 | 26.55% → 3.47% | 3e-05 → 4.23e-08 | 8.1245% → 0.0115% |
| adam-rspm2-00179 | 0.0005898 | 0.000232 → 1.57e-05 | 67.20% → 4.55% | 1.63e-07 → 6.29e-08 | 0.0276% → 0.0107% |
| adam-qsgs3-00099 | 0.001826 | 0.000398 → 2.39e-05 | 31.39% → 1.88% | 6.52e-05 → 8.8e-09 | 3.5720% → 0.0005% |

## What the weakest case reveals

The weakest RSPM geometry exposes a spatial error despite an accurate scalar. Its absolute-loss eight-case predictor had 0.2903% drop error but 124.0% core relative L2. A zero field has 100% ordinary relative L2 on this target. The mixed eight-case predictor reduced the corresponding spatial error to 12.22% and its drop error to about 0.0063%. Across all eight cases the mixed fit improved average relative errors while its absolute core RMSE and absolute drop MAE exceeded those of the eight-case absolute-loss fit.

The optimizer and representation can therefore fit nearly the entire pressure amplitude of this small panel, including the weakest training response. Uniform absolute loss still underfits that case's spatial field under concentrated training. The full-data and eight-case runs each received 3,200 updates, with 25,372 and 25,600 total training presentations respectively. Each small-panel case receives 3,200 individual presentations. The formal full-data control selected updates 3,040 and 1,120 for absolute and mixed loss using the original development criterion. The small-panel control uses terminal update 3,200. These differences in exposure per geometry and checkpoint rule limit attribution of the error gap. Eight familiar geometries and one seed do not establish performance on unseen shapes.

## Cost and reproduction

The serial GPU job used 340.40 s (0.09455 h) of its 0.35 h budget, including setup. Individual fits took 167.25 and 172.00 s with a peak CUDA allocation of 293,708,800 bytes. The separate addendum contains two terminal checkpoints and one compressed comparison archive, 4,371,816 bytes in total. The 690b907 native release remains the original model comparison. [Release hashes](release.json) · [Independent-directory CPU replay](replay.json)

Use the published geometry, x2 label and native model releases. The first command verifies the frozen samples and both small and formal weights and compares the recomputed outputs to the existing release. The second also records its own files in a new or empty directory. An independent-directory run reproduced all 32 pressure arrays and both metric tables exactly. For a fresh retraining checkout use the preregistration revision `49f421e` with the required input releases restored and run `prepare`, then `train`. The paired fits use the same recorded initial-state hash and 3,200-batch ordering hash.

```powershell
python scripts/g7_interpolation.py evaluate
python scripts/g7_interpolation.py evaluate --output artifacts/g7_interpolation_replay/fresh
python scripts/g7_interpolation_figure.py
```
