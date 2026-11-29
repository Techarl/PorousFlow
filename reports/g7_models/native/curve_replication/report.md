# Native development learning curves across seeds

At each size, the three fill/mixed fits used 3,200 updates and evaluated the same 22 development geometries. The pressure floor and amplitude strata for this comparison come from the original 90 qualified training groups. Smaller prefixes therefore have more optimizer passes per group.

| Training groups | Balanced, seed 42 | Balanced, seed 43 | Balanced, seed 44 | Mean absolute score |
|---:|---:|---:|---:|---:|
| 26 | 13.31 | 27.84 | 13.27 | 0.00081943 |
| 58 | 6.746 | 6.004 | 5.23 | 0.00074569 |
| 90 | 4.195 | 3.449 | 3.8 | 0.00078715 |
| 111 | 4.479 | 3.273 | 3.89 | 0.00077747 |

| Training groups | Score | Seeds improved | Mean paired change | Range across three seeds | Paired development group 95% interval |
|---|---|---:|---:|---:|---:|
| 26 → 58 | absolute | 3/3 | -7.3737e-05 | [-0.00012684, -4.4627e-05] | [-0.00019093, 3.5543e-05] |
| 26 → 58 | balanced | 3/3 | -12.148 | [-21.839, -6.5632] | [-22.111, -6.37] |
| 58 → 90 | absolute | 0/3 | 4.146e-05 | [1.6649e-05, 7.3961e-05] | [-2.3227e-05, 0.00011164] |
| 58 → 90 | balanced | 3/3 | -2.1788 | [-2.5554, -1.4303] | [-3.1935, -1.1251] |
| 90 → 111 | absolute | 2/3 | -9.6796e-06 | [-2.2352e-05, 5.6227e-06] | [-9.3145e-05, 6.5304e-05] |
| 90 → 111 | balanced | 1/3 | 0.066016 | [-0.17545, 0.28399] | [-0.61543, 0.69272] |

Negative changes mean lower error. For the group interval, matched per-geometry errors are averaged over the three seeds before resampling entire development groups. The seed range describes the three observed optimizations. Enrollment closed under the original seed-42 rule before these descriptive repetitions.

![Three-seed learning curves](curves.png)

[All scored cases](per_case.csv) · [Scores by seed](scores_by_seed.csv) · [Paired changes and accepted draws](paired_changes.csv) · [Checkpoints and provenance](fit.json)
