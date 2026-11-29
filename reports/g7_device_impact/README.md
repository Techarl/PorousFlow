# CPU and released CUDA pressure predictions

The registered cross-device check uses the maximum absolute pixel difference divided by the original CUDA prediction's maximum absolute pressure on that geometry. It includes the full 160 × 128 output. The acceptance threshold is 0.0001. The archived numerical scores use the original CUDA exports. Both input modes of the CPU CLI returned identical values on the preselected development and ID geometries when given the same mask and the same three fill/core-plus-drop checkpoints. [Original CPU replay receipt](original_cpu_replay.json) · [Validation script](../../scripts/g7_verify_cpu.py)

The original exports exceeded the threshold on **2,369 of 2,394** model–geometry pairs across the 18 members on train and development. Their 49,029,120 paired pressure values had a maximum absolute difference of 2.0072 × 10⁻⁵ in fixture pressure units. The median, 95th percentile and maximum per-case pixel differences relative to the original prediction peak were 0.0590%, 0.1757% and 0.3759%. The largest absolute tap-drop difference across these pairs was 5.8081 × 10⁻⁷. On both preselected CLI cases all 18 members exceeded the threshold. The CLI check preserves this original failure on replay. [All member/device summaries](original_cpu_replay.json)

For the two primary contrasts, all nine primary members were also compared on all 210 successfully labeled geometries. The CPU pass used the sealed development exports for train and development and freshly ran the public checkpoint predictor in CPU batches of four on each remaining population. All 1,890 pairs exceeded the original peak tolerance. Across these nine members, the median and maximum absolute tap-drop changes were 1.48 × 10⁻⁸ and 2.96 × 10⁻⁷. The maximum tap change relative to the prespecified floored reference drop was 1.711%. The 12 registered contrast/endpoints on ID, familiar-family and high-porosity confirmation retained their direction and their registered favorable-result status. The same held on all 32 descriptive and confirmatory contrast/endpoints. Their 96 paired seed directions and all 1,890 predicted drop signs were unchanged. [Paired contrasts on both devices](paired_impact.csv) · [Full per-member measurements](device_cases.parquet)

The largest device shift relative to the true active-core pressure norm occurred on the high-porosity RSPM case `adam-rspm1-00243`, for fill/core-plus-drop seed 43. Its true drop was 1.844 × 10⁻⁷. The CPU/CUDA difference was 48.45% of the true core norm on this weak response. The original model's own core error was 525.26 times that norm, so the device shift was 0.0922% of its core prediction error. This case illustrates why the report gives both physical absolute differences and their denominators. [Weak-response case and quantiles](summary.json)

The command below re-evaluates both primary comparisons on CPU, including their paired group intervals. The first CPU test command writes the complete receipt and returns a nonzero status when the original CUDA export exceeds its predeclared numerical tolerance.

```powershell
python scripts/g7_verify_cpu.py --output "$env:TEMP/g7-original-device-tolerance.json"
python scripts/g7_device_effects.py --output "$env:TEMP/g7-device-impact"
```

