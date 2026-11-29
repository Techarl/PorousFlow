# CPU and CUDA precision on frozen native pressure predictors

With the same model weights, inputs and original batch sizes, CUDA reproduced all 2,520 archived pressure arrays element for element. CPU single-geometry inference differed from 2,459 of those arrays by more than the registered field tolerance. Disabling TF32 and matching the training-time cuDNN settings brought every tested CPU/CUDA difference within tolerance. The original arrays remain the inputs to the primary scientific results. [Device and archive fingerprints](receipt.json)

The sample is 210 qualified geometries evaluated with three seeds of fill/core-plus-drop, SDF/core-plus-drop, fill/mixed and the multiscale CNN. Each difference is the largest absolute difference anywhere in the complete 160 × 128 field divided by the largest absolute pressure of the comparison field. The threshold equals 0.0001. For the hydraulic readout we average the fixed tap slabs in float64. The percentage denominator is the numerical reference drop with a floor at 1% of median training drop.

| Compared modes | Above field tolerance | Largest field difference / peak | Largest absolute drop difference | Largest drop difference / floored truth |
|---|---:|---:|---:|---:|
| Default CUDA, original batches, against archived arrays | 0/2,520 | 0 | 0 | 0 |
| CPU single against archived arrays | 2,459/2,520 | 3.760 × 10⁻³ | 5.808 × 10⁻⁷ | 1.711% |
| CPU single against strict CUDA, original batches | 0/2,520 | 2.243 × 10⁻⁵ | 1.253 × 10⁻⁹ | 0.00862% |

All 1,890 primary FNO cases exceeded the field threshold under the original CPU-to-CUDA comparison. The CNN exceeded it on 569 of 630. The largest fractional pressure-field difference under strict CUDA for any primary FNO was 1.092 × 10⁻⁵. [All subject and mode comparisons](cohort_cases.csv) · [Recipe summaries](cohort_summary.csv)

## Separating precision from batch size

Each of the 18 frozen models was also tested on the first qualifying development and ID-confirmation geometry. The observed CUDA defaults enabled TF32 for cuDNN convolution and disabled it for matrix multiplication. Turning off only cuDNN TF32 reduced the largest CPU-single versus CUDA-batch difference across these 36 probes from 9.578 × 10⁻⁴ to 3.838 × 10⁻⁶. Subsequently enabling deterministic cuDNN changed the CUDA predictions by at most 9.061 × 10⁻⁷ of their peak. cuDNN benchmarking was disabled throughout. This identifies convolution precision as the main measured contributor on these probes.

All 36 single-geometry versus original-batch CUDA differences exceeded the threshold with the original settings. The maximum was 1.001 × 10⁻³. With the strict CUDA settings the maximum over the same 36 comparisons was 8.158 × 10⁻⁷. Reproducing the archived predictions exactly requires the original mode and role-batch layout. The 220.68-second metered diagnostic included CPU calculation, GPU calculation, field verification and writing the companion observations. [Per-model probes](probe_cases.csv) · [Forward and transfer timings](forward_timings.csv)

## Deployment

The public command now records its precision mode and effective backend flags in the generated NPZ. CUDA defaults to the strict training-time flags. The optional `--cuda-mode original` restores the recorded original environment flags. Both settings reproduced their corresponding single-geometry probe exactly when exercised through separate CLI processes. The strict CNN development case returned Δp = 0.000574468887 and R = 17.95215. The original-mode fill/mixed ID case returned Δp = 0.000129041710 and R = 4.03255 in common fixture units. [Actual commands and outputs](deployment.json) · [Reproduction instructions](../../../../research/g7_model_replay.md)
