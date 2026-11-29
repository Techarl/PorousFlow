# Adam native FVM numerical audit

All 16 selected JPEGs have a unique matching pressure–velocity map, convergence history and folder summary row. The 8 carbon runs reached the code's permeability plateau, and all ended above their declared continuity tolerance. The 8 foam histories show the same stopping pattern, with unknown run settings. The maps and scalar labels support development diagnostics. A conservation-verified external reference remains open. [Sample-level numerical results](adam_fvm_numerics.json) · [Publisher files and hashes](../data/metadata/adam_fvm_reference_v1.json)

## What the files establish

The sample key is the folder plus the five-digit image number. The code checks SHA-256 before parsing, matches the integer image number in the same folder summary, and checks every PUV coordinate. For each 128 × 128 grid, the zero-pressure mask agrees pixel-for-pixel with the native JPEG threshold at intensity 150. Every solid cell has zero exported U and V. Each summary porosity agrees with the JPEG to its six printed decimal places, and its final K and R match the last active history row exactly. The 262,144 checked coordinates span two parent materials, with both foam halves sharing a parent. [Audit implementation](../scripts/audit_adam_fvm.py) · [Sample index](../data/metadata/adam_fvm_reference_v1.json)

The carbon folder includes its input deck, GPU source, binary, job script and run stdout. The job script names the carbon directory and compiles the supplied main file. These are folder-level execution records. The foam folders supply fields, histories and summaries. Their observed headers, mask conventions, trace lengths and port pressures match the carbon format. Their input decks, executable identity, viscosity, length scale and precise transverse boundary conditions remain undocumented at the folder level. [Adam v2 release](https://doi.org/10.17632/576dvrrsdx.2) · [Provenance index](../data/metadata/adam_fvm_reference_v1.json)

## Native grid, boundary and field units

In the carbon implementation, the solver reads a grayscale JPEG and marks intensity below 150 as fluid. The flood fill starts at the two pressure ports, traverses four face neighbors and wraps across the top and bottom. Fluid reachable from either port participates, including dead ends. The code pins disconnected pores at the outlet pressure and solids at zero. It sets obstacle-normal face velocities to zero. The pressure equation explicitly pins the centers of participating cells in the first and last x columns. Positive x runs to the right. Exported coordinates are integer column and row indices with the row increasing down the image. U and V are averages of neighboring staggered faces, written to six decimal places. The recovered arrays use native row/column order. [Released solver header](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/bb7e79e1-9b62-43b9-8e02-66480759dfae/file_downloaded)

The carbon deck gives W = H = 0.1 m, mesh amplification 1, density 1000 kg/m³, dynamic viscosity 0.001 Pa·s, relaxation 0.1 and pressure ports 100 and 99.99 Pa. With the square 128-cell mesh, dx = dy = 0.00078125 m. The nominal driving difference is 0.01 Pa. Subtracting the solver's binary32 input values gives 0.01000213623 Pa. The PUVs print 100.000000 and 99.990005 at the active left and right cells across all 16 maps. Carbon P is in Pa and its velocity components use m/s under this deck. The foam results below use the stored numerical values. A pressure drop imposed on two ports supplies little information about how well a method predicts geometry-dependent resistance. [Released carbon deck](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/2bd65791-3ad3-478c-8c82-abdbeee50316/file_downloaded) · [Grid assembly and field export](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/bb7e79e1-9b62-43b9-8e02-66480759dfae/file_downloaded)

| Group | Fluid P range | Fluid U range | Fluid V range | Fluid pixels outside measured port range per slice |
| --- | ---: | ---: | ---: | ---: |
| Foam | 99.983887 to 100.008110 | −0.000484 to 0.002323 | −0.001598 to 0.001533 | 0.91–14.78% |
| Carbon | 99.972031 to 100.010551 | −0.000307 to 0.001774 | −0.001018 to 0.001005 | 0.48–1.21% |

The last column allows one pressure print digit outside the measured port range. The values document features of the released fields. No pressure clipping enters the audit. Smooth uses an x-min velocity inlet, a fixed-density outlet, no-slip lateral walls, and stores a transformed lattice-density target on a different grid. The two groups of fields have separate variable definitions, forcing and boundary conditions. [Smooth solver audit](s4_solver_bridge.md) · [Native field extrema and masks](adam_fvm_numerics.json)

![Native FVM pressure and speed fields on the first frozen slice of each parent](figures/adam_native_fields.png)

The native PUV maps above show the first preselected slice per parent. Gray pixels are solid. Each pressure map uses (P − outlet pore mean) / (inlet pore mean − outlet pore mean) without clipping. Each speed map divides by that slice's mean pore speed. The color bars show each panel's range. Reproduce with `python scripts/plot_adam_fields.py`.

## What reported K measures

For each staggered x face plane j, `PermCalc` computes Qⱼ = dx·dy·Σᵢuᵢⱼ in m³/s. This is the solver's slice extruded by a thickness of dx. It averages all Nₓ + 1 face planes, including both external faces, to obtain Q̄. The executed expression gives

```text
K_reported = [Q̄ / (H W)] μ W / [ΔP H dx]
           = Q̄ μ / (ΔP H² dx)
k_Darcy    = [Q̄ / (H dx)] μ W / ΔP
K_reported = k_Darcy / (H W)
```

Thus the carbon number is dimensionless. Multiplying it by the simulation domain area would impart square metres for this particular numerical convention. A physical permeability for the material additionally depends on geometric calibration, conservation and validation. The source uses W for the gradient length even though the pinned cell centers are separated by (Nₓ − 1)dx. That 127/128 distinction belongs in any comparison of hydraulic conductance or normalized K. Foam K remains a reported scalar with unverified normalization and metric scale. [Executed formula, residual and map export](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/bb7e79e1-9b62-43b9-8e02-66480759dfae/file_downloaded)

For carbon, the printed K values imply Q̄ of 8.6894×10⁻⁹ to 1.8691×10⁻⁸ m³/s under the deck. This inversion is an algebraic check. A separate measurement uses the centered velocity maps. Their all-section mean gives 8.7222×10⁻⁹ to 1.8759×10⁻⁸ m³/s. Using this center proxy in the formula gives K values 0.35–0.42% above the release. [Per-sample flow estimates](adam_fvm_numerics.json)

The face-based check uses 2Uⱼ = uⱼ + uⱼ₊₁. A known zero face at a solid anchors the recurrence independently in each row. The total of all faces equals the sum of the cell-center velocities plus half of the two exterior face values. Seven carbon slices have at least one solid in every row. Their reconstructed mean face flows reproduce all seven published K values within the six-decimal velocity and four-significant-digit K precision. The largest point-estimate discrepancy is 0.030%. Carbon 00093 has three all-fluid rows with a free alternating face component. Its absolute face mean remains unidentified. The audit carries the worst-case accumulated half-digit error and a binary32 addition allowance. This checks how the author obtained the scalar, independently of whether the flow reached steady state. [Reconstruction and precision bounds](../scripts/audit_adam_fvm.py) · [Sample-level estimates and uncertainty](adam_fvm_numerics.json)

## Convergence and conservation

The global loop continues while all three conditions hold: iteration below cap, R above the continuity tolerance, and relative K change above 0.001. R is the **maximum** of ρ·dx·dy·|u_w − u_e + v_s − v_n| over interior x columns and all rows. Its carbon units are kg/s. The batch header calls it RMS. The source computes neither a mean nor a square root. The separate inner pressure iteration checks a normalized pressure update every 100 steps. Its cap and tolerance are 100,000 and 10⁻⁷ for carbon. The published histories contain only global steps. [Global loop and trace writer](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/b5b1a3e2-2595-48b1-a2c7-1faa31e1fe3a/file_downloaded) · [Residual and pressure solve](https://data.mendeley.com/public-files/datasets/576dvrrsdx/files/bb7e79e1-9b62-43b9-8e02-66480759dfae/file_downloaded)

All traces have 5,000 rows. The recorded iteration count selects the active prefix, whose indices must be exactly 0 through n−1. The remaining rows are verified zero padding. The writer saves the previous K change and only then updates |Kᵢ − Kᵢ₋₁₀₀| / |Kᵢ| on indices divisible by 100. Each final printed Kchange exceeds 0.001. All final indices fall on update steps. Carbon ended below the cap with R between 1,865 and 7,708 times its tolerance of 10⁻¹¹. The released loop therefore identifies the K plateau as the stopping condition. Reconstructing the new change from rounded K values alone is conclusive in two carbon traces and ambiguous at the threshold in six. Foam shows five ambiguous and three conclusive intervals against the carbon code's threshold. The foam logs support a plateau signature with unknown actual stopping tolerances. [Per-sample stop evidence](adam_fvm_numerics.json)

The middle-half spread below is (max−min) / |mean over all columns| for the centered section sums ΣᵧU. The port difference is (last−first) / |mean over all columns| using the two centered sections. Both percentages are independent of velocity units and face area.

| Folder / ID | Steps | Final R | Reported K | Middle-half spread | Port difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Half1 / 00025 | 1,401 | 1.007e−7 | 4.233e−4 | 3.35% | 9.41% |
| Half1 / 00075 | 2,201 | 6.166e−8 | 7.070e−4 | 0.75% | 20.16% |
| Half1 / 00125 | 1,701 | 4.029e−8 | 3.125e−4 | 0.75% | 9.31% |
| Half1 / 00175 | 401 | 1.045e−7 | 5.160e−4 | 4.11% | 12.75% |
| Half2 / 00025 | 201 | 5.917e−8 | 6.908e−4 | 2.64% | 18.89% |
| Half2 / 00075 | 2,501 | 2.596e−8 | 5.785e−4 | 0.56% | 16.23% |
| Half2 / 00125 | 1,901 | 6.194e−8 | 4.384e−4 | 0.97% | 19.41% |
| Half2 / 00175 | 301 | 4.067e−8 | 4.253e−4 | 6.89% | 22.57% |
| Carbon / 00018 | 1,501 | 4.000e−8 | 2.256e−4 | 3.48% | 12.21% |
| Carbon / 00056 | 1,801 | 1.865e−8 | 1.551e−4 | 2.05% | 6.30% |
| Carbon / 00093 | 1,501 | 3.210e−8 | 2.392e−4 | 2.69% | 7.17% |
| Carbon / 00131 | 1,901 | 3.655e−8 | 1.906e−4 | 2.02% | 7.67% |
| Carbon / 00168 | 2,001 | 2.788e−8 | 2.164e−4 | 1.10% | 5.09% |
| Carbon / 00206 | 1,701 | 7.708e−8 | 1.563e−4 | 4.37% | 4.04% |
| Carbon / 00243 | 1,701 | 2.000e−8 | 1.755e−4 | 2.83% | 6.77% |
| Carbon / 00281 | 1,601 | 5.124e−8 | 1.112e−4 | 5.66% | 2.27% |

Across all columns, centered section spreads reach 28.5–31.3% for carbon and 30.6–41.1% for foam. Over the middle half the variations are smaller. A second calculation uses the reconstructed **exterior faces**. At even Nₓ the outlet-minus-inlet difference remains identifiable even in an unanchored row. For five carbon slices the conservative print-error interval excludes zero. For the other three it includes zero. Under the shared-exporter hypothesis all eight foam exterior differences also exclude zero. These findings limit use of published K as a calibrated reference. The inner pressure iterations, full staggered arrays and time-resolved velocity fields remain unobserved. [Section profiles, reconstructed face sums and bounds](adam_fvm_numerics.json)

![Executed residual and 100-iteration permeability changes](figures/adam_fvm_convergence.png)

Each curve ends at the verified active iteration count. The lower panels recompute relative changes from the rounded K values every 100 iterations. A plotted zero means equal printed values. Only the carbon panel carries thresholds from a released deck. The permeability-change criterion and the continuity criterion can give very different stopping points. Reproduce with `python scripts/plot_adam_convergence.py`.

## Matched comparison and reproduction

First compare two solvers on the same simple pressure-driven slit with the same wall location, pressure-tap separation, transverse periodic closure and physical normalization. Check the analytic profile, grid sensitivity and section flux at the actual ports and in the interior. Preserve each solver's stopping trace. Only after that control passes, one frozen carbon geometry suffices for a cost and boundary-sensitivity probe. Carbon 00168 has the smallest middle-half flux spread among the eight (1.10%), complete input provenance and reconstructible K. This is an explicitly quality-selected development slice. Its R still exceeds the declared tolerance by a factor of 2,788. A single comparison cannot estimate geometry-transfer accuracy. [Native diagnostics](adam_fvm_numerics.json)

```powershell
conda run -n porousflow python scripts/recover_adam_fvm.py --fetch
conda run -n porousflow python scripts/audit_adam_fvm.py
conda run -n porousflow python -m pytest -q tests/test_adam_fvm_numerics.py
```

A local CPU-only audit of the 16 restored joins took 1.07 s wall time with a sampled process peak working set of 39,399,424 bytes. The individual computation times stored in the publisher summaries span 70.4–872.6 s for foam and 502.6–890.1 s for carbon. Those historical timings describe the author's simulations. All three local numerical regression tests passed. [Test cases](../tests/test_adam_fvm_numerics.py)
