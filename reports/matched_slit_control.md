# Matched solver control on a manufactured periodic slit

**The matched bridge failed.** On the same synthetic raster, the pressure-driven LBM passed every frozen check. The publisher's FVM stopped on its permeability plateau. Its native section flux varied by 54.22%, and the two measured interior permeabilities differed by 25.33% of the analytical reference. The experiment supplies no external rock reference field. [Verified result and file hashes](matched_slit_result.json)

The frozen comparison uses one 32 × 32 synthetic geometry. Rows 6 through 25 are solid along the full length. The other 12 rows form a single connected slit across the periodic y seam. This probes obstacle handling, pressure-driven flow and wall placement independently of rock identity, training, or the historical Smooth velocity-inlet protocol. The pressure drop of 0.00155 acts between the first and last pore cell centers, a separation of 31 grid spacings. Both solvers use unit spacing, reference density 1 and dynamic viscosity 1/6 in synthetic units. The midplane analytic pore velocity is \(u(s)=G s(12-s)/(2\mu)\), measured from the midlink wall, with \(G=0.00155/31\). The full-height Darcy permeability is 4.5 square grid spacings, or 0.00439453125 after normalization by the square of the domain height. The mean-pore-speed Reynolds number from the continuum solution is 0.2592.

The primary pressure taps are the pore-only means at x = 8 and x = 23. Observed permeability uses their difference and the superficial velocity averaged over those 16 columns, including all 32 rows in the denominator. The mass check uses the full x extent. FVM uses native face velocities, and LBM uses section sums of density times x velocity. The frozen protocol sets the thresholds for tap difference, profile, permeability and cross-solver disagreement at 5%, with 1% for mass-flux spread and FVM local mass residual. Each threshold must pass. [Frozen protocol at 263f06b](https://github.com/Techarl/PorousFlow/blob/263f06b/data/metadata/matched_slit_v1.json)

## Numerical implementations

- **FVM.** The publisher's Carbon record supplies the CUDA main and numerical header, SHA-256 prefixes 14582dd9 and 0e511ba1. The build checks both full hashes. MSVC 19.40 first rejected OpenMP schedule(auto) with error C3022. A static schedule for the single thread and single image compiled in 11.55 s under NVCC 12.5.82 for the RTX 3070 Ti Laptop GPU. The Phase 0 cache includes the publisher's stb_image.h. For the synthetic control a narrow PGM reader accepts the exact 32 × 32 black/white raster under the wrapper's hardcoded filename 00000.jpg. An observation hook captures the flood-filled flags, pressure and staggered U/V arrays after the native stopping loop. The numerical header, update kernels and termination rules are the release's own. The executable is a local build for this synthetic drive and geometry.
- **LBM.** A NumPy D2Q9 TRT implementation uses even relaxation 1 and odd relaxation 8/7, halfway solid bounce-back, periodic y streaming and prescribed density on both x end nodes. The on-site boundary placement matches the publisher's pressure equation at pore centers. Pressures have an arbitrary common offset. Density is symmetric about 1 and \(p=(\rho-1)/3\). The midplane profile is compared directly in synthetic velocity units. The stopping rule requires three successive 200-step checks with both relative field changes below \(10^{-7}\). [Zou and He, on-site pressure boundaries](https://arxiv.org/abs/comp-gas/9611001)

## Measurements

| Quantity | Continuum or gate | Publisher FVM | TRT LBM |
| --- | ---: | ---: | ---: |
| Pressure difference between end pore centers | 0.00155 | 0.00155000004 | 0.00155000000 |
| Pressure difference between interior taps | 0.00075 | 0.000485648 | 0.000750072 |
| Interior superficial velocity | 0.00135 | 0.00109862 | 0.00135474 |
| Interior K, square grid spacings | 4.5 | 5.65542 (+25.68%) | 4.51536 (+0.341%) |
| Interior K / 32² | 0.00439453 | 0.00552287 | 0.00440953 |
| Midplane velocity profile relative L2, imposed gradient | <5% | 22.45% | 0.0111% |
| Full-length section mass-flux range / absolute mean | <1% | 54.22% on native faces | 4.76 × 10⁻¹¹% on density-weighted sections |
| Author interior max cell residual / mean pore mass flux | <1% (FVM) | 1.239% | — |
| Stepping wall time | FVM cap 480 s | 387.96 s including I/O | 0.877 s including I/O |

![Outlet-referenced pressures, section flow, and wall-location comparison](figures/matched_slit_control.png)

**Openings.** FVM flags after flood fill matched every raster cell. Its inlet and outlet face fluxes were 0.016713 and 0.017004, versus 0.035124 on average for interior faces. Averaging adjacent faces to reconstruct center velocities reduced the apparent full-length spread to 26.92%. Restricting center sections to x = 8 through 23 reduced it to 0.0143%. Either restriction would conceal part of the port deficit. The author's continuity diagnostic excludes the first and last cell columns. Its final value was \(3.629\times10^{-5}\) against its \(10^{-11}\) tolerance. There were 2,401 finite active rows and 2,599 padded rows. The last active index was 2,400, an update of the every-100-step permeability test. Four-digit K values bound that last relative change to [0.0005600, 0.001120], overlapping 0.001. The released loop, update timing and unexhausted cap support a plateau exit. The final logged change 0.00102 records the preceding check.

**Wall location.** A second comparison uses the measured interior gradient to remove the influence of the port pressure deficit on the midplane profile. If tangential velocity vanishes at the first solid-cell center on each side, the fully developed second-difference solution has \(u_i=G\,i(h+1-i)/(2\mu)\) for pore rows \(i=1,\ldots,h\). The corresponding superficial permeability is \(h(h+1)(h+2)/(12H)=5.6875\). FVM lies 0.564% below that prediction, and its measured-gradient velocity profile has 0.567% relative L2 error against the solid-center curve versus 23.13% against midlink walls. LBM has 0.00150% error against the midlink curve. This supports a wall-location contribution on the straight raster. The separate FVM port deficit persists. The original gate uses midlink walls and the imposed driving gradient.

**Permeability convention.** The FVM batch column reads 0.003572. Applying the native formula to all its face fluxes and the imposed drive recovers 0.003572036. The common interior estimate uses the measured tap gradient and gives 0.005522868 after division by 32². They use different gradients and sections. Multiplication by a physical length scale would require a separate mapping from these synthetic units.

**Resources.** Both solvers ran once. LBM passed the three consecutive change checks at step 2,000 with peak Mach 0.00931. FVM used one GPU and one OpenMP thread. Its source timer reported 387.586 s. A sampled Windows peak working-set counter for the native process reached at least 122,818,560 bytes. WDDM returned no per-process VRAM number; LBM RAM was unmeasured. These times reflect separate implementations, stopping rules and hardware. The raw replay archive is 48,680 bytes. Source history and native arrays in that archive retain their original byte hashes.

## Conditions for the single Carbon trial

The first frozen Carbon pilot is 00018. A full-drive experiment using its published deck would require a different lattice time scale. At the deck's 0.1 m width, 128 cells and kinematic viscosity \(10^{-6}\,\mathrm{m^2/s}\), retaining lattice viscosity 1/6 gives \(\Delta x=0.00078125\) m and \(\Delta t=0.10172526\) s. Matching the 0.01 Pa x drive at density 1000 kg/m³ gives \(\Delta\rho_{\rm lu}=3\,\Delta p\,(\Delta t/\Delta x)^2/\rho_{\rm phys}=0.5086263\). This exceeds the 1% density-excursion screen. Satisfying that screen would require lattice viscosity at most 0.02337 for these physical inputs. Any such relaxation rates need numerical validation before use. This calculation uses the Carbon control deck and makes no SI calibration of Smooth.

## Reproduction on the recorded workstation

Recompute all checks and regenerate the figure on CPU from the [archived native evidence](../data/metadata/matched_slit_v1_evidence.zip). The archive includes both run records, the original runner, raw face arrays, center export, full histories, geometry, input deck, and the original native build manifest. Its SHA-256 is c1fc225338dbe14f2a6dc00a13a21309291572461c0b86699bb911f6080f5206. Extraction to a fresh directory and comparison produced a byte-identical result JSON to comparison of the original run directories. A completed comparison returns exit code 2 for the recorded failed bridge. Tracked protocol and analysis source hashes use LF-normalized text. Native file hashes use exact bytes.

```powershell
$py = "$env:USERPROFILE/.conda/envs/porousflow/python.exe"
Expand-Archive -LiteralPath data/metadata/matched_slit_v1_evidence.zip -DestinationPath artifacts/slit-replay
& $py scripts/solver_control/matched_slit.py compare --out artifacts/slit-replay
& $py scripts/solver_control/plot_slit.py --run artifacts/slit-replay --out artifacts/slit-replay/figure.png
```

Recover the pinned source files with the Phase 0 recovery script first. Use a fresh build directory and fresh run directory on every reproduction. The build requires a CUDA 12.5 toolchain and Visual Studio C++ with OpenMP.

```powershell
$py = "$env:USERPROFILE/.conda/envs/porousflow/python.exe"
$buildDir = "artifacts/reproduce-slit/build"
$runDir = "artifacts/reproduce-slit/run"
& $py scripts/solver_control/build_adam.py --build $buildDir --nvcc 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.5/bin/nvcc.exe'
& $py scripts/solver_control/matched_slit.py fvm --out $runDir --build $buildDir
& $py scripts/solver_control/matched_slit.py lbm --out $runDir
& $py scripts/solver_control/matched_slit.py compare --out $runDir
& $py -m pytest -q tests/test_matched_slit.py
```
