# W5 solver bridge

**Both reference channels passed. The Smooth source-geometry gate failed.** The 16 Adam slices can support geometry-only pilot predictions. No source or external flow label was published from the failed bridge.

## Two reference channels

The source case was fixed to Smooth train row 0, ID 26, VTI name `2D_porous_26_00640000.vti`. Downloaded the corresponding 2734 × 2734 RGB Geng PNG at revision `1f5b79e392e5580fb73bb8d3eb6f0ea582fefc5a`. Its Git blob is `9709708708dca615915af5e483180424be5cb107`. The reference and source gate specifications were written before measurement. [Gate specification](../research/s4_solver_gate_protocol.md) · [Original PNG](https://github.com/gengshaoyang/2D-porous-media-images/blob/1f5b79e392e5580fb73bb8d3eb6f0ea582fefc5a/porous_media_images/26.png)

Ran the published D2Q9 TRT setup on CPU. Used the historically available lbmpy/pystencils 1.3.7 pair in an isolated environment. The pinned repository specifies unversioned solver requirements. The reference uses the same velocity inlet, density outlet, even relaxation rate, odd relaxation calculation, initial condition and no-slip side walls. For the empty channels alone, we omitted the unsupported obstacle-array call after asserting that every entry was false. Measured two channel sizes after 15,000 and 20,000 steps. Compared the midpoint velocity shape and central pressure loss with fully developed laminar slot flow. Mass flux was sampled at x=L/4 and 3L/4. [Frozen solver](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/lbmpy/LBM2D.py) · [Full traces and provenance](s4_solver_gate.json)

| Channel | Relative profile L2 | Pressure-drop error | Flux imbalance | Drop change over 5,000 further steps |
|---|---:|---:|---:|---:|
| 128 × 16 | 0.1863% | 0.1336% | 0.0348% | 0.000206% |
| 256 × 32 | 0.0625% | 0.1082% | 0.1153% | 0.000456% |

The two normalized drops differed by 0.002419, below the predeclared 0.05 allowance. The signs agree with flow toward x-max.

## Source reconstruction

The literal obstacle call failed with an AttributeError on `set_boundary_from_mask`. Inspected the fixed Git tree, both LBM entry points, solver requirements, README, data reader and additional data utilities. LBM2D main selects noisy images. No Smooth-specific solver driver, native VTI for this row, historical solver lock, or implementation of the custom boundary method was present. The data reader hard-codes its spheres switch, although it also contains the Sandstone NoSlip and density-key branches. Its scaling helper calls resize with anti-aliasing and range preservation. Static wheel inspection found no definition of the missing method in lbmpy 1.4/1.4.1 or pystencils 1.4 either. A private historical implementation remains possible. [Dependency list](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/lbmpy/requirements.txt) · [Data reader](https://github.com/NuxNux7/Permeability-from-FNO/blob/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085/permFNO/data/dataReader.py)

To test whether this was only an API issue, a second diagnostic supplied the same full-domain Boolean obstacle array through the public single-block mask callback in the same solver. It preserved the ghost-layer arguments, used the 638 × 510 native interior, and extracted the uint8 NoSlip flag without ghosts as the library VTK writer does. The original image loader rotates the first PNG channel clockwise, divides by 255, casts to integer and resizes to 512 square. The flags were placed in the buffered native domain before the release-style resize to 320 × 256. This explicitly reconstructed path cannot establish the behavior of the missing method or determine the unpublished Smooth run settings.

| Input gate | Required | Measured |
|---|---:|---:|
| Thresholded solid IoU | ≥0.99 | 0.942711 |
| Mean absolute fill difference | ≤0.003 | 0.037834 |
| Fraction intermediate fill values | diagnostic | 71.62% reconstruction, 0% released |

Nearest-neighbor and anti-aliased resizing of the reconstructed native flags differed by 0.02301 mean absolute fill. This records sensitivity to postprocessing. No alternative resize was selected against the release. The input gate failed before pressure comparison. No source pressure-parity error is available, zero external flow solves were attempted and zero external convergence failures were observed.

## Disposition and resources

Recover the native NoSlip geometry VTI and native density VTI for ID 26 plus the exact Smooth resize/flag procedure and patched solver version. A single pair could separate import, solver and HDF5 postprocessing discrepancies. Repeat the same gates before submitting Adam slices. The first comparison needs one file pair and a CPU preprocessing pass. If it passes, budget one source flow trial capped at 20 minutes before scaling up. Completion within that cap has not been measured. An alternative is a new, explicitly defined 2D solver benchmark with a separate scientific interpretation, requiring joint review.

All W5 work ran on local CPU. The first successful H16, H32 and source-mask reconstruction took 34.74, 32.55 and 24.19 seconds, including kernel setup/loading inside the harness. These measurements cannot estimate native-rock solve times. A repeat run of the final harness is recorded in the JSON. The solver wheelhouse is 172,591,081 bytes, comprising 141,143,300 newly downloaded wheel bytes and 31,447,781 bytes reused from pip cache. The PNG is 264,672 bytes. Metadata, inspection payloads and the local environment footprint are itemized in the JSON. Pip transport overhead was not packet-metered. There were zero W5 GPU-hours and no cloud charges. The dedicated venv shadows SymPy 1.14 with 1.12.1 for the solver; keep model inference and training in the original Conda environment.

## Reproduce on Windows

Use the project root, the pinned upstream checkout and the existing solver venv under `artifacts/s4_solver/env`. For reconstruction, create the isolated venv with the porousflow environment active, then install from the preserved wheelhouse. On a fresh machine, download the listed wheels first. The JSON supplies wheel filenames, sizes and SHA-256 hashes.

```powershell
python -m venv --system-site-packages artifacts/s4_solver/env
$q = ".\artifacts\s4_solver\env\Scripts\python.exe"
& $q -m pip install --no-index --find-links artifacts/s4_solver/wheels lbmpy==1.3.7 pystencils==1.3.7 numpy==1.26.4 scikit-image==0.24.0 imageio==2.36.0 cupy-cuda12x==13.6.0 pyevtk==1.6.0
```

Place the linked pinned PNG at `artifacts/s4_solver/26.png`. The harness checks its Git blob before using it. Use a compatible Windows C++ compiler for the generated kernels.

```powershell
$env:OMP_NUM_THREADS = "1"
& $q scripts/s4_solver_gate.py channel16 --mask-mode empty
& $q scripts/s4_solver_gate.py channel32 --mask-mode empty
& $q scripts/s4_solver_gate.py geometry --mask-mode public-callback
```

Each completed measurement writes a new timestamped JSON with its numerical pass/fail flag. The literal API failure can be reproduced by running the geometry command with `--mask-mode original`. The harness reads the solver setup from the pinned Git object, changing the target selection, measurement instrumentation and declared mask mode. [Harness](../scripts/s4_solver_gate.py)

## Sprint 5A recovery outcome

The full author history contained a three-dimensional test volume, a 3D obstacle callback and an early reader with Boolean fill. The two v1 2D files match the v2 Smooth hashes. The required native ID 26 geometry and density remain missing. No new source trial or external solve was eligible. [Inventory and recovery criteria](../research/source_artifact_recovery.md) · [Feasibility report](sprint5a_feasibility.md)
