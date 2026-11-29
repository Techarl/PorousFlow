# Smooth ID 26 source recovery

**Disposition: the public record inspected does not authenticate a matching native geometry–density pair or a complete Smooth run.** The released train row 0 names `2D_porous_26_00640000.vti`. The two-dimensional reader constructs geometry filename `2D_geometry_26.vti` (NoSlip cell array) and density key `2D_porous26_density`. A string in HDF5 does not supply the native file. The verified Geng PNG remains the starting image.

| Source examined | Scope and result |
|---|---|
| Local project and caches | Searched C:/PorousFLow including the pinned upstream, raw data, Sprint 4 solver environment and artifacts. Also searched Downloads, Documents, Windows user temp and pip Cache by VTI/PVTI, NoSlip, step number and release ID. No named native pair found. These are filename searches, not an examination of every opaque cache body or a search of private author storage. |
| Author Git history | Made a separate bare mirror, preserving the pinned shallow checkout. Inspected both advertised heads, main 96d63f6 and devel 86e0f51, 27 reachable commits and 87 unique paths. Scanned historical Python, README, YAML and dependency blobs for the mask method, Smooth-specific paths, lock and native names. LBM2D.py occurs in one content version, introduced in 8f26f2d. The only 2D driver runs the noisy image path. Public author repo listing returned only this project; forks, issues and releases returned empty lists. [Author repository](https://github.com/NuxNux7/Permeability-from-FNO) |
| Historical binary candidates | At 92394c3, test2.vti (Git blob 7a0ea99) starts with legacy ASCII STRUCTURED_POINTS, dimensions 128 × 64 × 64 and 524,288 points. At ec571c9, shiftedSet3D.zip (f3a32d4) contains an 18,060-byte FAUbox HTML page. Neither contains the required 2D pair. Inspected headers via HTTP ranges. |
| Historical preprocessing | Seven dataReader source blobs. The early 638d7f3 reader allocates Boolean fill, disables anti-aliasing and includes a 2D path. Its active reads take OverlapFraction and Density; the NoSlip and sample-specific density reads are commented. It names a local 2D_wh_rocks.h5 output. Six later variants allocate float32 fill and explicitly resize with anti-aliasing and range preservation. The early Boolean assignment is a plausible explanation for binary fields; no provenance binds this code to the Smooth export. Combining pieces of these readers would create a new pipeline. [Early reader](https://github.com/NuxNux7/Permeability-from-FNO/blob/92394c3/data/dataReader.py) |
| Solver and dependencies | The devel commit titled “lbmpy fix for newer version” replaces the mask method in **LBM3D.py** with an x/y/z coordinate callback and leaves LBM2D.py intact. Requirements have no version pins. Inspected 38 distinct boundaryhandling.py blobs at both historical paths across the public pystencils mirror refs; none contained set_boundary_from_mask. Sprint 4 had separately tested the 1.3.7 pair and inspected later wheels. These checks cannot rule out an unpublished patch. [Author diff](https://github.com/NuxNux7/Permeability-from-FNO/commit/03de9f43ef5ac4c98337afd49075d15c13e19e8d) · [pystencils mirror](https://github.com/mabau/pystencils) |
| Publisher release inventories | Listed root and all three folders through the publisher's public API for v1 and v2. The initial versioned-files endpoint returned 404. The publisher frontend's folders/{version} and files?folder_id=…&version=… endpoints returned six HDF5 files in v1 and ten in v2. Both 2D v1 files are byte-identical by publisher SHA-256 to v2 smooth_train and smooth_validation. Used 131,072 bytes of HTTP range reads per v1 file to inspect HDF5 metadata. Each contains bounds, names, input/fill and output/p on the 320 × 256 stored grid. [Release comparison](https://data.mendeley.com/datasets/compare/29m6gyhy2r) · [Exact file lists](../reports/s5a_release_files.json) |
| Thesis, supplement and image source | Reviewed the pinned thesis text sections on the 2D benchmark, buffers, scaling and solver, and the author's repository links to thesis, presentation and processed data. Text extraction from the presentation located its simulation overview and sandstone slide, with no native file or patch reference. FAU also hosts the thesis. The Geng Git tree at 1f5b79e had 1,778 entries (untruncated), containing PNGs, CSVs, a notebook and README. The Geng readme describes the Swin permeability study. Its scalar labels cannot establish the Schröder simulation protocol. Exact simulation filename, mask API and thesis/dataset web searches yielded no authenticated native pair. [FAU thesis](https://www10.cs.fau.de/publications/theses/2024/Master_Schr%C3%B6derLukas.pdf) · [Geng source](https://github.com/gengshaoyang/2D-porous-media-images/tree/1f5b79e392e5580fb73bb8d3eb6f0ea582fefc5a) |

## What would reopen the bridge

Obtain the two native files plus evidence tying them to the Smooth release, the 2D mask implementation with ghost-layer conventions, driver/config, dependency revisions, flag dtype and conversion used to write HDF5. Inspect the native arrays and grid before any flow solve. Retain the preregistered solid IoU ≥0.99 and mean absolute fill error ≤0.003. Once these pass, allow one source trial capped at 20 minutes and check pressure, flux and continued convergence under the existing protocol. The public recovery search stopped after the scoped sources were exhausted, inside the three-hour ceiling. No external author was contacted.

## Check the history independently

Run from the project root. These commands use the local recovery mirror.

```powershell
git -C artifacts/s5a/upstream.git show-ref
git -C artifacts/s5a/upstream.git rev-list --all --count
git -C artifacts/s5a/upstream.git log --all --name-only --format=
git -C artifacts/s5a/upstream.git show 03de9f4 -- lbmpy/LBM2D.py lbmpy/LBM3D.py
git -C artifacts/s5a/upstream.git cat-file -p 638d7f3
```

To recreate the mirror in a fresh checkout use `git clone --mirror --filter=blob:none https://github.com/NuxNux7/Permeability-from-FNO artifacts/s5a/upstream.git` and inspect the two recorded head revisions.
