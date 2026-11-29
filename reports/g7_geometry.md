# Native pore geometry, projection bias and independent groups

The study uses thresholded original 128 × 128 JPEGs from Adam et al.'s public v2 release. Black pixels below gray level 150 are fluid, x increases to the right and y increases upward. Published lengths and SHA-256 hashes are verified before generating the Boolean solid masks. The core and its buffers retain open streamwise ends and closed transverse walls. All 1,496 candidate native masks have different content even after rotations and reflections. The 496 masks used in G6 were reconstructed from existing bytes. Two geometry-only scans added 483 and 517 originals. The retained steady-flow labels in this project use the registered independent numerical protocol. [Original dataset and CC BY 4.0 license](https://data.mendeley.com/datasets/576dvrrsdx/2) · [Original study](https://doi.org/10.1007/s11242-025-02239-4) · [Geometry verification](g7_geometry_audit.json)

## Geometry changes with image projection

Each native 2 × 2 or 4 × 4 block was classified as solid if at least half its pixels were solid. The same four-neighbor, nonperiodic x-spanning criterion was applied at all three image sizes. Lost counts refer to previously spanning images whose paths are severed. Gained counts identify projected paths absent on the native raster. The following denominators are the original 496 G6 candidates. Additional scans specifically targeted unexposed ordinals and training coverage, so percentages across all three scans would have different sampling weights.

| Family | Candidate count | Native spanning | Lost at 64² | Gained at 64² | Lost at 32² | Gained at 32² |
|---|---:|---:|---:|---:|---:|---:|
| QSGS | 160 | 143 | 15 | 1 | 13 | 1 |
| RSPM | 160 | 154 | 21 | 0 | 38 | 0 |
| Voronoi | 160 | 160 | 0 | 0 | 61 | 0 |
| Foam slices | 8 | 8 | 0 | 0 | 0 | 0 |
| Electrode slices | 8 | 8 | 0 | 0 | 0 | 0 |

The 32² projection destroyed paths in 112 native-spanning shapes. The 64² projection preserved all Voronoi paths in this scan, while the QSGS losses at 64² and 32² show that native connectivity need not be recovered monotonically by this projection rule. False gains were excluded in G6 because G6 also checked native connectivity. G7's eligibility check uses the native face path alone. The recorded clearance is the largest minimum Euclidean pore-center distance to solid on any four-face streamwise path, with solid added at each transverse wall. The registry also preserves through-pore fraction, number of eight-link components crossing the sample and porosity at each resolution. [Original shapes](../data/metadata/g7_geometry.json) · [Confirmation scan](../data/metadata/g7_extra_geometry.json) · [Coverage scan](../data/metadata/g7_expansion_geometry.json)

## Research panel and controls

The five numerical controls were selected using geometry only. Their native pore fractions range from 0.253 to 0.858 and their clearances range from 1.41 to 9.00 native pixel spacings. The narrow Voronoi control becomes disconnected at 32². The control set includes QSGS, RSPM, Voronoi and one slice from each real material parent. Refining any of these masks preserves its thresholded pixel shape. A separate comparison with a majority-projected mask changes the shape. [Control registry](../data/metadata/g7_controls.json)

| Enrolled role | Shapes | Proxy groups | Native porosity min–max | Native clearance min–max (px) | Native-open / 32²-closed |
|---|---:|---:|---:|---:|---:|
| Training | 97 | 97 | .268–.777 | 1.00–19.80 | 14 |
| Development | 27 | 27 | .293–.778 | 1.00–10.05 | 10 |
| New QSGS / RSPM matched control | 21 | 21 | .372–.698 | 1.00–15.00 | 4 |
| New instances of the familiar Voronoi family | 21 | 21 | .372–.698 | 2.24–5.39 | 0 |
| High-porosity extrapolation, familiar QSGS / RSPM | 18 | 18 | .806–.931 | 3.00–43.00 | 0 |
| Exploratory topology stress, familiar Voronoi | 8 | 8 shared with Voronoi | .116–.310 | 1.41–2.24 | 8 |
| Previously inspected real materials | 14 | 2 parents | .696–.893 | 3.00–7.00 | 0 |

The complete base allocation includes 206 geometries from 186 groups. Counting earlier G6 labels, controls and this panel gives 351 distinct formally used geometries. Two original material slices were allocated to reference controls and the other fourteen to development stress. The 21 primary family pairs control native porosity: mean absolute within-pair difference was 0.00153, maximum 0.00586. The eight exploratory cases explicitly sample native pathways lost by the coarse protocol. Each shares a synthetic release ordinal with one main Voronoi example. The exploratory panel also reaches lower porosities, so a difference in its prediction errors cannot isolate the effect of pore connectivity. [Frozen allocation](../data/metadata/g7_split.json) · [Predeclared prefixes](../data/metadata/g7_geometry_reserve.json)

All new confirmation images, including the exploratory cases, were acquired after G6. Their synthetic ordinal proxies across parameter folders were excluded from G6 CFD, its training and evaluation, and the first geometry screen for its numerical controls. The development and training groups are disjoint. G6's 92 previously evaluated synthetic test cases retain historical diagnostic roles. Ordinals provide a conservative grouping proxy; actual generator seeds and physical independence are undocumented. Voronoi is a known family from earlier development. A claim about an entirely new family would require data from a different design.

## Conditional coverage extension

The frozen cohort order supplies 32, 65 and 97 training groups with one geometry per group. It also reserves 24 additional independent proxy groups and 76 siblings of separate base training groups. The full optional extension has 197 geometries across 121 training groups, with a cumulative 444 formally used geometries including prior G6, reference controls and the frozen evaluation. Each expanded group has total training weight one; a group with two images contributes half to each. Thirty-two of the 76 siblings and eight of the 24 novel groups have native paths severed by 32² projection. Expansion prioritizes high native porosity and wide pore clearance within the training support ceiling of 0.80, as well as narrower paths and previous projection losses. The 18 high-porosity confirmation cases remain strictly beyond training support even if expanded. The learning-curve trigger is based on development performance before confirmation. [Reserved extension](../data/metadata/g7_expansion_reserve.json) · [Training and expansion rule](../research/g7_native_training.md)

Upon a registered development trigger, `python scripts/g7_expansion.py --activate 24` publishes the 24 additional independent groups as `data/metadata/g7_split_expanded_024.json`. A second qualifying trigger admits the reserved sibling cohort with `--activate 100` and publishes `g7_split_expanded_100.json`. Each published prefix has a permanent identity. The current alias `g7_split_expanded.json` advances atomically to the admitted prefix after its immutable copy is verified. Both prefixes retain the same validation and confirmation identities.

The first trigger admitted the 24 independent training ordinals. Of 121 training geometries, 111 passed the native reference gates. All 111 have different group IDs. The 22 successful development geometries came from the original 27, and the enrolled evaluation groups were retained. At seed 42, the common development balanced score fell from 6.746 to 4.195 when the eligible training set grew from 58 to 90. After the additional independent groups it rose to 4.479, while the absolute score fell by 2.83%. The second trigger stayed closed, leaving all 76 sibling geometries in reserve. The final panel has 230 geometries in 210 groups and 375 distinct formal geometries across G6 and G7. [Final frozen split](../data/metadata/g7_split_expanded_024.json) · [Native reference counts](g7_reference_development_expanded_024.json) · [Multi-size development curve](g7_models/native/expanded_curve_111.json)

## Offline reconstruction

Run from the repository root with the porousflow Python. The first two commands restore original JPEGs from verified release packages. The geometry scripts verify cached files at their publisher hashes before using them. All existing numerical study identities are retained. The same selection scripts independently reproduce the frozen allocation from the geometry manifests.

```powershell
python scripts/g6_artifacts.py restore geometry
python scripts/g7_geometry_bundle.py restore
python scripts/g7_geometry.py
python scripts/g7_extend_geometry.py
python scripts/g7_expansion.py
python scripts/g7_split.py --activate 97 27 21 18 14 --challenge 8
python scripts/g7_geometry_audit.py
```

New source files contributed 11,680,076 response-body bytes in 1,000 successful requests with zero retries. The two fetch passes took 75.82 and 77.51 s. The new source archive occupies 11,526,082 bytes. Native masks are rebuilt from the geometry-only G6 bundle and this source package. [New source bundle](../data/releases/g7/geometry_sources.json) · [Offline replay](g7_geometry_replay.json)
