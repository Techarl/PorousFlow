# Released geometries and locked partition

The new benchmark uses images from Adam et al.'s synthetic Training Data folders and the project's 16 previously inspected real slices. Their FVM labels were excluded from acquisition, matching, allocation and training. Each of the 15 synthetic folders has 300 images, split across three production methods and five folders per method. The public generator implements the three mechanisms and shows a time-based random-seed initialization. The release does not bind individual images to recorded seeds or physical specimens. [Data, provenance and CC BY 4.0 license](https://data.mendeley.com/datasets/576dvrrsdx/2) · [Adam et al., 2025](https://doi.org/10.1007/s11242-025-02239-4) · [Generator sources](https://github.com/adama-wzr/PixelBasedPermeability/tree/4e89c648fb40eace21e2660ddef46953668c1582/2D%20Image%20Generation)

## Sampling and projection

The initial scan used 20 synthetic images per folder. SHA-256-ranked release ordinals 0…299 were assigned cyclically to the 15 folders. This guarantees distinct ordinals across families. The second scan added 12 ranked ordinals per folder from the next parameter folder of the same family, cyclically. This fixed rule expanded the number of spanning shapes after the first scan found 215/300 spanning geometries. It used no CFD responses. Four hundred eighty synthetic JPEGs and the original 16 real slices entered geometry screening. All selected raw file IDs, publisher sizes and hashes are in the two restoration manifests. [Initial images](../data/metadata/g6_adam_images.json) · [Additional images](../data/metadata/g6_adam_extra_images.json)

We verified JPEG bytes before decoding. The 128 × 128 raster uses gray intensity ≥150 for solid; RGB inputs must have three identical channels. x runs rightward and y upward. Each 4 × 4 block becomes a solid cell if at least half its pixels are solid. Both the native and 32 × 32 projected core must have a nonperiodic face-connected pore path from x-min to x-max. This connectivity requirement defines the study population. Diagonal-only paths are ineligible. The LBM protocol adds upstream and downstream buffers after projection and applies its own dynamic checks. No replacement occurs after the split freeze. The pore-clearance diagnostic is a center-distance bottleneck over face-connected paths, with closed transverse walls. The 32² raster loses native morphology. Any finer grid in the sensitivity study refines this fixed raster shape.

| Population | Candidates | Spanning on native and study grids |
|---|---:|---:|
| QSGS | 160 | 130 |
| RSPM | 160 | 116 |
| Voronoi | 160 | 99 |
| Real development slices | 16 | 16 |

The 496 geometry identities include 300 distinct synthetic ordinals. All 496 projected masks are distinct even after 90-degree rotations and reflections. Synthetic groups use a single ordinal across parameter folders. This conservative key prevents possible same-index siblings from crossing partitions. It cannot certify independence of unrecorded generator seeds. There are no augmented or cropped derivatives. Half1/Half2 count as one CT parent and carbon as a separate reconstruction parent. [Geometry scan](../data/metadata/g6_candidates.json) · [Extension](../data/metadata/g6_extra_candidates.json)

## Reference controls and test lock

Three numerical feasibility masks were designated by geometry alone among the first 60 candidates. Low/high target the 10th and 90th pore-fraction percentiles among spanning QSGS/RSPM candidates; the third has the smallest spanning clearance, with deterministic hash tie breaks. All three have minimum spanning clearance one cell. Their three ordinals and siblings are excluded from fitting and testing; the other first-60 ordinals can be used for training/development but never for locked evaluation. [Control masks](../data/metadata/g6_reference_geometries.json)

The 251-attempt study size was fixed before model selection or test responses. The first selected low-porosity numerical worker took 16.969 s for 42,000 coarse steps. An earlier cold-start cost probe took 28.25 s for 6,500 coarse steps including startup/compilation. At these observed costs, 251 identical-duration jobs would use 1.18–1.97 CPU-process hours. This arithmetic is a planning scenario; costs and failures are measured for each actual geometry. No runtime-based replacement is allowed. [Locked split, detailed pairs and all exclusions](../data/metadata/g6_split.json)

| Intended split | Rows | Conservative groups | Coarse core pore fraction (min, median, max) |
|---|---:|---:|---|
| Train (63 QSGS, 63 RSPM) | 126 | 97 | 0.2529, 0.6216, 0.7725 |
| Development (9 QSGS, 8 RSPM) | 17 | 12 | 0.3125, 0.6465, 0.7383 |
| New geometries of trained families | 35 | 35 | 0.3701, 0.5215, 0.7363 |
| Held-out Voronoi family | 35 | 35 | 0.3730, 0.5195, 0.7373 |
| High-porosity new geometries of trained families | 22 | 22 | 0.7812, 0.8398, 0.9717 |
| Real development stress cases | 16 | 2 parents | 0.6895, 0.7988, 0.8965 |

Each of the 35 Voronoi masks is paired to one new QSGS/RSPM geometry within the same porosity bin, and all are within 0.025 of training support. The measured within-pair absolute porosity difference averaged 0.00220 and reached at most 0.01172. These comparisons control porosity only. Permeability and shape distributions can differ. The 22 high-porosity cases exceed the **observed training maximum**. The prelabel exclusions cover 135 nonspanning shapes, four images in feasibility groups and 106 other identities outside the chosen grouped/matched splits. Failures of an assigned test worker retain that identity and denominator. If a member of a matched test pair fails to qualify, use complete pairs to draw paired conclusions and report the resulting counts.

## Geometry-only audit of the held-out comparison

An independent read of all original JPEGs and NPY files verified their hashes and reconstructed group keys from source filenames/parent IDs. Zero of 203 conservative groups appear in multiple splits. On the 35 matched pairs, porosity alone has rank AUC 0.500 for distinguishing Voronoi from seen-family geometries. Interior solid/pore interface faces per core cell have median 0.528 on Voronoi and 0.335 on seen-family controls, with higher values on 26 of 35 Voronoi geometries (rank AUC 0.815). The fraction of pores outside all four-link x-spanning core components has medians 0 and 0.112 respectively. It is smaller on every Voronoi member of a matched pair. These are descriptive morphology statistics without hydraulic outcomes, parameter fitting or an independent classifier evaluation. They show that limiting porosity mismatch retains meaningful topology shifts. A component outside the through-path set can still touch one port; the statistic measures topology on the core alone, before adding solver buffers. [Geometry-only contrasts](g6_split_audit.json)

## Restoration

From the project root, in the porousflow environment, run the following. The first two commands verify cached original files or retrieve absent JPEGs by publisher file ID. The split command reconstructs the allocation from content hashes and geometry statistics and refuses a mismatch with the frozen split. The six historical checkpoints are outside this workflow.

```powershell
python scripts/g6_pool.py
python scripts/g6_pool_extend.py
python scripts/g6_split.py --freeze
python scripts/g6_check_split.py
```

Initial acquisition retrieved 13,840,736 response-body bytes in 37.422 s, including the folder inventory and 300 new JPEGs. The 180-image extension added 2,055,610 bytes in 20.078 s. These runs recorded zero retries. The preflight API check additionally read one 691,282-byte folder inventory. The two pinned generator text sources read for provenance total 35,130 bytes. The 16 real images were already cached. These are local acquisition measurements, independent of the publisher's simulations.
