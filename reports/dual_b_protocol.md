# Adam v2 permeability regression

The response is the numeric K in each publisher batch CSV. The image is the only model input. Folder labels, ordinal, batch porosity, convergence diagnostics, pressure and velocity maps are available for the audit and reporting. The geometry feature extractor derives its own porosity from the checked JPEG. Training uses raw published K. Per-folder physical calibration is an open question.

## Data split

Freeze the split before fitting. Keep the original 700 external rows out of training and development selection. Give the 16 previously inspected external rows their own reporting stratum. Half1 and Half2 share one foam parent. The carbon slices share a single reconstruction. External rows with new slice IDs can still have the same parent as previously inspected data.

Use the earlier G6 convention of grouping all synthetic files that share a numeric release ordinal across the 15 folders. Apply the rotations and reflections of the square to each native thresholded image. Join ordinal groups when two images have the same canonical geometry hash. Exclude a synthetic group if it matches an external geometry. Shuffle the sorted group IDs with NumPy seed 42 and assign 70% of groups to fitting, 15% to development and the balance to internal testing. The release has no per-image generator seed lineage in the batch catalog. These groups provide a reproducible safeguard at the available resolution of the metadata.

For transfer tests, omit one entire generator family from the same training partition and predict its rows in the internal test partition. A separate run omits folder number five from each family and predicts the corresponding internal rows. Each comparison preserves the ordinal holdout.

## Models and scoring

For primary training and evaluation use verified Tier 1 rows. A separate experiment measures agreement with the positive, finite published scalars using Tier 1 and Tier 2. Tier 3 rows retain their reasons in the manifest. If an external row fails only its documented continuity tolerance, the secondary experiment can score agreement with that reported scalar in a separately named diagnostic group.

Use the publisher's gray threshold of 150 and the repository's native Cartesian orientation. The five geometry features are pore fraction, minimum open cross-section, harmonic mean of open cross-sections, interface faces per pixel and widest four-connected path clearance divided by image height. Clearance uses closed transverse walls as a geometric descriptor. Ridge uses alpha 1 and training-only feature standardization. LightGBM uses 180 trees, learning rate 0.05 and at most 15 leaves. CPU fits and feature extraction use one numerical thread.

Store predictions, per-folder and per-family errors, K MAE, median and 90th-percentile absolute error, MAPE and R². Positive-only log MAE includes a count of nonpositive predictions. Report MAPE alongside the smallest reference K and absolute errors. Keep inference time for the tabular model separate from image feature extraction.

The queued image controls use the same frozen split, raw K standardized on training rows, seed 42, batch size 16, ten epochs, AdamW and development MAE for epoch selection. The compact CNN, ResNet18 and reduced-head VGG19 have separate fits. The VGG19 architecture control has a different training protocol from the published Keras model. Paper scores and local test scores require separate attribution. [Adam et al., 2025](https://link.springer.com/article/10.1007/s11242-025-02239-4)

## Decoder and target-transform checks

The final partition additionally groups pairs when both pore IoU and solid IoU reach 0.95 under any of the eight square symmetries. The publisher decoder changed 51 pixels across 49 external images. Every synthetic thresholded input was identical under both decoders. The final tabular experiment uses the publisher-equivalent masks. The scheduled neural fits use the same synthetic training masks and report their final external predictions on the corrected external images. [Decoder verification](dual_b_data_pixel_replay.json)

All synthetic labels were positive, and the 15 folder medians of published K divided by independently reconstructed mean face sum agreed from 0.007810642 to 0.007810967 on rows where the sum was identifiable. This supports a separate log-target sensitivity analysis for the common published numerical response. Results live alongside the raw-target fits under `final_stb/log_target`. [Numerical evidence](dual_b_data_groups_stb.tsv)
