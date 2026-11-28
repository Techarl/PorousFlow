# Reference implementation review

Lukas Schröder's thesis, especially sections 2.3 and the 2D comparison in Table 5, describes predicting a field and using inlet pressure to estimate permeability. The smooth subset is the standard 2D experiment. Rough and rock subsets have different error distributions in the author's study. Keep them separate for evaluation. [Thesis and source at the reviewed revision](https://github.com/NuxNux7/Permeability-from-FNO/tree/96d63f67c333e46840f0c3b4f1bdfff2ab9b9085)

## From simulation to loader

- `lbmpy/LBM2D.py` sets a D2Q9 TRT lattice, inlet velocity 0.00008 along x, unit outlet density and bounce-back solids. The VTI density represents the pressure observable. The thesis describes 64-cell upstream and downstream buffers at simulation resolution.
- `dataReader.py` maps the numeric ID in a simulation filename to its geometry VTI, reshapes VTK arrays in Fortran order and resizes with antialiasing. It scales fill by min-max and the density by min-max followed by a square root. This routine operates on the supplied collection before export. Do not fit new statistics on validation data. The exact population used to fit the published extrema is undocumented.
- `DictDataset` reads matching rows of `input/fill`, `output/p` and `name`. Its mask is a continuous weight `0.1 + 0.8*(1-fill)`, with the first 12 x-planes set to 1. It materializes the whole mask. A single-process loader can compute this per row.
- `split_dataset` handles groups of four in the 5D branch. For 4D input it supports unseeded sampling or holding out indices 2, 12, 22, etc. It writes a file named test, whereas the release uses validation. The original unsplit ordering, seed and invocation are unavailable. Reuse the release files directly.

## Model, training and evaluation

The 2D branch of `permFNO/main.py` adds x/y coordinates, lifts to width 32, pads by 8 and uses modes [80,64]. The original FNO sums a low-mode complex Fourier convolution and a spatial 1x1 convolution with GELU between layers. The thesis varies depth and compares factorized operators. Its 2D feed-forward decoder uses two 1x1 convolutions with factor 4 and no activation. The executable defaults to the spheres experiment and a hard-coded Linux data directory.

`FeedForwardBlock` maps 32 to 128 to 32 channels. `FNOArch.forward` returns the full decoder output. Subtracting a [B,1,X,Y] target in `MaskedMSELoss` broadcasts across those 32 channels while the denominator sums a single weight channel. The inlet metric later selects output channel zero. This changes both the meaning and scale of the loss. The M0 runner attaches a learned 32-to-1 projection and asserts identical shapes before calculating loss. This is an explicit reproduction deviation.

The upstream trainer uses AdamW, weight decay 1e-4, value clipping at 0.1 and a cosine schedule with 500 warmup steps and floor 0.05. It validates every epoch. Evaluation clips predictions at zero and undoes the power transform for output and target. Its denormalizer leaves min-max scaling in place. The scalar comparison uses means over the first 12 x-planes and reports inlet MAE, MAPE and R². These quantities do not carry physical pressure units. A separate VTI comparison script uses an estimated conversion factor divided by inlet density excess and an external permeability CSV. That calculation requires independent unit and calibration validation.

## Minimum local path and M1 proposal

The smoke runner imports the pinned upstream model and masked loss directly. It requires PyTorch, NumPy, opt_einsum, h5py and Matplotlib. It uses one full stored-resolution training row, FP32, 2 layers, 8 modes per axis, width 32, a single GPU and a constant learning rate for one update. The upstream setup also lists VTK, scikit-image, TensorBoard and tabulate. VTI preprocessing, distributed launch, simulation and TensorBoard are unnecessary for this check.

For M1, implement lazy row loading with the release split, test alignment, mask values and inverse scaling, then settle the single-channel decoder protocol. Measure memory for the author's modes on one full-resolution batch before fixing batch size. Track validation field and inlet metrics separately, save predictions and compare only like-for-like settings with the thesis. A geometry-family holdout requires additional lineage evidence.
