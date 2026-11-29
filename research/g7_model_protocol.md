# Pressure learning protocol G7

## G6 optimization test

Use the registered G6 fill/full-grid FNO at seed 42. Reuse its exact 100-epoch selected checkpoint and fit specification, same 126 training and 17 development rows, identical initialization, batch size 16, LR 0.002, batch permutations and selection criterion. Train anew for 200 epochs (1,600 updates) with cosine decay stretched to that horizon. Evaluate each selected checkpoint with identical train/dev metrics. Trigger one 400-epoch run (3,200 updates) iff 200 epochs lowers the best development core RMSE + drop MAE by at least 3% relative to the 100-epoch checkpoint. If triggered, stop after 400 even if improvement continues. A smaller improvement leaves training duration an unsupported main remedy on this specific split. Historical test fields are unnecessary for this test.

## Primary native comparison

Reserve two paired comparisons per frozen test population. First compare fill vs fill+SDF under the active-core plus absolute tap-drop loss. Second compare fill-only absolute vs mixed amplitude-balanced loss with that same core and tap supervision. Full-grid, active-core-only, and active-core plus drop with fill provide the secondary factor separation. Preserve three matched seeds 42/43/44, sample order, the common coordinate channels, target scaling, model width and field gauge. Test inputs contain geometry only. All native predictions are exported as downstream-gauged physical numeric pressure [sample,x,y] with sample_id, and membership and field hashes. Qualification and split locking precede native test access. If native qualification is limited the coarse study is labeled diagnostic.
