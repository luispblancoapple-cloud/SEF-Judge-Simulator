# Step 8 training run register

The full five-condition by three-seed matrix is complete: **15 of 15 unique runs**. The canonical Step 7 `fixed`, seed 11 full-format run is reused once; the other 14 entries were trained for Step 8.

- Seeds: 11, 22, 33.
- Conditions: fixed, full randomization, without blur randomization, without noise randomization, and without contrast randomization.
- Every matrix entry completed 10 epochs and saved its selected checkpoint, training history, validation-selected threshold, predictions, score curves, metrics, runtime, software environment, configuration, and provenance. Each run has 25 expected files.
- All entries use the same frozen training configuration, commit, and training-script SHA-256. The worktree was dirty at run start; each run’s exact source status is retained in its metadata and the register.
- `run_register.csv` records exact configuration/software versions, source provenance, selected epoch/threshold, runtime, artifact paths, and checksum references. Per-run metadata contains SHA-256 hashes for all 45 NPZ shards; every recorded hash was recomputed against the dataset on disk.
- Prediction CSVs retain unique `example_id` and `scene_id` values. `scene_id` aligns the paired held-out variants; join it to `pair_id` in `datasets/step6_provisional/sample_manifest.csv` when pair-level grouping is needed (`pair_id` is not duplicated in each prediction CSV).
- Checkpoint `.pt` files were saved and verified locally, but are excluded from this Git push by the repository’s existing `*.pt` ignore rule. The register records their run directories; the checkpoints remain on this machine.
- Total measured data-loading plus training/validation time across the 15 entries: 162.6 minutes; mean: 10.8 minutes per entry. These timings exclude post-fit held-out inference and curve export.

## Scope

These runs use the provisional synthetic Step 6 dataset. They verify completion of the training matrix and do not establish performance on real HSC data. Detailed per-variant metrics and ID-linked predictions remain in each run directory; this register tracks run execution, not Step 9 analysis.

## Interrupted attempt

An initial seed-33 `without_noise_randomization` attempt ended before training completed and left only a partial checkpoint. That checkpoint is preserved locally in `interrupted_attempts/seed33_without_noise_randomization_incomplete/`, is excluded from this Git push, is not counted among the 15 runs, and was rerun from scratch into `seed33/without_noise_randomization/`, which passed the completeness checks above.
