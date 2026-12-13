# Step 7 training and evaluation protocol

**Status:** frozen for the provisional Step 6 simulation dataset. This protocol
verifies the code path and is not evidence of performance on real HSC images.

## 7A — Training configuration

| Setting | Frozen value |
| --- | ---: |
| Model | ResNet-18, one input channel, two output logits, random initialization |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Weight decay | `1e-4` |
| Batch size | `32` |
| Maximum epochs | `10` |
| Checkpoint selection | Lowest validation cross-entropy; ties retain the earlier epoch |
| Input | Float32, `1 × 96 × 96`, DN/pixel |
| Normalization | One global pixel mean and standard deviation computed from the selected condition's training split only; reused unchanged for validation and every test variant |
| Seeds | `11`, `22`, and `33` for the planned main runs; Step 7 verification uses seed `11` |

Every condition uses the same model builder, optimizer settings, batch size,
epoch limit, validation rule, and data format. There is no condition-specific
early stopping or tuning. The selected checkpoint is the epoch with the lowest
validation cross-entropy.

## 7B — Evaluation configuration

The operating threshold is selected using validation scores only. Among the
empirical score thresholds whose validation false-positive rate is at most
`5%`, the script selects the threshold with the highest validation recall. A
tie selects the stricter threshold. The held-out test labels never select a
threshold or checkpoint.

The `5%` target corresponds to roughly 13–14 false positives among the 270
validation negatives, with an empirical rate resolution of about `0.37`
percentage points. This is suitable for a provisional pipeline check, but the
sample is too small for a precise low-FPR estimate. The run records Wilson
95% intervals for recall and false-positive rate, and reports test FPR beside
recall. This target is a simulation-validation setting; it is not a claim that
5% is an acceptable operating point for a real survey search.

For validation and each held-out variant, the script writes the complete
empirical ROC and precision-recall score curves, ROC AUC, average precision,
and predictions with example and scene IDs. Held-out variants are `reference`,
`blur_stress`, `noise_stress`, `contrast_low`, and `contrast_high`. The
threshold remains the one selected on validation data for every variant.

## 7C — End-to-end verification

The run checks the Step 6 aggregate quality report, required shard fields,
image shape and finiteness, binary labels, unique example IDs, disjoint pair
IDs across train/validation/test, and matching IDs across controlled-test
variants. It saves training history, the selected checkpoint, per-split
predictions, metrics, score-curve CSVs and plots, runtime, normalization
statistics, software versions, seed, configuration, and dataset-config hash.

## Runtime estimate

`outputs/step7/final_fixed_seed11/runtime.json` records preflight/data-loading
plus training/validation time on the full Step 6 image format. It projects 15
serial runs by scaling that measurement across five conditions and three
seeds. This is a planning estimate: it excludes final held-out
evaluation/curve export, interruptions, and reruns; actual elapsed time
depends on device load and backend. The run is one fixed-condition, seed-11
run and can count as one run in the Step 8 matrix if the project keeps these
settings.

## Reproduction

From the repository root, with the Step 6 release archives extracted and the
listed dependencies installed:

```bash
.venv/bin/python step_7c_training-evaluation.py \
  --condition fixed --seed 11 --output-dir outputs/step7/reproduction_fixed_seed11
```

The output folder is not overwritten if it contains files. A repeated run
should use a new directory. To perform the Step 8 matrix, invoke the same
script once per condition and seed, recording each output directory in the
run register.

## Scope and limitations

The Step 6 inputs are explicitly provisional. The synthetic contrast interval
is exploratory and not calibrated from measured foreground/arc components;
the simulated galaxies do not represent the full HSC lens population. The
5% threshold and these metrics therefore demonstrate a reproducible
simulation pipeline only. Real-lens recall, real-negative false-positive
rates, and final scientific conclusions require the separately locked real-HSC
evaluation set and the Step 8 multi-seed runs.
