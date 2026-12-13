# Step 7 full-format verification run

**Run:** `fixed`, seed `11`, completed on the provisional Step 6 simulated
dataset. This is one full-format pipeline verification run and can count as one
of the planned Step 8 runs if the project keeps the frozen settings.

## Configuration and checks

- ResNet-18, one input channel, two output classes; random initialization.
- Adam with cross-entropy loss, learning rate `1e-4`, weight decay `1e-4`,
  batch size `32`, 10 epochs.
- Best checkpoint selected by lowest validation cross-entropy (epoch 10).
- Training split: 2,520 images (1,260 per class); validation: 540 (270 per
  class); held-out test: 540 per controlled variant (270 matched pairs).
- The Step 6 aggregate QC status is `PASS`. All five conditions have equal
  train/validation example counts and class balance. Pair IDs are disjoint
  across splits; controlled variants match by pair ID, scene ID, and label.
- Image mean `0.04139857` and standard deviation `0.26031567` were computed
  from the selected condition's training images and reused unchanged for
  validation and all test variants.
- Validation-selected threshold: `0.99734503`, chosen for maximum validation
  recall among thresholds with empirical validation FPR no greater than 5%.
  At this threshold, validation recall was `270/270` and FPR was `0/270`.

## Held-out simulated results at the validation threshold

| Variant | Recall | False-positive rate | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Reference | 269/270 (99.63%) | 0/270 (0%) | 1.000 | 1.000 |
| Blur stress | 268/270 (99.26%) | 0/270 (0%) | 1.000 | 1.000 |
| Noise stress | 266/270 (98.52%) | 0/270 (0%) | 1.000 | 1.000 |
| Contrast low | 268/270 (99.26%) | 2/270 (0.74%) | 1.000 | 1.000 |
| Contrast high | 0/270 (0%) | 0/270 (0%) | 0.963 | 0.977 |

The contrast-high result is a substantial threshold-transfer failure on this
synthetic stress set: score ranking remains strong (ROC AUC `0.963`), while
recall at the validation-selected threshold falls to zero. It is a useful
pipeline diagnostic, not evidence about real HSC lenses. The model trained on
simple simulated scenes, and the contrast range is explicitly exploratory.

At `0/270` false positives, the two-sided Wilson 95% interval extends to
`1.40%`; observed zero is not evidence that the true rate is zero. All metrics
and intervals are per image for this run. Multi-seed and real-HSC evaluation
remain necessary before drawing scientific conclusions.

## Runtime and artifacts

Measured preflight/data-loading and training/validation took `658.8 s`
(`10.98 min`) on CPU, with 79 batches per epoch. A linear projection gives
`2.74 h` for 15 serial training runs; it excludes held-out inference and curve
export, interruptions, and reruns, so treat it as a lower-bound planning
estimate.

The canonical run directory is `outputs/step7/final_fixed_seed11/` and contains
the checkpoint, 10-epoch training history and plot, configuration and
environment/source provenance, validation-selected metrics, ID-linked
predictions, per-split ROC/PR curve CSVs, a combined score-curve plot, and
runtime record. Run provenance includes SHA-256 hashes for the generation
configuration, manifest, QC report, training script, and all 45 compressed
dataset shards. The checkpoint and generated dataset are ignored by Git;
retain the directory locally or archive it with the other run records.
