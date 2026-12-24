# Step 11 v2, v3, Grouped-CV Ablation & Blind HSC Confirmation Guide

> **Git Branch Notice:** All Step 11 failure-pattern fixes (`v2`, `v3`), calibrated contrast+clutter simulation fixes, 5-condition grouped-CV ablation scripts, blind confirmation manifests, and all **91 new `.pt` checkpoints** (`13` v2 + `13` v3 + `65` ablation, alongside the `16` v1 checkpoints = `107` total on branch) live on **`Gemini-result-Step-11`** of [`AgentLegMcboo/strong-lens-failure-modes`](https://github.com/AgentLegMcboo/strong-lens-failure-modes/tree/Gemini-result-Step-11) *(not on `main` or `step9-11-domain-fixes`)*.

---

## 1. Complete Inventory of Images Used & How to Obtain Them

Large `.fits` cutouts and `.npz` dataset shards are excluded by `.gitignore`. You can restore **100% of the exact images used** via Google Drive + two deterministic/HSC commands:

| Dataset / Image Set | Count & Size | GitHub Tracking | How to Restore Locally |
| :--- | :--- | :--- | :--- |
| **Base Real HSC Cutouts** (`Grade A Lenses/`, `Batch 2/`, `development cutouts/`) | `479` `.fits` (`~185 MB`) | SHA-256 list in `docs/hsc_drive_fits_file_list.csv` | Download from [`05 Data → FITS`](https://drive.google.com/drive/folders/1dHf2-yMFZKqZc2d7axqP6ZIHMSkRZtPs) per [`docs/step10_step11_data_release.md`](step10_step11_data_release.md) |
| **Step 11 Expansion Pool** (`datasets/step11_real_expansion/`) | `912` `.fits` (`162` Grade A + `250` Grade B + `500` negs) | Manifest + SHA-256 list committed in `datasets/step11_real_expansion/` | Extract [`step11_real_expansion_fits.tar.gz`](https://drive.google.com/file/d/1sn8F4hzevBB21RNln3ajyVm1iKKnssdo/view) from [`Step 10 & Step 11 Data`](https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz) |
| **Step 11 Blind Confirmation Set** (`datasets/step11_blind_test/fits/`) | `775` `.fits` (`750` QC-clean in `blind_test_manifest.csv`) | Candidates, QC manifest, SHA-256 list (`step11_blind_test_file_list.csv`), and HSC batch lists committed in `datasets/step11_blind_test/` | Extract [`step11_blind_test_fits.tar.gz`](https://drive.google.com/file/d/1LAZdJi4e-sWcadmySw0hJ4zPeqUwq_aO/view) from [`Step 10 & Step 11 Data`](https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz) (`169.06 MB`, SHA-256: `60ab064f4cd430bb4b10c48c224fee62632efaf516a138dc96f28ffd3fcd8d0d`), or run `python step11_blind_test_builder.py --download --verify-only` |
| **Step 6–10 Synthetic Shards** (`step6_provisional/`, `step9_severity_sweep/`, `step10_calibrated/`) | `93` `.npz` files | Excluded by `.gitignore` | Download `.tar.gz` from [`Step 10 & Step 11 Data`](https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz) (note: run `python step10_generate_datasets.py` to get post-fix calibrated Step 10 shards) |
| **Step 11 Clean SIE+Shear + Ablation Shards** (`datasets/step11_sie/`) | `42` `.npz` shards across `5` train conditions + `4` held-out SIE variants | Excluded by `.gitignore` (`calibration_metadata.json` schema documented below) | Extract [`step11_sie_ablation_fixed_dataset.tar.gz`](https://drive.google.com/file/d/1Hu4CkzY0IGP1rNg0MwgLUlupv-VGisuY/view) from [`Step 10 & Step 11 Data`](https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz) (`428.49 MB`, SHA-256: `2eb170cf3ebf827a607792f1ab8380c1a8352369173de30cde3773bdae2b0795`), or regenerate deterministically in ~2 min via `python step11_generate_datasets.py && python step11_generate_ablation_datasets.py --overwrite` |

---

## 2. Python Scripts & What Each One Does

| Script | Purpose | Key Outputs |
| :--- | :--- | :--- |
| `step10_generate_datasets.py`, `step11_generate_datasets.py` | Fixes the `_contrast_scene` clutter/brightness bug via `apply_calibrated_contrast_and_clutter`: isolates neighbor/edge-star `"clutter"` from `"feature"`, keeps `foreground` at calibrated HSC `lens_magnitude` (`[18.36, 22.40]`), preserves `is_faint_field_neg` scaling, and scales `"feature"` to meet `contrast_ratio`. | Clean `datasets/step11_sie/` (`fixed`, `full_randomization`, `sie_reference`, `sie_contrast_5x`, `sie_noise_stress`) |
| `step11_generate_ablation_datasets.py` | Generates the 3 missing Step 11 SIE ablation conditions (`without_blur_randomization`, `without_noise_randomization`, `without_contrast_randomization`) + `sie_blur_stress` sharing identical scenes (`pair_ids` / `scene_ids`) and stressed validation draws. | `datasets/step11_sie/training_validation/without_*`, `heldout_controlled_test/sie_blur_stress/` |
| `step11_v2_features.py` & `step11_v2_pipeline.py` | **Step 11 v2:** Border plane-tilt sky fit (`estimate_sky_plane_and_mad`), elliptical host subtraction (`compute_elliptical_host_map`), label-free FITS `NO_DATA <= 0.05` + `center_peak >= 0.25 DN` QC, Grade-B noise exclusion (`Dev-Exp Pure-A`, `772/1,027` cutouts), and `NO_DATA > 0.20` inference flagging. | `outputs/step11_v2/` (`STEP11_FAILURE_PATTERN_ANALYSIS.md`, checkpoints, CSVs, figures) |
| `step11_v3_features.py` & `step11_v3_pipeline.py` | **Step 11 v3:** PSF-blended core ellipticity $q_{\text{eff}}(r)$, `arcsinh`-compressed Ch 2 DoG (removes dark core moats around compact rings), `r <= 18 px` primary host fallback, anti-overfit regularization (`Mixup`, `Dropout`, `±4 px` shift), and `i`/`i2` filter-balanced Pure-A pool (`416` real cutouts). | `outputs/step11_v3/` (`STEP11_V3_ANALYSIS.md`, checkpoints, CSVs, predictions) |
| `step11_blind_test_builder.py` | Builds and verifies the untouched external HSC confirmation set (`>= 15"` disjoint from repo, `SuGOHI`, `lenscat`, and `DESI DR1` VAC). Keeps Tier 1 confirmed (`205` `lenscat` confident + `44` SuGOHI `z_source > 0`), Tier 2 exploratory Grade B (`199`), and `302` disjoint negatives separate. | `datasets/step11_blind_test/` (`blind_test_manifest.csv`, `step11_blind_test_file_list.csv`, `blind_*_manual_hsc_list.txt`) |
| `step11_grouped_cv_ablation.py` | Runs the matched 5-condition grouped-CV ablation (`120"` spatial clustering: `114` groups in `Dev-115`, `370` in `Dev-Bal Pure-A`) across `zs_v3`, `dev115_v3_grouped`, and `dev_bal_pureA_v3_grouped`, then scores controlled + diagnostic + blind HSC sets. | `outputs/step11_ablation/` (`STEP11_ABLATION_SUMMARY.md`, `step11_ablation_metrics.csv`, `blind_predictions/`, `65` `.pt` checkpoints) |

---

## 3. Exact Run Configurations & Hyperparameters

### A. Preprocessing & Feature Channels
* **Cutout size & scale:** `1 × 96 × 96` (HSC PDR3 `0.168 arcsec/px`, native `DN/pixel`, zero-point `27.0 mag`).
* **Channel 0:** `arcsinh((image - sky_plane) / (3.0 * sky_mad))` using two-pass trimmed plane fit over the 5 quietest outer `10 px` border sectors (`MIN_SKY_MAD_DN = 0.005`).
* **Channel 1:** `arcsinh(((sky_sub - host_model) / (2.0 * sky_mad)))`:
  * **v2:** Subpixel-refined center (`r <= 3.5 px`) + constant outer elliptical isophote median $M(r_{\text{ell}})$ (`q in [0.35, 1.0]`).
  * **v3:** Primary host fallback (`r <= 18 px` when peak `> 2.5×` inner `5.5 px`), PSF-blended ellipticity `q_eff(r) = 1 - (1 - q_outer) * clip(r / 5.0, 0, 1)`.
* **Channel 2:** Center-weighted DoG bandpass `2.5 * (G(sigma=1.1) - G(sigma=3.5)) / (1 + (r / 26)^4)` applied to linear SNR (v2) or `ch0` `arcsinh`-SNR (v3).

### B. Training & Calibration Hyperparameters
* **Backbone:** `ResNet-18` (ImageNet-pretrained 3-channel input, 2-logit head with `Dropout(p=0.25)` in v3 & ablation).
* **Zero-Shot (`zs_v2`, `zs_v3`, `zs_*` ablation):**
  * Optimizer: `AdamW(lr=1.5e-4, weight_decay=2e-4 [v2] / 1e-3 [v3 & ablation])`, `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.05)`.
  * Batch size & epochs: `32 / 12 epochs` (`v2`), `48 / 12 epochs` (`v3`), `64 / 10 epochs` (`ablation`), seeds `11, 22, 33`.
  * v3/ablation augmentations: `8×` dihedral flip/rotate, `±4 px` reflection-padded random translation jitter, `Mixup(α=0.20, p=0.5)`.
* **Real-HSC Fine-Tuning (`dev115`, `dev_exp_pureA`, `dev_bal_pureA`):**
  * Initialized from matched-condition `zs/seed11/best_model.pt`.
  * Optimizer: `AdamW(lr=7e-5, wd=5e-4)` [`v2`] or `AdamW(lr=6e-5, wd=1e-3)` [`v3 & ablation`], `CosineAnnealingLR`, `10–12 epochs`, class-balanced cross-entropy (`pos_w = clip(n_neg/n_pos, 0.7, 1.8)`).
  * Repeat & synthetic replay mixing: `Dev-115` (`6×` real + `1` SIE train shard in v3/ablation; `8×` in v2); `Dev-Bal Pure-A` (`3×` Dev-115 + `1×` balanced Pure-A expansion + `2` SIE train shards).
  * Validation stopping (`v3 & ablation`): `0.80 * val_loss_real + 0.20 * val_loss_syn[:200]`.
* **Calibration & Inference:**
  * Grouped 5-fold CV (`120"` spatial connected components in `step11_grouped_cv_ablation.py`).
  * LBFGS temperature scaling fit on OOF logits, operating threshold selected at `<= 2.5% FPR` on curated HSC-Wide OOF (`Dev-115`, clamped `>= 0.40` in v3/ablation), evaluated with `8×` dihedral TTA (`batch_size=256`).

---

## 4. Commands to Reproduce or Re-Evaluate

```bash
# 1. Checkout the right branch
git clone -b Gemini-result-Step-11 https://github.com/AgentLegMcboo/strong-lens-failure-modes.git
cd strong-lens-failure-modes
python -m pip install -r requirements.txt scikit-learn scipy astropy lenstronomy pandas matplotlib openpyxl

# 2. Run all 42 unit & zero-leakage tests
python -m unittest tests.test_step11_ablation tests.test_step11_v3_pipeline tests.test_step11_v2_pipeline tests.test_step11_pipeline tests.test_step10_pipeline tests.test_step7_training_evaluation tests.test_observation_controls -v

# 3. Regenerate clean post-fix SIE & ablation synthetic datasets (~2 min)
python step11_generate_datasets.py
python step11_generate_ablation_datasets.py --overwrite

# 4. Re-score committed Step 11 v2, v3, or Ablation + Blind HSC checkpoints (no retraining)
python step11_v2_pipeline.py --skip-train
python step11_v3_pipeline.py --skip-train
python step11_grouped_cv_ablation.py --aggregate-only --score-blind

# 5. Full retraining from scratch (optional; CPU runtime: ~1h v2/v3, ~4h all 65 ablation models)
python step11_v2_pipeline.py
python step11_v3_pipeline.py
python step11_grouped_cv_ablation.py --score-blind
```
