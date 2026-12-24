# Step 9–11 Shared Data, Raw HSC FITS Folders, Checkpoints & Setup Guide

Large raw HSC FITS cutouts and compressed `.npz` dataset archives are hosted on our shared team Google Drive rather than committed directly to Git. All **16 trained Step 11 ResNet-18 checkpoints** (`outputs/step11/**/**.pt`) and **expanded-data manifests / SHA-256 file lists** are committed directly on the `step9-11-domain-fixes` branch so you can evaluate immediately or reproduce training from scratch.

---

## 1. Google Drive Links & Checksums

### A. Step 9–11 Packaged Datasets (`Step 10 & Step 11 Data`)

* **Google Drive Folder:** <https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz>

| File / Archive | Direct Drive Link | Extracts To | Compressed Size | SHA-256 Checksum |
| :--- | :--- | :--- | ---: | :--- |
| `step9_severity_sweep_dataset.tar.gz` | [Open in Drive](https://drive.google.com/file/d/1jn8X7UMt8ByN7OZx5QLmW8vCI6jN35lI/view) | `datasets/step9_severity_sweep/` | 141.25 MB (`148,110,631` B) | `a93e78d555bd2f89db5511f5fc030da13ae127b39c45fe60f3a4ba7eba94e0ca` |
| `step10_calibrated_dataset.tar.gz` | [Open in Drive](https://drive.google.com/file/d/12476T5w9KCDacfmkdfV47ZmmH5hdB09B/view) | `datasets/step10_calibrated/` | 189.97 MB (`199,196,535` B) | `2116ec73fa39e55447cb15361efa00e158059ee31ffd80d8798556845f7d7002` |
| `step11_sie_dataset.tar.gz` | [Open in Drive](https://drive.google.com/file/d/1O-zU7Bl9pLBUopZbJ-lhc5x7kV9bCVGq/view) | `datasets/step11_sie/` *(Step 11 v1 baseline)* | 189.77 MB (`198,986,546` B) | `c697ee20781b3dec482d81baa6109e9d51bc5908c661532363a1f6b25a7a3af2` |
| `step11_sie_ablation_fixed_dataset.tar.gz` | [Open in Drive](https://drive.google.com/file/d/1Hu4CkzY0IGP1rNg0MwgLUlupv-VGisuY/view) | `datasets/step11_sie/` *(Post-fix Step 11 + 5-cond ablation)* | 428.49 MB (`449,307,122` B) | `2eb170cf3ebf827a607792f1ab8380c1a8352369173de30cde3773bdae2b0795` |
| `step11_real_expansion_fits.tar.gz` | [Open in Drive](https://drive.google.com/file/d/1sn8F4hzevBB21RNln3ajyVm1iKKnssdo/view) | `datasets/step11_real_expansion/` | 201.53 MB (`211,315,732` B) | `161d026b8be73e7e3e34eea0f73474f5c20844b8d790805d507466276338b8b5` |
| `step11_blind_test_fits.tar.gz` | [Open in Drive](https://drive.google.com/file/d/1LAZdJi4e-sWcadmySw0hJ4zPeqUwq_aO/view) | `datasets/step11_blind_test/` *(775 untouched blind HSC FITS)* | 169.06 MB (`177,274,279` B) | `60ab064f4cd430bb4b10c48c224fee62632efaf516a138dc96f28ffd3fcd8d0d` |
| `step11_real_expansion_manifest.csv` | [Open in Drive](https://drive.google.com/file/d/1jr7tmmKbmHn8hRi7AhTSWurUaeHJjXaQ/view) | Already committed in repo | 148.5 KB | Verified in git (`datasets/step11_real_expansion/`) |
| `step11_real_expansion_file_list.csv` | [Open in Drive](https://drive.google.com/file/d/1bIJSQ-301EnA6uA_9gVLkfUZHkdP0_zH/view) | Already committed in repo | 208.9 KB | Verified in git (`datasets/step11_real_expansion/`) |

---

### B. Raw Real-HSC FITS Cutout Folders in Google Drive

* **Parent FITS Folder (`05 Data → FITS`):** <https://drive.google.com/drive/folders/1dHf2-yMFZKqZc2d7axqP6ZIHMSkRZtPs>
* **Existing HSC Cutout Subfolders (All 479 filenames & SHA-256 checksums listed in [docs/hsc_drive_fits_file_list.csv](hsc_drive_fits_file_list.csv)):**
  * **`Grade A Lenses`** (`155` `.fits` files → place at `SEF/05 Data/FITS/Grade A Lenses/`): <https://drive.google.com/drive/folders/16c4IlV-xraFAQr5r8akXl3iFJf02dqdi>
  * **`Batch 2`** (`209` `.fits` files, including all `62` recovered `HSC_NEG_B2_*.fits` → place at `SEF/05 Data/FITS/Batch 2/`): <https://drive.google.com/drive/folders/1F-5S981apA0BsqUyU24eQLmNj70QBCtD>
  * **`development cutouts`** (`115` `.fits` files → place at `SEF/05 Data/FITS/development cutouts/`): <https://drive.google.com/drive/folders/1hPIK6VSpYr1GbUM1UG32J2gpAujsnhlU>
* **Step 11 Expanded Real-HSC Pool (`912` `.fits` files: `412` SuGOHI Grade A/B `GG` lenses + `500` disjoint SDSS/field non-lenses):**
  * Packed in [`step11_real_expansion_fits.tar.gz`](https://drive.google.com/file/d/1sn8F4hzevBB21RNln3ajyVm1iKKnssdo/view) (`201.53 MB`).
  * Full `912`-file inventory (relative paths, byte sizes, and SHA-256 checksums) is committed in [`datasets/step11_real_expansion/step11_real_expansion_file_list.csv`](../datasets/step11_real_expansion/step11_real_expansion_file_list.csv).
  * Candidate manifests and standalone manual HSC PDR3 bulk-download lists are committed alongside it (`step11_real_expansion_manifest.csv`, `candidates_positives.csv`, `candidates_negatives.csv`, `positives_manual_hsc_list.txt`, `negatives_manual_hsc_list.txt`).
* **Step 9 Outputs & Evaluation Scripts Folder:** <https://drive.google.com/drive/folders/1LrIODsO-A2M4RGT-H2i163b3abQ0WBpW> (`step9/`, `step9_evaluation_scripts/`, `step9_severity_sweep/`).

---

## 2. Committed Step 11 Model Checkpoints (`outputs/step11/`)

All 16 trained checkpoints (`44,785,547` bytes / `42.71` MB each) are committed directly on this branch:

| Model Arm & File | SHA-256 Checksum |
| :--- | :--- |
| `outputs/step11/zs_scratch/seed11/best_model.pt` | `8bb02b647a9452160897bfaa00a9dc6791f7f95e353be59ef35228fa7cf3a737` |
| `outputs/step11/zs_scratch/seed22/best_model.pt` | `122902a0ef4300b162e4b68d0ea3b9ce450a031b4d5202d6d5774cc8424d28a9` |
| `outputs/step11/zs_scratch/seed33/best_model.pt` | `1e70fa07d1a53d19828a6eb42738a20bd335d5178c32f284026caa19d3bbd0c5` |
| `outputs/step11/zs_pretrained/seed11/best_model.pt` | `c8734f32ae694aa92807e197df9eb803c79af1f58194d786db2bb6bd428df192` |
| `outputs/step11/zs_pretrained/seed22/best_model.pt` | `d4f62e790a3817916b0b50c2ccebca71e8a7e5638d1deea2f49207397202beea` |
| `outputs/step11/zs_pretrained/seed33/best_model.pt` | `543d4835a8631ed193ffb8146beb256117809eccac109f8360a20cdddbd9ece9` |
| `outputs/step11/dev115_5fold_tta/fold_1/best_model.pt` | `b11148bdb1060595fb5d5edbf77b8f6a29090e713ad607b00e9f4819e57e5418` |
| `outputs/step11/dev115_5fold_tta/fold_2/best_model.pt` | `fc5aa3c5730a0bcd535f056c0d432e3237e4bcc2c4c998eb83b3d123a508d0ca` |
| `outputs/step11/dev115_5fold_tta/fold_3/best_model.pt` | `808c51d6bb05fd9142bb912660e93f121ee76908bd7a10748bcc46a190a2c3c` |
| `outputs/step11/dev115_5fold_tta/fold_4/best_model.pt` | `79bd9430436b06f58e9ff4f33fe1dc7a917028c627a33e5567d9bd85cb913afa` |
| `outputs/step11/dev115_5fold_tta/fold_5/best_model.pt` | `77cf5aa056ded165e9b34d0363f91425472670911a281aa20dd8f608a0b6b294` |
| `outputs/step11/dev_expanded_5fold_tta/fold_1/best_model.pt` | `ea16f0858a03cecb4c578438d1a5a6992639527cb395716724e92ea3915c90a6` |
| `outputs/step11/dev_expanded_5fold_tta/fold_2/best_model.pt` | `ae67394f75f1893fd39f5cf672e83a0b7a8ee9fa4f46723392db6fd53379b76f` |
| `outputs/step11/dev_expanded_5fold_tta/fold_3/best_model.pt` | `acd3d21aa189adb0ea34c2542534c5e2cf256de5006e9db628af1b0b5b6a29e4` |
| `outputs/step11/dev_expanded_5fold_tta/fold_4/best_model.pt` | `cdf6a8ce3fd1ea6cf5c5569a54a68ee604ee97aaef79fa56faa38ab6a980a93d` |
| `outputs/step11/dev_expanded_5fold_tta/fold_5/best_model.pt` | `b41ebaa64727e56b283805dd064d35abc58c4ba903f6b045bc5367a24cfa004a` |

---

## 3. Clear Setup & Reproduction Instructions

### Step 1: Clone / Checkout Branch & Install Dependencies

```bash
git clone -b step9-11-domain-fixes https://github.com/AgentLegMcboo/strong-lens-failure-modes.git
cd strong-lens-failure-modes
python -m pip install -r requirements.txt scikit-learn scipy openpyxl
```

### Step 2: Download & Verify Datasets

1. First extract the base Step 6 release archives (`step6_provisional_dataset.tar.gz` and `hsc_pdr3_development_inputs.tar.gz`) as documented in [docs/data_release.md](data_release.md).
2. Download the real-HSC FITS folders from **`05 Data → FITS`** (<https://drive.google.com/drive/folders/1dHf2-yMFZKqZc2d7axqP6ZIHMSkRZtPs>) into:
   * `SEF/05 Data/FITS/Grade A Lenses/`
   * `SEF/05 Data/FITS/Batch 2/`
   * `SEF/05 Data/FITS/development cutouts/`
3. Download the Step 9–11 `.tar.gz` archives from [`Step 10 & Step 11 Data`](https://drive.google.com/drive/folders/1rPk8Q9qw0Og5sB9Wbzt543-3vaV_A6Cz) into the repository root and verify SHA-256 checksums before extracting:

   **macOS / Linux:**
   ```bash
   shasum -a 256 step9_severity_sweep_dataset.tar.gz step10_calibrated_dataset.tar.gz step11_sie_dataset.tar.gz step11_real_expansion_fits.tar.gz
   tar -xzvf step9_severity_sweep_dataset.tar.gz
   tar -xzvf step10_calibrated_dataset.tar.gz
   tar -xzvf step11_sie_dataset.tar.gz
   tar -xzvf step11_real_expansion_fits.tar.gz
   ```

   **Windows (PowerShell):**
   ```powershell
   Get-FileHash -Algorithm SHA256 step*_dataset.tar.gz, step11_real_expansion_fits.tar.gz
   tar -xzvf step9_severity_sweep_dataset.tar.gz
   tar -xzvf step10_calibrated_dataset.tar.gz
   tar -xzvf step11_sie_dataset.tar.gz
   tar -xzvf step11_real_expansion_fits.tar.gz
   ```

   *(Alternatively, you can regenerate the expanded real HSC cutouts directly from NAOJ HSC PDR3 using your credentials via `python step11_fetch_real_hsc.py --download`, or regenerate synthetic `.npz` shards via `python step10_generate_datasets.py` and `python step11_generate_datasets.py`.)*

### Step 3: Verify Integrity & Run Benchmarks

```bash
# Run unit & zero-leakage tests (all 32 tests should pass)
python -m unittest tests.test_step11_pipeline tests.test_step10_pipeline tests.test_step7_training_evaluation tests.test_observation_controls -v

# Re-run Step 11 evaluation using the committed checkpoints
python step11_benchmark.py

# Optional: re-train Step 11 models from scratch
python step11_train_and_adapt.py --stage all --epochs-zs 12 --epochs-cv 10
```

See [outputs/STEP10_STEP11_TEAM_SUMMARY.md](../outputs/STEP10_STEP11_TEAM_SUMMARY.md) for the full narrative synthesis and before/after benchmark tables.
