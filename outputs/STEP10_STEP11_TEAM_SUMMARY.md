# Steps 10 & 11 Team Summary: Fixing Sim-to-Real Domain Collapse, Contrast Failure & Threshold Instability

**Repository:** `strong-lens-failure-modes`  
**Evaluation Guardrail:** All models are compared on the exact same **locked `N = 271` real HSC PDR3 test cutouts** (`105` confirmed Grade A lenses + `166` Batch 2 negatives) and matched controlled stress suites, with **zero test-set leakage** and frozen Step 6–9 baselines kept intact.

---

## Executive Summary: Progression from Step 9 → Step 10 → Step 11

| Pipeline & Model | Training Real HSC Cutouts | Real-HSC Recall (`N=105`) | Real-HSC FPR (`N=166`) | Real-HSC ROC AUC | AP | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Step 9** `fixed` *(Baseline)* | `0` | `0.038` | `0.018` | `0.092` | `0.266` | Inverted ranking due to `+43σ` bright-core saturation |
| **Step 9** `full_randomization` *(Baseline)* | `0` | `0.063` | `0.092` | `0.123` | `0.287` | Marginal recall + 5× higher real false alarms |
| **Step 10** Zero-Shot `fixed` | `0` | `0.194` | `0.042` | `0.543` | `0.555` | `asinh` normalization + dev-calibrated brightness removes AUC inversion |
| **Step 10** Zero-Shot `full_randomization` | `0` | `0.213` | `0.006` | `0.425` | `0.542` | **3.4×** recall & **15× lower** FPR without real training cutouts |
| **Step 10** `dev115_adapted` *(1-seed avg)* | `115` | `0.597` | `0.028` | `0.954` | `0.929` | Nearly **10×** recall & **3× lower** FPR vs. Step 9 |
| **Step 10** `dev115_adapted` *(3-seed ens)* | `115` | `0.514` (`0.724` @ `0.50`) | `0.006` (`0.024` @ `0.50`) | `0.971` | `0.954` | Ensembling cuts single-seed threshold variance |
| **Step 11** Zero-Shot Scratch *(3-ch + SIE)* | `0` | `0.381` | `0.006` | **`0.834`** | `0.832` | Azimuthal host removal + `SIE+SHEAR` unlocks strong zero-shot transfer |
| **Step 11** Zero-Shot Pretrained *(3-ch + SIE)* | `0` | **`0.514`** | **`0.000`** | **`0.873`** | **`0.882`** | **51.4% real lens recall with 0 real training cutouts** |
| **Step 11** `Dev-115` 5-Fold + 8× TTA | `115` | **`0.971`** (`0.981` @ `5%`) | **`0.000`** (`0.060` @ `5%`) | **`0.997`** | **`0.996`** | Peak accuracy on Grade A vs. Batch 2 (note bright-host caveat below) |
| **Step 11** `Dev-Expanded` 5-Fold + 8× TTA | `1,027` | **`0.638`** (`0.705` @ `5%`) | **`0.006`** (`0.006` @ `5%`) | **`0.987`** | **`0.981`** | Best calibrated generalization across bright galaxies & extreme stress |

---

## 1. What We Found & Fixed in Step 10 (`step10_*`)

### Root Causes Diagnosed in Step 9
1. **Unscaled Bright-Core Saturation (`ROC AUC = 0.092–0.123`):** Real Grade A HSC lenses peak at median **`12.27 DN/px`** (`center_mean = 1.77 DN/px`), whereas Step 6 synthetic galaxies peaked at `2.74–3.06 DN/px` (`lens_mag ∈ [20.6, 22.4]`), and real `Batch 2` negatives peaked at `0.22–0.31 DN/px`. Dividing by Step 9's fixed global scalar `(x - 0.043) / 0.284` drove real Grade A lenses to **`+43σ` (`up to 110σ`)**, collapsing predicted probabilities to **`0.000`**.
2. **Uncalibrated Simulator Bounds:** Measuring only the `45` isolated development lenses showed median host brightness is **`19.42` mag (`18.69–19.97` 10th–90th)**—brighter than Step 6's entire `[20.6, 22.4]` range—and `variance_scale` (`1.156`) had not been applied.
3. **Threshold Volatility (`0.018` to `0.999`):** Validation on trivial `AUC ≈ 1.000` reference splits yielded degenerate cutoffs (`0.0182` in `without_noise` seed `11`, `0.998` in `fixed`), causing `0%` recall at `2.0×` contrast and `26.7%–76.5%` FPR spikes.

### Step 10 Fixes Implemented
- **Per-Cutout Sky-Subtracted `arcsinh` (`step10_preprocessing.py`):** Subtracts border sky median and scales via `arcsinh((I - sky_med) / (3 * max(sky_mad, 0.03)))` identically across synthetic and real cutouts (`110σ` peak → `5.8`).
- **Dev-Calibrated Simulator (`step10_generate_datasets.py`):** Calibrated `lens_mag` to `(18.36, 22.40)`, widened contrast bounds to `[0.3×, 5.0×]`, applied `var_scale = 1.1560`, added outer-field neighbor clutter and faint-host non-lenses, and stressed the validation split.
- **Regularized Calibration (`step10_train_and_eval.py`):** Added `label_smoothing=0.05`, 8× dihedral augmentations, validation temperature scaling `T`, and `2%` FPR validation calibration.
- **Zero-Leakage `Dev-115` Adaptation (`step10_domain_adapt.py`):** Fine-tuned `full_randomization` on the `115` development cutouts (`45` lenses + `70` non-lenses) mixed with synthetic replay (`held-out dev_val_AUC = 0.9841–1.0000`).

### Step 10 Controlled Stress Recovery (`contrast_high = 2.0×`, `s10_contrast_5x = 5.0×`, `noise_stress`)

| Pipeline | Condition | Variant | Recall | FPR | ROC AUC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Step 9 Baseline | `fixed` | `contrast_high` (`2.0×`) | `0.000` | `0.000` | `0.960` |
| Step 10 Zero-Shot | `fixed` | `contrast_high` (`2.0×`) | **`0.988`** | `0.001` | `1.000` |
| Step 10 Zero-Shot | `full_randomization` | `contrast_high` (`2.0×`) | **`0.998`** | `0.009` | `1.000` |
| Step 10 Zero-Shot | `fixed` | `s10_contrast_5x` (`5.0×`) | `0.278` | `0.002` | `0.960` |
| Step 10 Zero-Shot | `full_randomization` | `s10_contrast_5x` (`5.0×`) | **`0.869`** | `0.005` | `0.992` |
| Step 10 `Dev-115` | `dev115_adapted` | `s10_contrast_5x` (`5.0×`) | **`0.887`** | `0.082` | `0.978` |

---

## 2. What We Found & Built in Step 11 (`step11_*`)

### Step 10 Error Findings Driving Step 11
1. **Border-Star Sky Inflation:** `3` of Step 10's top `4` false positives (`HSC_NEG_B2_RG_0059`, `RG_0067`, `0061`) had bright stars right on the cutout border (`10.8–40.3 DN` at `y = 0` or `95`), inflating border `sky_mad` (`0.763` in `0061`), while global average pooling ignored center-vs-corner position.
2. **Isotropic `SIS` & Small-Fold Cutoff Noise:** Single-split `N=23` validation thresholds (`0.565`, `0.698`, `0.917`) discarded recall, while isotropic `SIS` (`θ_E ≤ 1.25"`) missed elliptical `SIE+SHEAR` quads/folds.
3. **Need for Bright Non-Lens Counter-Examples:** In `Dev-115`, `Batch 2` non-lenses are much fainter than Grade A ellipticals, risking central-brightness reliance unless real bright non-lens galaxies are included.

### Step 11 Upgrades Implemented
- **3-Channel Edge-Immune Physics Input (`step11_features.py`):**
  - **Ch 0:** Sector-clipped sky-subtracted `asinh(SNR / 3)` (drops brightest 3 of 8 border sectors so edge stars don't inflate `sky_mad`).
  - **Ch 1:** Subpixel-centered azimuthal radial-median residual (`I - M(r)`), stripping smooth elliptical host glare to isolate tangential lensing arcs.
  - **Ch 2:** Center-weighted Difference-of-Gaussians detail (`1 / (1 + (r/26)^4)`) suppressing corner artifacts.
- **Elliptical `SIE + SHEAR` Simulation (`step11_generate_datasets.py`):** Expanded to `SIE+SHEAR`, `θ_E ∈ [0.60", 2.35"]`, and bright border-star clutter in both classes.
- **Expanded Real HSC Training Pool (`step11_fetch_real_hsc.py`):** Downloaded **`912` new HSC-I PDR3 FITS cutouts** (`412` disjoint SuGOHI Grade A/B `GG` lenses + `500` disjoint SDSS DR18 bright galaxies `18.0–21.5 mag` and field offsets), expanding our real dev pool from `115` to **`1,027` cutouts (`457` lenses + `570` non-lenses)**.
- **5-Fold OOF Calibration + 8× Dihedral TTA (`step11_train_and_adapt.py`):** Pooled TTA logits across all 5 dev CV folds to fit one global ensemble temperature `T` and lock OOF thresholds at `2.5%` and `5.0%` FPR.

### Step 11 Controlled Stress Comparison (`oof_fpr025`)

| Model | `s6_reference` (Rec / FPR / AUC) | `s6_contrast_high` (`2.0×`) | `sie_reference` (Rec / FPR / AUC) | `sie_contrast_5x` (`5.0×`) | `sie_noise_stress` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S11 ZS Scratch` | `1.000 / 0.111 / 0.984` | `0.993 / 0.085 / 0.978` | `0.616 / 0.030 / 0.908` | `0.374 / 0.005 / 0.860` | `0.537 / 0.025 / 0.889` |
| `S11 ZS Pretrained` | `1.000 / 0.041 / 0.999` | `0.996 / 0.037 / 0.995` | `0.680 / 0.020 / 0.934` | `0.433 / 0.005 / 0.869` | `0.631 / 0.025 / 0.898` |
| `S11 Dev-115 5F+TTA` | `1.000 / 0.163 / 0.996` | `1.000 / 0.159 / 0.993` | `0.852 / 0.158 / 0.920` | `0.783 / 0.335 / 0.819` | `0.764 / 0.138 / 0.883` |
| `S11 Dev-Exp 5F+TTA` | `0.874 / 0.026 / 0.991` | `0.911 / 0.030 / 0.989` | `0.576 / 0.015 / 0.911` | `0.389 / 0.010 / 0.834` | `0.527 / 0.015 / 0.871` |

### Paired Bootstrap Gains vs. Earlier Steps (`N = 271` Real HSC, 10,000 Iterations)
- **`Dev-115 5F+TTA` vs. Step 9 `full_rand` (seed 11):** `ΔRecall = +0.905` (`95% CI: [+0.848, +0.952]`), `ΔFPR = -0.054`, `ΔAUC = +0.867` (`[+0.806, +0.923]`).
- **`Dev-115 5F+TTA` vs. Step 10 `dev115` (seed 22):** `ΔRecall = +0.314` (`95% CI: [+0.229, +0.400]`), `ΔFPR = -0.024`, `ΔAUC = +0.021` (`[+0.009, +0.038]`).
- **`Dev-Expanded 5F+TTA` vs. Step 9 `full_rand` (seed 11):** `ΔRecall = +0.571` (`95% CI: [+0.457, +0.676]`), `ΔFPR = -0.048`, `ΔAUC = +0.856` (`[+0.791, +0.915]`).

---

## 3. Important Scientific Caveats & Verification Notes

1. **Zero Data Leakage Confirmed (5-Point Forensic Audit):** Across all `1,027` real training/CV cutouts vs. all `271` locked test cutouts (`278,317` pairs), there are **`0` ID overlaps**, **`0` FITS MD5 duplicates**, and a minimum sky separation of **`36.84"`** (`55.66"` minimum for newly fetched Step 11 cutouts; `0` pairs within `25"`).
2. **Interpreting `0.0%` Real-HSC FPR on `S11 Dev-115 5F+TTA` & `S11 ZS Pretrained`:**
   - In `dev115_5fold_tta`, top test negatives scored **`0.5124`** (`HSC_NEG_B2_0056`) and **`0.5122`** (`HSC_NEG_B2_0037`)—just `0.003` below the `0.5153` threshold (`0.50` gives `1.2%` FPR; `@5%` OOF cutoff gives `6.0%` FPR), and the 95% Wilson upper bound for `0 / 166` is still **`2.3%`**.
   - More importantly, `S11 Dev-115` exhibits **`16.3%–33.5%` FPR** on synthetic bright-host negatives (`s6_reference`, `sie_contrast_5x`) because `Batch 2` real negatives are mostly fainter than `Grade A` ellipticals. Adding `500` bright SDSS non-lenses in **`S11 Dev-Expanded`** eliminated that bright-core shortcut (**`1.0%–3.0%` synthetic bright-host FPR**), achieving **`0.987` real-HSC AUC**, **`0.6%` real FPR**, and **`63.8%–70.5%` recall**.
3. **Exploratory Real-HSC Sample Caveat:** The `271`-cutout test set (`105` lenses + `166` negatives) still reflects the `18` uncovered `random_galaxy` coordinates outside HSC PDR3 `pdr3_wide` sky coverage.
4. **Unit Test Suite:** `python -m unittest tests.test_step11_pipeline tests.test_step10_pipeline tests.test_step7_training_evaluation tests.test_observation_controls -v` passed all **`32` tests (`OK`, `3.210s`)**.
