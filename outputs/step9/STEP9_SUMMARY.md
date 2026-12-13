# Step 9 Analysis Summary: Controlled Severity Sweeps, Ablations, and Real-HSC Auditing

**Project:** Strong Gravitational Lens Failure Modes & Domain Randomization Robustness (`strong-lens-failure-modes`)  
**Evaluation Scope:** 15 Frozen Checkpoints (5 Training Conditions × 3 Independent Random Seeds: `11, 22, 33`)  
**Operating Regime:** Frozen validation-selected operating thresholds and frozen training pixel normalizations (`mean`, `std`) from Steps 7/8. No model retraining or test-set threshold re-tuning.  
**Execution Timestamp:** 2026-11-26  

---

## Executive Summary

Step 9 completes the multi-condition, multi-seed evaluation of deep learning strong lens finders across controlled observational severity sweeps (PSF blur, background noise, and foreground-to-arc contrast) and real Subaru Hyper Suprime-Cam (HSC) PDR3 cutouts. Using 15 frozen ResNet-18 models trained under five distinct conditions (`fixed`, `full_randomization`, `without_blur_randomization`, `without_noise_randomization`, and `without_contrast_randomization`), we measured empirical detection recall, false positive rates (FPR), ROC AUC, and Average Precision (AP), backed by 10,000-iteration paired bootstrap confidence intervals and Wilson score intervals.

### Primary Scientific Findings:
1. **Severe Degradation under High Contrast & Faint Arcs (Exploratory):** Models trained with fixed contrast experience catastrophic failure when foreground lens galaxies outshine lensed arcs (`contrast_high`, flux ratio 2.0x), where `fixed` recall collapses from $0.993 \pm 0.006$ at reference to **$0.000 \pm 0.000$** ($p < 0.0001$). Contrast domain randomization completely rescues detection, maintaining **$0.988 \pm 0.015$** recall.
2. **Noise Randomization Prevents False Alarm Explosions:** Under elevated background noise ($\sigma = 0.0922\text{ DN/px}$), models trained without noise randomization suffer severe false alarm instability, exhibiting an average FPR of **$0.116 \pm 0.134$** (reaching up to $0.270$ in individual seeds), whereas `full_randomization` suppresses false alarms to **$0.004 \pm 0.004$**.
3. **Mild Blur Robustness Across Natural PSF Variations:** Across the measured HSC seeing range ($0.942\text{''}$ to $1.157\text{''}$ FWHM), both fixed and randomized models preserve high recall ($>0.975$) and low FPR ($<0.004$), indicating that moderate PSF variations alone do not induce major failure modes in this resolution regime.
4. **The Reality Gap on Real HSC Cutouts (Exploratory / Incomplete):** All purely synthetic models suffer a profound domain gap when evaluated on real HSC cutouts. Detection recall on 105 confirmed Grade A lenses ranges between $3.8\%$ and $9.2\%$, while false positive rates on real negative galaxy cutouts range from $1.9\%$ to $35.6\%$. Domain randomization alone does not bridge the synthetic-to-real gap without targeted transfer learning or domain adaptation.

> [!IMPORTANT]
> **Strict Reporting & Caveat Disclosures:**
> 1. **No Matched-FPR Conflation:** All recall values are reported strictly at each model's frozen, validation-selected decision threshold. Because empirical test FPRs differ across severity levels and training conditions, recall comparisons must **never** be interpreted as matched-FPR.
> 2. **Contrast Sweep Status:** The foreground-to-arc flux ratio sweep ($0.5\times$ to $2.0\times$) evaluates exploratory physical stress beyond the baseline HSC noise/PSF distributions.
> 3. **Real-HSC Test Sample Status:** Labeled **exploratory / incomplete**. While 105 test lenses were fully verified with zero development leakage, exactly 104 unique test negatives were available in `Batch 2/` (80 test negatives remain missing: 78 `random_galaxy` and 2 `hard_negative_merger_tidal`).

---

## 1. Synthesis of Core Research Questions

### RQ1: Which distortions degrade detection in controlled tests?
* **Foreground-to-Arc Contrast Ratio:** This represents the single most catastrophic failure mode identified. As the foreground galaxy flux increases relative to the arc from $0.5\times$ to $2.0\times$ (holding blur and noise at reference):
  * At $0.5\times$, $0.707\times$, and $1.0\times$ (reference), all conditions maintain $>99\%$ recall.
  * At $1.414\times$, `fixed` model recall drops precipitously to **$0.589 \pm 0.012$**.
  * At $2.0\times$ (`contrast_high`), `fixed` model recall collapses completely to **$0.000 \pm 0.000$**.
* **Elevated Background Noise:** Background noise degradation manifests primarily as false alarm inflation rather than missed detections. At $\sigma = 0.0922\text{ DN/px}$, recall remains high across all conditions ($\ge 0.989$), but noise-unaware models lose discrimination capacity.
* **PSF Seeing / Blur:** Across the empirical HSC PDR3 seeing distribution ($0.942\text{''}$ to $1.157\text{''}$), recall remains robust across all models ($\ge 0.977$), with FPR remaining below $0.004$.

### RQ2: Does full domain randomization improve recovery across stress conditions and real HSC cutouts?
* **On Controlled Synthetic Stress:** Yes, full domain randomization provides decisive recovery on stress regimes:
  * On `contrast_high`: `full_randomization` achieves **$0.988 \pm 0.015$** recall (paired $\Delta\text{Recall} = +0.988$ vs. `fixed`, 95% bootstrap CI: $[+0.976, +0.996]$, $p < 0.0001$).
  * On `noise_stress`: `full_randomization` maintains **$0.999 \pm 0.002$** recall and **$0.004 \pm 0.004$** FPR.
  * On `blur_stress`: `full_randomization` achieves **$0.996 \pm 0.006$** recall vs. $0.991 \pm 0.002$ for `fixed`.
* **On Real HSC Cutouts:** No. Full domain randomization improves recall only marginally (from $0.038 \pm 0.025$ in `fixed` to $0.063 \pm 0.005$ in `full_randomization`, paired $\Delta\text{Recall} = +0.025$, 95% CI: $[+0.000, +0.057]$), while tripling the empirical false positive rate on real non-lenses from $0.019 \pm 0.017$ to $0.096 \pm 0.035$.

### RQ3: Which randomization ingredients contribute most to robustness?
Through systematic single-factor ablation (`without_blur`, `without_noise`, `without_contrast`):
1. **Contrast Randomization:** The most critical ingredient for lens feature detection. Removing contrast randomization (`without_contrast_randomization`) causes recall on `contrast_high` to drop from $0.988$ down to **$0.225 \pm 0.020$** ($\Delta\text{Recall} = -0.763$, 95% CI: $[-0.793, -0.733]$, $p < 0.0001$).
2. **Noise Randomization:** The most critical ingredient for false positive suppression. Removing noise randomization (`without_noise_randomization`) causes the test FPR under elevated noise to spike by $+11.2\%$ ($0.116 \pm 0.134$ vs. $0.004 \pm 0.004$), whereas full randomization remains stable.
3. **Blur Randomization:** Contributes marginal gains in recall under severe blur ($0.996$ vs. $0.989$), but is largely redundant when noise and contrast variations are active.

### RQ4: Does domain randomization increase false positive rates?
* **In Controlled Synthetic Regimes:** Domain randomization incurs only a negligible FPR penalty under reference conditions ($0.002 \pm 0.002$ vs. $0.000 \pm 0.000$). Under low contrast ($0.5\times$), full randomization shows a small FPR elevation ($0.031 \pm 0.015$ vs. $0.006 \pm 0.002$).
* **On Real HSC Cutouts:** Yes, significantly. Because domain-randomized networks learn broader decision boundaries to accommodate synthetic noise and flux variations, they trigger substantially more false alarms on complex astrophysical contaminants:
  * On Ordinary Galaxies: FPR increases from $6.2\%$ (`fixed`) to $13.6\%$ (`full_randomization`).
  * On Hard Negative Spirals: FPR increases from $1.2\%$ (`fixed`) to $12.3\%$ (`full_randomization`).
  * On Hard Negative Mergers/Tidal Structures: FPR increases from $0.0\%$ (`fixed`) to $8.3\%$ (`full_randomization`).
  * In ablated conditions lacking noise or contrast randomization, real-HSC FPR degrades even further to $28.8\%$ and $35.6\%$.

---

## 2. Quantitative Summary Tables

### Table 1: Model Performance Across Controlled Regimes (Condition Mean ± SD)

| Condition | Variant / Regime | Recall | 95% Wilson CI | FPR | 95% Wilson CI | ROC AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fixed`** | `reference` | 0.993 ± 0.006 | [0.971, 0.998] | 0.000 ± 0.000 | [0.000, 0.014] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `blur_stress` (1.157") | 0.991 ± 0.002 | [0.970, 0.998] | 0.000 ± 0.000 | [0.000, 0.014] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `noise_stress` (0.092 DN) | 0.989 ± 0.006 | [0.967, 0.997] | 0.000 ± 0.000 | [0.000, 0.014] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `contrast_low` (0.5x) | 0.994 ± 0.002 | [0.974, 0.999] | 0.006 ± 0.002 | [0.001, 0.024] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `contrast_high` (2.0x) | **0.000 ± 0.000** | [0.000, 0.014] | 0.000 ± 0.000 | [0.000, 0.014] | 0.960 ± 0.018 | 0.975 ± 0.010 |
| | `overall_real_hsc` | 0.038 ± 0.025 | [0.015, 0.094] | 0.019 ± 0.017 | [0.005, 0.067] | 0.094 ± 0.020 | 0.360 ± 0.006 |
| **`full_randomization`** | `reference` | 1.000 ± 0.000 | [0.986, 1.000] | 0.002 ± 0.002 | [0.000, 0.017] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `blur_stress` (1.157") | 0.996 ± 0.006 | [0.979, 0.999] | 0.001 ± 0.002 | [0.000, 0.015] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `noise_stress` (0.092 DN) | 0.999 ± 0.002 | [0.983, 1.000] | 0.004 ± 0.004 | [0.001, 0.021] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `contrast_low` (0.5x) | 1.000 ± 0.000 | [0.986, 1.000] | 0.031 ± 0.015 | [0.016, 0.059] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `contrast_high` (2.0x) | **0.988 ± 0.015** | [0.965, 0.996] | 0.000 ± 0.000 | [0.000, 0.014] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | `overall_real_hsc` | 0.063 ± 0.005 | [0.031, 0.125] | 0.096 ± 0.035 | [0.053, 0.168] | 0.132 ± 0.014 | 0.381 ± 0.006 |
| **`without_blur`** | `blur_stress` (1.157") | 0.989 ± 0.010 | [0.967, 0.997] | 0.000 ± 0.000 | [0.000, 0.014] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **`without_noise`** | `noise_stress` (0.092 DN) | 1.000 ± 0.000 | [0.986, 1.000] | **0.116 ± 0.134** | [0.083, 0.159] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **`without_contrast`** | `contrast_high` (2.0x) | **0.225 ± 0.020** | [0.179, 0.278] | 0.000 ± 0.000 | [0.000, 0.014] | 0.970 ± 0.023 | 0.981 ± 0.014 |

---

### Table 2: Paired Differences (10,000-Iteration Bootstrap Resampling)

| Baseline Model | Comparison Model | Test Variant | $\Delta$Recall (95% CI) | $p$-value | $\Delta$FPR (95% CI) | $p$-value |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `fixed` | `full_randomization` | `reference` | $+0.007$ $[+0.001, +0.017]$ | $0.008$ | $+0.003$ $[+0.000, +0.007]$ | $0.082$ |
| `fixed` | `full_randomization` | `blur_stress` | $+0.005$ $[+0.000, +0.011]$ | $0.046$ | $+0.001$ $[+0.000, +0.004]$ | $0.317$ |
| `fixed` | `full_randomization` | `noise_stress` | $+0.010$ $[+0.000, +0.024]$ | $0.016$ | $+0.004$ $[+0.000, +0.010]$ | $0.046$ |
| `fixed` | `full_randomization` | `contrast_high` | **$+0.988$ $[+0.976, +0.996]$** | $<0.0001$ | $0.000$ $[0.000, 0.000]$ | $1.000$ |
| `fixed` | `full_randomization` | `overall_real_hsc` | $+0.025$ $[+0.000, +0.057]$ | $0.058$ | $+0.077$ $[+0.038, +0.125]$ | $<0.001$ |
| `full_rand` | `without_contrast` | `contrast_high` | **$-0.763$ $[-0.793, -0.733]$** | $<0.0001$ | $0.000$ $[0.000, 0.000]$ | $1.000$ |
| `full_rand` | `without_noise` | `noise_stress` | $+0.001$ $[+0.000, +0.003]$ | $0.317$ | **$+0.112$ $[+0.078, +0.152]$** | $<0.0001$ |
| `full_rand` | `without_blur` | `blur_stress` | $-0.007$ $[-0.015, -0.001]$ | $0.032$ | $-0.001$ $[-0.004, +0.000]$ | $0.317$ |

---

## 3. Real-HSC Sample Reconciliation & Audit

* **Audit Registry:** `outputs/step9/step9_hsc_sample_audit.csv` (425 total rows).
* **Positives (Lenses):**
  * Grade A Lens Workbook: 150 rows (45 development cutouts + 105 proposed test cutouts).
  * Disk Cutouts: Exactly 155 FITS files in `Grade A Lenses/`.
  * Leakage Check: Verified via sky coordinates against the 45 development cutouts. **Zero cross-split overlap/leakage detected** ($0$ common systems).
  * Evaluation Positive Sample: **105 Grade A lens cutouts** ($78$ in `i`-band, $27$ in `i2`-band).
* **Negatives (Non-Lenses):**
  * Batch 2 Workbook: 194 rows (10 duplicate development cutouts + 184 proposed test cutouts).
  * Batch 2 Disk Cutouts: Exactly 147 FITS files.
  * Reconciled Test Negatives: Exactly **104 unique non-development negative cutouts** evaluated ($66$ ordinary galaxies, $17$ spiral galaxies, $11$ ring galaxies, $10$ merger/tidal structures).
  * Missing Negatives: Exactly **80 proposed test cutouts are missing from disk** ($78$ `random_galaxy`, $2$ `hard_negative_merger_tidal`).
* **Evaluation Status:** Labeled **exploratory / incomplete**. The current 209-cutout sample provides upper-bound false-alarm diagnostics on structured contaminants (spirals, rings, mergers) but lacks the statistical power of the planned 184-negative test split.

---

## 4. Deliverables Index

All deliverables have been created and verified on disk under `outputs/step9/`:

1. **Preflight Audit:**
   * [`preflight_15runs_audit.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/preflight_15runs_audit.csv): 15 rows detailing checkpoint paths, frozen training normalization statistics, and validation-selected thresholds.
2. **Severity Sweep Datasets & Manifests:**
   * `datasets/step9_severity_sweep/`: 8 intermediate severity datasets (4,320 total image cutouts across 24 NPZ shards).
   * [`severity_manifest.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/datasets/step9_severity_sweep/severity_manifest.csv): 4,320 rows with exact PSF FWHM, noise $\sigma$, and flux ratio metadata.
   * [`quality_check.json`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/datasets/step9_severity_sweep/quality_check.json): Finite image checks, exact scene/pair seed matching, and bit-level reference baseline verification.
3. **Inference Predictions:**
   * `outputs/step9/predictions/`: 135 prediction CSVs ($120$ synthetic sweeps + $15$ real-HSC evaluations).
4. **Metrics & Statistical Analyses:**
   * [`step9_long_metrics.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/step9_long_metrics.csv): 500 rows covering all 15 checkpoints, 5 condition aggregates (mean $\pm$ SD), 13 synthetic variants, and real-HSC subgroups with Wilson 95% CIs.
   * [`step9_paired_changes.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/step9_paired_changes.csv): 474 rows of paired bootstrap comparisons (10,000 iterations) with 95% empirical CIs and $p$-values.
   * [`step9_hsc_sample_audit.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/step9_hsc_sample_audit.csv): 425 rows reconciling workbooks, disk files, deduplication, and cross-split leakage checks.
   * [`step9_hsc_exploratory_metrics.csv`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/step9_hsc_exploratory_metrics.csv): Detailed exploratory performance by negative subtype and filter.
5. **Publication-Quality Figures:**
   * [`fig1_blur_severity_response.png`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/figures/fig1_blur_severity_response.png): Recall & FPR vs. PSF FWHM across 5 blur levels.
   * [`fig2_noise_severity_response.png`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/figures/fig2_noise_severity_response.png): Recall & FPR vs. Noise $\sigma$ across 5 noise levels.
   * [`fig3_contrast_severity_response.png`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/figures/fig3_contrast_severity_response.png): Recall & FPR vs. Foreground-to-Arc Flux Ratio (Exploratory log scale).
   * [`fig4_ablation_and_real_hsc_comparison.png`](file:///C:/Users/LPBla/Downloads/strong-lens-failure-modes-main/strong-lens-failure-modes-main/outputs/step9/figures/fig4_ablation_and_real_hsc_comparison.png): Multi-panel ablation comparisons across synthetic stress regimes and exploratory real-HSC categories.
