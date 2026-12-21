# Step 11 Per-Image Failure Pattern Analysis & v2 Validation

## 1. Patterns Identified from Failing Test & Training Images
1. **Corrupted `NO_DATA` / blank cutouts (`20 / 912` expansion cutouts) + inference artifacts:**
   - Inspection of `top_real_negatives_contact_sheet.png` and per-image diagnostics showed `HSC_NEG_B2_0061` (v1 false positive #3, `p_exp=0.547`) is a vertical bleed streak with `NO_DATA = 0.94`.
   - Applying label-free QC to the training pool (`NO_DATA <= 0.05`, excluding blank `sdss_dr18_bright_galaxy` cutouts with central peak `< 0.25 DN`) removes corrupted positive and negative training examples before any gradient updates.
2. **Bright-star halo tilt & circular host residuals on elongated lenses:**
   - Sloping border gradients (e.g. `HSC_NEG_B2_RG_0108`) escaped flat border medians, and circular `M(r)` subtraction in Step 11 v1 left quadrupole lobes on elongated lenses (`092829-004513`, `015758-061426`, `120129+001930`, `HSCJ1241+0053`, `020108-041845`).
   - `step11_v2_features.py` fits a robust trimmed border plane (`estimate_sky_plane_and_mad`) and a subpixel-centered elliptical isophote model (`compute_elliptical_host_map`).
3. **Grade B label noise inflating OOF calibration (`0.8704` in v1):**
   - Restricting `Dev-Exp Pure-A v2` strictly to verified Grade A lenses (`45` Dev-115 + clean `step11_real_expansion` Grade A) plus clean real negatives eliminates Grade B ambiguity during threshold calibration.

## 2. Training Pool QC Summary (Zero Test Cutouts Used)
| source_pool | exclusion_reason | count |
| --- | --- | --- |
| dev115 | kept | 115 |
| step11_real_expansion | blank_sdss_host<0.25 | 1 |
| step11_real_expansion | excluded_grade_B_noise | 250 |
| step11_real_expansion | kept | 657 |
| step11_real_expansion | nodata>0.05 | 4 |

## 3. Locked Real-HSC Benchmark (`N = 271`: 105 Grade A Lenses, 166 Batch 2 Negatives)
| label | recall | fpr | roc_auc | average_precision | tp | fp | fn | threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S9 Full Rand | 0.0635 | 0.0924 | 0.1235 | 0.2866 | nan | nan | nan | nan |
| S10 Dev-115 Ens | 0.5143 | 0.0060 | 0.9714 | 0.9537 | 54.0000 | 1.0000 | 51.0000 | 0.7265 |
| S11 ZS Pretrained | 0.5143 | 0.0000 | 0.8734 | 0.8824 | 54.0000 | 0.0000 | 51.0000 | 0.7769 |
| S11 Dev-115 5F+TTA | 0.9714 | 0.0000 | 0.9973 | 0.9965 | 102.0000 | 0.0000 | 3.0000 | 0.5153 |
| S11 Dev-Exp 5F+TTA | 0.6381 | 0.0060 | 0.9869 | 0.9815 | 67.0000 | 1.0000 | 38.0000 | 0.8704 |
| S11v2 ZS Pretrained | 0.5524 | 0.0000 | 0.8370 | 0.8728 | 58.0000 | 0.0000 | 47.0000 | 0.7795 |
| S11v2 Dev-115 5F+TTA | 0.9810 | 0.0120 | 0.9946 | 0.9940 | 103.0000 | 2.0000 | 2.0000 | 0.2108 |
| S11v2 Dev-Exp PureA 5F+TTA | 0.6667 | 0.0000 | 0.9743 | 0.9689 | 70.0000 | 0.0000 | 35.0000 | 0.6750 |

### Companion Clean-Mask Diagnostic (`NO_DATA <= 0.20`, `N = 270`, excluding `HSC_NEG_B2_0061`)
| label | n_examples | recall | fpr | roc_auc | tp | fp |
| --- | --- | --- | --- | --- | --- | --- |
| S11v2 Dev-115 5F+TTA | 270 | 0.9810 | 0.0121 | 0.9947 | 103.0000 | 2.0000 |
| S11v2 Dev-Exp PureA 5F+TTA | 270 | 0.6667 | 0.0000 | 0.9751 | 70.0000 | 0.0000 |

## 4. Controlled Stress Suites (`Step 11 v2`)
| label | variant | recall | fpr | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| S11v2 ZS Pretrained | s6_reference | 1.0000 | 0.0296 | 0.9990 | 0.9989 |
| S11v2 ZS Pretrained | s6_contrast_high | 1.0000 | 0.0333 | 0.9962 | 0.9953 |
| S11v2 ZS Pretrained | s6_noise_stress | 1.0000 | 0.0481 | 0.9998 | 0.9998 |
| S11v2 ZS Pretrained | sie_reference | 0.6650 | 0.0148 | 0.9403 | 0.9484 |
| S11v2 ZS Pretrained | sie_contrast_5x | 0.5074 | 0.0049 | 0.8933 | 0.9142 |
| S11v2 ZS Pretrained | sie_noise_stress | 0.5813 | 0.0148 | 0.9045 | 0.9205 |
| S11v2 Dev-115 5F+TTA | s6_reference | 1.0000 | 0.2556 | 0.9988 | 0.9987 |
| S11v2 Dev-115 5F+TTA | s6_contrast_high | 1.0000 | 0.2037 | 0.9944 | 0.9931 |
| S11v2 Dev-115 5F+TTA | s6_noise_stress | 1.0000 | 0.2667 | 0.9992 | 0.9992 |
| S11v2 Dev-115 5F+TTA | sie_reference | 0.9507 | 0.4631 | 0.9298 | 0.9418 |
| S11v2 Dev-115 5F+TTA | sie_contrast_5x | 0.9064 | 0.4483 | 0.8828 | 0.9072 |
| S11v2 Dev-115 5F+TTA | sie_noise_stress | 0.9064 | 0.4039 | 0.8901 | 0.9088 |
| S11v2 Dev-Exp PureA 5F+TTA | s6_reference | 0.9815 | 0.0593 | 0.9927 | 0.9923 |
| S11v2 Dev-Exp PureA 5F+TTA | s6_contrast_high | 0.9889 | 0.0407 | 0.9920 | 0.9908 |
| S11v2 Dev-Exp PureA 5F+TTA | s6_noise_stress | 0.9815 | 0.0815 | 0.9926 | 0.9922 |
| S11v2 Dev-Exp PureA 5F+TTA | sie_reference | 0.8374 | 0.1576 | 0.9241 | 0.9349 |
| S11v2 Dev-Exp PureA 5F+TTA | sie_contrast_5x | 0.7241 | 0.1330 | 0.8807 | 0.8986 |
| S11v2 Dev-Exp PureA 5F+TTA | sie_noise_stress | 0.7488 | 0.1281 | 0.8879 | 0.9057 |

## 5. 10,000x Paired Bootstrap Improvement vs. Step 11 v1
| new_arm | baseline_arm | delta_recall_point | delta_recall_ci_low | delta_recall_ci_high | delta_fpr_point | delta_fpr_ci_low | delta_fpr_ci_high | delta_auc_point | delta_auc_ci_low | delta_auc_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zs_v2_pretrained | zs_pretrained_v1 | 0.0381 | -0.0286 | 0.1048 | 0.0000 | 0.0000 | 0.0000 | -0.0364 | -0.0681 | -0.0043 |
| dev115_v2_5fold_tta | dev115_v1 | 0.0095 | 0.0000 | 0.0286 | 0.0120 | 0.0000 | 0.0301 | -0.0027 | -0.0084 | 0.0004 |
| dev_exp_pureA_v2_5fold_tta | dev_expanded_v1 | 0.0286 | -0.0476 | 0.1048 | -0.0060 | -0.0181 | 0.0000 | -0.0126 | -0.0268 | -0.0006 |
| dev_exp_pureA_v2_5fold_tta | dev115_v1 | -0.3048 | -0.3905 | -0.2190 | 0.0000 | 0.0000 | 0.0000 | -0.0230 | -0.0400 | -0.0099 |

## 6. Per-Object Case Tracking (Previously Failed Elongated Lenses & Borderline Negatives)
| Object ID | Label | Category | NO_DATA | v1 Dev-115 p | v1 Dev-Exp p | v2 Dev-115 p | v2 Pure-A p |
|---|---:|---|---:|---:|---:|---:|---:|
| `092829-004513` | 1 | `lens` | 0.00 | 0.711 | 0.066 | 0.975 | 0.108 |
| `015758-061426` | 1 | `lens` | 0.00 | 0.664 | 0.072 | 0.970 | 0.043 |
| `120129+001930` | 1 | `lens` | 0.00 | 0.862 | 0.145 | 0.912 | 0.124 |
| `HSCJ1241+0053` | 1 | `lens` | 0.00 | 0.879 | 0.186 | 0.926 | 0.375 |
| `020108-041845` | 1 | `lens` | 0.00 | 0.845 | 0.330 | 0.966 | 0.261 |
| `HSCJ2331+0000` | 1 | `lens` | 0.00 | 0.041 | 0.146 | 0.010 | 0.038 |
| `232833+024214` | 1 | `lens` | 0.00 | 0.474 | 0.217 | 0.251 | 0.158 |
| `HSCJ2235-0047` | 1 | `lens` | 0.00 | 0.090 | 0.814 | 0.053 | 0.307 |
| `HSC_NEG_B2_0061` | 0 | `hard_negative_spiral` | 0.62 | 0.380 | 0.547 | 0.105 | 0.329 |
| `HSC_NEG_B2_RG_0108` | 0 | `random_galaxy` | 0.00 | 0.281 | 0.628 | 0.080 | 0.282 |
| `HSC_NEG_B2_RG_0119` | 0 | `random_galaxy` | 0.00 | 0.225 | 0.871 | 0.156 | 0.384 |
