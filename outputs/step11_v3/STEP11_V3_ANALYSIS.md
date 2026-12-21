# Step 11 v3: Anti-Overfitting & Anti-Shortcut Failure Fixes

## 1. Root-Cause Fixes Beyond Step 11 v2
1. **PSF-blended core ellipticity + asinh-DoG + off-center host search (`step11_v3_features.py`):** Fixes off-center unsubtracted hosts (`HSCJ2235-0047`), eliminates the bright-core `-2` negative DoG moat around compact rings (`232833+024214`), and removes inner 3 px elliptical core speckle.
2. **Anti-overfitting regularization:** `+-4 px` translation jitter, `8x` dihedral augmentation, `Mixup(alpha=0.2)`, `Dropout(0.25)`, `weight_decay=1e-3`, and joint real+synthetic validation stopping.
3. **Anti-shortcut expansion balancing:** Eliminates the `460 i / 40 i2` negative filter imbalance in `step11_real_expansion` and calibrates operating thresholds on curated HSC-Wide OOF (`Dev-115`) rather than unvetted SDSS spirals/pairs (`S11_NEG_SDSS_53715607`).

## 2. Locked Real-HSC Benchmark (`N = 271`)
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
| S11v3 ZS Pretrained | 0.6667 | 0.0060 | 0.9084 | 0.9166 | 70.0000 | 1.0000 | 35.0000 | 0.7648 |
| S11v3 Dev-115 Reg 5F+TTA | 0.9905 | 0.0181 | 0.9982 | 0.9973 | 104.0000 | 3.0000 | 1.0000 | 0.4564 |
| S11v3 Dev-Bal PureA 5F+TTA | 0.8667 | 0.0000 | 0.9971 | 0.9959 | 91.0000 | 0.0000 | 14.0000 | 0.6068 |

## 3. Controlled Stress Suites (`Step 11 v3`)
| label | variant | recall | fpr | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| S11v3 ZS Pretrained | s6_reference | 1.0000 | 0.0481 | 0.9979 | 0.9977 |
| S11v3 ZS Pretrained | s6_contrast_high | 0.9852 | 0.0444 | 0.9905 | 0.9879 |
| S11v3 ZS Pretrained | s6_noise_stress | 1.0000 | 0.0444 | 0.9963 | 0.9956 |
| S11v3 ZS Pretrained | sie_reference | 0.6650 | 0.0246 | 0.9349 | 0.9445 |
| S11v3 ZS Pretrained | sie_contrast_5x | 0.5074 | 0.0049 | 0.8892 | 0.9112 |
| S11v3 ZS Pretrained | sie_noise_stress | 0.5764 | 0.0148 | 0.9051 | 0.9197 |
| S11v3 Dev-115 Reg 5F+TTA | s6_reference | 1.0000 | 0.3074 | 0.9967 | 0.9952 |
| S11v3 Dev-115 Reg 5F+TTA | s6_contrast_high | 1.0000 | 0.2704 | 0.9927 | 0.9892 |
| S11v3 Dev-115 Reg 5F+TTA | s6_noise_stress | 1.0000 | 0.2630 | 0.9949 | 0.9921 |
| S11v3 Dev-115 Reg 5F+TTA | sie_reference | 0.9113 | 0.3300 | 0.9086 | 0.9256 |
| S11v3 Dev-115 Reg 5F+TTA | sie_contrast_5x | 0.8522 | 0.4532 | 0.8456 | 0.8835 |
| S11v3 Dev-115 Reg 5F+TTA | sie_noise_stress | 0.8079 | 0.2315 | 0.8738 | 0.8995 |
| S11v3 Dev-Bal PureA 5F+TTA | s6_reference | 0.9963 | 0.0667 | 0.9915 | 0.9881 |
| S11v3 Dev-Bal PureA 5F+TTA | s6_contrast_high | 0.9815 | 0.0444 | 0.9845 | 0.9744 |
| S11v3 Dev-Bal PureA 5F+TTA | s6_noise_stress | 1.0000 | 0.0741 | 0.9892 | 0.9810 |
| S11v3 Dev-Bal PureA 5F+TTA | sie_reference | 0.7734 | 0.0690 | 0.9222 | 0.9330 |
| S11v3 Dev-Bal PureA 5F+TTA | sie_contrast_5x | 0.6650 | 0.0640 | 0.8690 | 0.8961 |
| S11v3 Dev-Bal PureA 5F+TTA | sie_noise_stress | 0.6847 | 0.0542 | 0.8950 | 0.9149 |

## 4. Paired Bootstrap Comparison
| new_arm | baseline_arm | delta_recall_point | delta_recall_ci_low | delta_recall_ci_high | delta_fpr_point | delta_fpr_ci_low | delta_fpr_ci_high | delta_auc_point | delta_auc_ci_low | delta_auc_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zs_v3_pretrained | zs_v2_pretrained | 0.1143 | 0.0476 | 0.1810 | 0.0060 | 0.0000 | 0.0181 | 0.0714 | 0.0338 | 0.1150 |
| dev115_v3_reg_5fold_tta | dev115_v2_5fold_tta | 0.0095 | 0.0000 | 0.0286 | 0.0060 | -0.0181 | 0.0301 | 0.0036 | -0.0010 | 0.0112 |
| dev_bal_pureA_v3_5fold_tta | dev_exp_pureA_v2_5fold_tta | 0.2000 | 0.1238 | 0.2857 | 0.0000 | 0.0000 | 0.0000 | 0.0228 | 0.0106 | 0.0383 |
| dev_bal_pureA_v3_5fold_tta | dev115_v1 | -0.1048 | -0.1714 | -0.0476 | 0.0000 | 0.0000 | 0.0000 | -0.0002 | -0.0038 | 0.0033 |

## 5. Hardest Tracked Cases (v2 vs v3)
| Object ID | Label | v2 Dev-115 p | v2 PureA p | v3 Dev-115 Reg p | v3 Bal PureA p |
|---|---:|---:|---:|---:|---:|
| `HSCJ2331+0000` | 1 | 0.010 | 0.038 | 0.056 | 0.107 |
| `HSCJ2235-0047` | 1 | 0.053 | 0.307 | 0.921 | 0.952 |
| `232833+024214` | 1 | 0.251 | 0.158 | 0.791 | 0.520 |
| `090822-010752` | 1 | 1.000 | 0.043 | 0.999 | 0.505 |
| `015758-061426` | 1 | 0.970 | 0.043 | 0.978 | 0.132 |
| `092829-004513` | 1 | 0.975 | 0.108 | 0.999 | 0.472 |
| `HSC_NEG_B2_0016` | 0 | 0.560 | 0.264 | 0.186 | 0.151 |
| `HSC_NEG_B2_RG_0148` | 0 | 0.571 | 0.504 | 0.438 | 0.501 |
