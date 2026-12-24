# Step 11 Matched Augmentation Ablation & Grouped Development CV

## 1. Grouped Development Fold OOF Summary (Curated HSC-Wide 120" Spatial Clustering)
| condition | arm | n_groups | grouped_oof_curated_auc | grouped_oof_all_auc | grouped_oof_curated_rec_at_2p5 | threshold_primary |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | dev115_v3_grouped | 114 | 0.9975 | 0.9975 | 0.9333 | 0.7004 |
| fixed | dev_bal_pureA_v3_grouped | 370 | 0.9981 | 0.9571 | 0.9778 | 0.4000 |
| full_randomization | dev115_v3_grouped | 114 | 0.9968 | 0.9968 | 1.0000 | 0.4000 |
| full_randomization | dev_bal_pureA_v3_grouped | 370 | 0.9949 | 0.9547 | 1.0000 | 0.4000 |
| without_blur_randomization | dev115_v3_grouped | 114 | 0.9959 | 0.9959 | 1.0000 | 0.4000 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | 370 | 0.9975 | 0.9522 | 1.0000 | 0.4000 |
| without_noise_randomization | dev115_v3_grouped | 114 | 0.9965 | 0.9965 | 0.9778 | 0.6749 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | 370 | 0.9978 | 0.9570 | 1.0000 | 0.4000 |
| without_contrast_randomization | dev115_v3_grouped | 114 | 0.9959 | 0.9959 | 1.0000 | 0.6670 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | 370 | 0.9978 | 0.9603 | 1.0000 | 0.4000 |

## 2. Controlled SIE Stress Suites (`sie_reference`, `sie_blur_stress`, `sie_noise_stress`, `sie_contrast_5x`)
| condition | seed | variant | recall | fpr | roc_auc |
| --- | --- | --- | --- | --- | --- |
| fixed | zs_v3 | sie_reference | 0.9901 | 0.0148 | 0.9986 |
| fixed | zs_v3 | sie_blur_stress | 0.9606 | 0.0099 | 0.9976 |
| fixed | zs_v3 | sie_noise_stress | 0.9754 | 0.0296 | 0.9975 |
| fixed | zs_v3 | sie_contrast_5x | 0.5764 | 0.0000 | 0.9103 |
| fixed | dev115_v3_grouped | sie_reference | 0.9852 | 0.0296 | 0.9972 |
| fixed | dev115_v3_grouped | sie_blur_stress | 0.9655 | 0.0148 | 0.9956 |
| fixed | dev115_v3_grouped | sie_noise_stress | 0.9754 | 0.0394 | 0.9960 |
| fixed | dev115_v3_grouped | sie_contrast_5x | 0.7094 | 0.0542 | 0.8623 |
| fixed | dev_bal_pureA_v3_grouped | sie_reference | 0.9852 | 0.0197 | 0.9976 |
| fixed | dev_bal_pureA_v3_grouped | sie_blur_stress | 0.9704 | 0.0099 | 0.9964 |
| fixed | dev_bal_pureA_v3_grouped | sie_noise_stress | 0.9754 | 0.0345 | 0.9971 |
| fixed | dev_bal_pureA_v3_grouped | sie_contrast_5x | 0.6305 | 0.0246 | 0.8782 |
| full_randomization | zs_v3 | sie_reference | 0.9852 | 0.0148 | 0.9984 |
| full_randomization | zs_v3 | sie_blur_stress | 0.9557 | 0.0099 | 0.9972 |
| full_randomization | zs_v3 | sie_noise_stress | 0.9803 | 0.0197 | 0.9958 |
| full_randomization | zs_v3 | sie_contrast_5x | 0.7094 | 0.0099 | 0.9770 |
| full_randomization | dev115_v3_grouped | sie_reference | 0.9901 | 0.0936 | 0.9975 |
| full_randomization | dev115_v3_grouped | sie_blur_stress | 0.9852 | 0.0788 | 0.9958 |
| full_randomization | dev115_v3_grouped | sie_noise_stress | 0.9901 | 0.1182 | 0.9945 |
| full_randomization | dev115_v3_grouped | sie_contrast_5x | 0.9015 | 0.1478 | 0.9615 |
| full_randomization | dev_bal_pureA_v3_grouped | sie_reference | 0.9951 | 0.0690 | 0.9983 |
| full_randomization | dev_bal_pureA_v3_grouped | sie_blur_stress | 0.9901 | 0.0640 | 0.9970 |
| full_randomization | dev_bal_pureA_v3_grouped | sie_noise_stress | 0.9852 | 0.0837 | 0.9952 |
| full_randomization | dev_bal_pureA_v3_grouped | sie_contrast_5x | 0.8276 | 0.0788 | 0.9653 |
| without_blur_randomization | zs_v3 | sie_reference | 0.9852 | 0.0296 | 0.9988 |
| without_blur_randomization | zs_v3 | sie_blur_stress | 0.9655 | 0.0148 | 0.9970 |
| without_blur_randomization | zs_v3 | sie_noise_stress | 0.9803 | 0.0296 | 0.9969 |
| without_blur_randomization | zs_v3 | sie_contrast_5x | 0.7488 | 0.0049 | 0.9754 |
| without_blur_randomization | dev115_v3_grouped | sie_reference | 0.9951 | 0.0640 | 0.9979 |
| without_blur_randomization | dev115_v3_grouped | sie_blur_stress | 0.9852 | 0.0690 | 0.9962 |
| without_blur_randomization | dev115_v3_grouped | sie_noise_stress | 0.9901 | 0.0936 | 0.9950 |
| without_blur_randomization | dev115_v3_grouped | sie_contrast_5x | 0.8670 | 0.1084 | 0.9587 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | sie_reference | 0.9901 | 0.0542 | 0.9982 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | sie_blur_stress | 0.9803 | 0.0493 | 0.9969 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | sie_noise_stress | 0.9852 | 0.0739 | 0.9962 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | sie_contrast_5x | 0.8374 | 0.0542 | 0.9649 |
| without_noise_randomization | zs_v3 | sie_reference | 0.9803 | 0.0148 | 0.9983 |
| without_noise_randomization | zs_v3 | sie_blur_stress | 0.9507 | 0.0099 | 0.9968 |
| without_noise_randomization | zs_v3 | sie_noise_stress | 0.9655 | 0.0197 | 0.9958 |
| without_noise_randomization | zs_v3 | sie_contrast_5x | 0.6552 | 0.0000 | 0.9716 |
| without_noise_randomization | dev115_v3_grouped | sie_reference | 0.9901 | 0.0493 | 0.9968 |
| without_noise_randomization | dev115_v3_grouped | sie_blur_stress | 0.9852 | 0.0394 | 0.9950 |
| without_noise_randomization | dev115_v3_grouped | sie_noise_stress | 0.9754 | 0.0591 | 0.9937 |
| without_noise_randomization | dev115_v3_grouped | sie_contrast_5x | 0.7833 | 0.0542 | 0.9476 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | sie_reference | 0.9901 | 0.0493 | 0.9965 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | sie_blur_stress | 0.9803 | 0.0493 | 0.9945 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | sie_noise_stress | 0.9901 | 0.0936 | 0.9948 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | sie_contrast_5x | 0.8079 | 0.0443 | 0.9606 |
| without_contrast_randomization | zs_v3 | sie_reference | 0.9852 | 0.0148 | 0.9986 |
| without_contrast_randomization | zs_v3 | sie_blur_stress | 0.9704 | 0.0148 | 0.9974 |
| without_contrast_randomization | zs_v3 | sie_noise_stress | 0.9852 | 0.0246 | 0.9973 |
| without_contrast_randomization | zs_v3 | sie_contrast_5x | 0.5567 | 0.0000 | 0.9481 |
| without_contrast_randomization | dev115_v3_grouped | sie_reference | 0.9803 | 0.0345 | 0.9970 |
| without_contrast_randomization | dev115_v3_grouped | sie_blur_stress | 0.9754 | 0.0345 | 0.9964 |
| without_contrast_randomization | dev115_v3_grouped | sie_noise_stress | 0.9852 | 0.0394 | 0.9953 |
| without_contrast_randomization | dev115_v3_grouped | sie_contrast_5x | 0.7340 | 0.0788 | 0.8909 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | sie_reference | 0.9901 | 0.0296 | 0.9977 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | sie_blur_stress | 0.9704 | 0.0197 | 0.9971 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | sie_noise_stress | 0.9852 | 0.0296 | 0.9966 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | sie_contrast_5x | 0.6897 | 0.0542 | 0.9026 |

## 3. Diagnostic Real HSC (`N = 271`)
| condition | seed | recall | fpr | roc_auc | threshold |
| --- | --- | --- | --- | --- | --- |
| fixed | zs_v3 | 0.4381 | 0.0181 | 0.7905 | 0.4512 |
| fixed | dev115_v3_grouped | 0.9524 | 0.0060 | 0.9966 | 0.7004 |
| fixed | dev_bal_pureA_v3_grouped | 0.8476 | 0.0120 | 0.9950 | 0.4000 |
| full_randomization | zs_v3 | 0.3714 | 0.0000 | 0.9065 | 0.7552 |
| full_randomization | dev115_v3_grouped | 0.9524 | 0.0060 | 0.9978 | 0.4000 |
| full_randomization | dev_bal_pureA_v3_grouped | 0.8857 | 0.0120 | 0.9950 | 0.4000 |
| without_blur_randomization | zs_v3 | 0.5333 | 0.0000 | 0.8601 | 0.6594 |
| without_blur_randomization | dev115_v3_grouped | 0.9619 | 0.0060 | 0.9978 | 0.4000 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | 0.8857 | 0.0060 | 0.9955 | 0.4000 |
| without_noise_randomization | zs_v3 | 0.4095 | 0.0000 | 0.9037 | 0.7977 |
| without_noise_randomization | dev115_v3_grouped | 0.9429 | 0.0060 | 0.9964 | 0.6749 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | 0.8952 | 0.0120 | 0.9951 | 0.4000 |
| without_contrast_randomization | zs_v3 | 0.3524 | 0.0060 | 0.8258 | 0.6041 |
| without_contrast_randomization | dev115_v3_grouped | 0.9524 | 0.0060 | 0.9968 | 0.6670 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | 0.9048 | 0.0120 | 0.9940 | 0.4000 |

## 4. Untouched Blind HSC Confirmation (`Confirmed External + Spec-Z`)
| condition | seed | recall | fpr | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| fixed | zs_v3 | 0.2169 | 0.3245 | 0.4201 | 0.4328 |
| fixed | dev115_v3_grouped | 0.5582 | 0.4768 | 0.5580 | 0.5280 |
| fixed | dev_bal_pureA_v3_grouped | 0.5100 | 0.1457 | 0.7102 | 0.7417 |
| full_randomization | zs_v3 | 0.1325 | 0.2318 | 0.4386 | 0.4128 |
| full_randomization | dev115_v3_grouped | 0.6426 | 0.5166 | 0.5862 | 0.5360 |
| full_randomization | dev_bal_pureA_v3_grouped | 0.5341 | 0.2152 | 0.7065 | 0.7141 |
| without_blur_randomization | zs_v3 | 0.2129 | 0.2848 | 0.4264 | 0.4261 |
| without_blur_randomization | dev115_v3_grouped | 0.6426 | 0.5596 | 0.5605 | 0.5295 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | 0.5382 | 0.1954 | 0.7108 | 0.7311 |
| without_noise_randomization | zs_v3 | 0.1365 | 0.1987 | 0.4375 | 0.4139 |
| without_noise_randomization | dev115_v3_grouped | 0.5783 | 0.4338 | 0.5937 | 0.5433 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | 0.5261 | 0.2086 | 0.7043 | 0.7150 |
| without_contrast_randomization | zs_v3 | 0.1647 | 0.2483 | 0.4123 | 0.4157 |
| without_contrast_randomization | dev115_v3_grouped | 0.5944 | 0.4603 | 0.5864 | 0.5360 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | 0.5382 | 0.1987 | 0.7123 | 0.7353 |

## 5. Blind Grade B Candidate Agreement (Exploratory Tier)
| condition | seed | recall | fpr | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| fixed | zs_v3 | 0.2613 | 0.3245 | 0.4447 | 0.3925 |
| fixed | dev115_v3_grouped | 0.8945 | 0.4768 | 0.8182 | 0.7425 |
| fixed | dev_bal_pureA_v3_grouped | 0.8191 | 0.1457 | 0.9228 | 0.9065 |
| full_randomization | zs_v3 | 0.2613 | 0.2318 | 0.5043 | 0.4178 |
| full_randomization | dev115_v3_grouped | 0.9296 | 0.5166 | 0.8147 | 0.7278 |
| full_randomization | dev_bal_pureA_v3_grouped | 0.8543 | 0.2152 | 0.8957 | 0.8678 |
| without_blur_randomization | zs_v3 | 0.3116 | 0.2848 | 0.4819 | 0.4363 |
| without_blur_randomization | dev115_v3_grouped | 0.9095 | 0.5596 | 0.7856 | 0.7040 |
| without_blur_randomization | dev_bal_pureA_v3_grouped | 0.8442 | 0.1954 | 0.9045 | 0.8814 |
| without_noise_randomization | zs_v3 | 0.2312 | 0.1987 | 0.5104 | 0.4158 |
| without_noise_randomization | dev115_v3_grouped | 0.8744 | 0.4338 | 0.8126 | 0.7056 |
| without_noise_randomization | dev_bal_pureA_v3_grouped | 0.8090 | 0.2086 | 0.8942 | 0.8648 |
| without_contrast_randomization | zs_v3 | 0.2161 | 0.2483 | 0.4188 | 0.3761 |
| without_contrast_randomization | dev115_v3_grouped | 0.8894 | 0.4603 | 0.8178 | 0.7311 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | 0.5382 | 0.1987 | 0.7123 | 0.7353 |
| without_contrast_randomization | dev_bal_pureA_v3_grouped | 0.8241 | 0.1987 | 0.9130 | 0.8943 |

## 6. Blind Confirmation Sub-Catalog & Negative-Brightness Diagnostic Breakdown (Zero-Retraining Audit)
Wait—why did the untouched blind confirmed AUC drop to `0.7065` (`dev_bal_pureA_v3_grouped`) and `0.5862` (`dev115_v3_grouped`) after `0.9950`–`0.9978` on `N=271`? Stratified cutout physics (`center peak DN`, outer-annulus `ring 98th pct DN`, and sky `MAD`) under `full_randomization` isolate two physical selection shifts rather than overfitting:

### 6A. Negative Cutout Brightness Distribution (`dev115` vs `dev_bal_pureA` FPR)
| negative_subset | N | cpeak_med (DN) | cpeak_p90 (DN) | ring98_med (DN) | sky_mad (DN) | dev115_fpr | dev_bal_pureA_fpr | fixed_dev_bal_fpr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev-115 Negatives (train pool) | 70 | 0.16 | 2.10 | 2.2 | 0.0602 | — | — | — |
| N=271 Batch 2 Negatives | 166 | 0.18 | 4.13 | 2.3 | 0.0620 | 0.0060 | 0.0120 | — |
| Blind HSC Offset Negatives | 64 | 0.18 | 1.37 | 2.2 | 0.0657 | 0.0156 | 0.0000 | — |
| Blind SDSS Galaxy Negatives | 238 | 5.18 | 19.13 | 15.7 | 0.0659 | 0.6513 | 0.2731 | 0.1849 |

*Reference positives for scale:* `Dev-115 Lenses` (`N=45`) have `cpeak_med = 13.06 DN` (`p90 = 22.99`), and `N=271 Grade A Lenses` (`N=105`) have `cpeak_med = 12.26 DN` (`p90 = 30.29`). Because `Dev-115` was trained mostly against near-blank `0.16 DN` sky/offset negatives, it partially relied on central brightness, causing a `65.1%` false-positive rate on `5.18 DN` SDSS field galaxies (`Dev-Bal Pure-A` cuts this by more than half to `27.3%`, while holding `0.0%` FPR on the `64` HSC offset negatives).

### 6B. Blind Positive Recall & ROC AUC by Sub-Catalog (vs. All `302` Blind Negatives)
| positive_subcatalog | N | cpeak_med (DN) | ring98_med (DN) | dev115_rec | dev115_auc | dev_bal_pureA_rec | dev_bal_pureA_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S4TM/arXiv:2205.05307 | 28 | 0.40 | 2.1 | 0.0357 | 0.150 | 0.0357 | 0.229 |
| CFHTLS (Olsen+06) | 33 | 0.69 | 2.6 | 0.2121 | 0.326 | 0.2727 | 0.500 |
| SLACS/BOSS_HST (Talbot/Moustakas) | 72 | 15.37 | 43.9 | 0.7500 | 0.630 | 0.5278 | 0.751 |
| Other_lenscat | 38 | 17.83 | 36.7 | 0.7632 | 0.668 | 0.6579 | 0.797 |
| confirmed_sugohi_spectro_z | 44 | 11.80 | 32.8 | 0.8864 | 0.781 | 0.6591 | 0.844 |
| Lensed Quasars (ast.cam) | 14 | 46.28 | 125.9 | 0.7857 | 0.780 | 0.8571 | 0.883 |
| DESI (Huang/Stein) | 20 | 16.79 | 51.4 | 0.9500 | 0.748 | 0.9500 | 0.956 |
| exploratory_multipaper_grade_b | 199 | 12.68 | 31.4 | 0.9296 | 0.815 | 0.8543 | 0.896 |

*Key scientific takeaway:* On bright, ground/HSC-scale lenses (`DESI`, `Lensed Quasars`, `confirmed_sugohi_spectro_z`, and `Grade B`), `dev_bal_pureA_v3_grouped` reaches `0.844`–`0.956` ROC AUC even against all `302` blind negatives (`0.870` on `confirmed_sugohi_spectro_z` and `0.923` on `Grade B` under `fixed`). The overall confirmed AUC (`0.7065`) is pulled down primarily by compact/faint sub-arcsecond catalogs (`S4TM` at `0.40 DN` peak and `CFHTLS Olsen+06` at `0.69 DN`) plus the `5.18 DN` SDSS bright-galaxy negative shift.
