# Step 11 Summary: Multi-Channel Physics, SIE+Shear Sim & Expanded Real HSC

## Locked Real-HSC Evaluation (N=271: 105 Grade A Lenses + 166 Batch 2 Negatives)

| Model | Operating Point | Recall | FPR | ROC AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| S9 Fixed | `frozen` | **0.038** | 0.018 | **0.092** | 0.266 |
| S9 Full Rand | `frozen` | **0.063** | 0.092 | **0.123** | 0.287 |
| S10 Dev-115 (1-Seed Avg) | `frozen` | **0.597** | 0.028 | **0.954** | 0.929 |
| S10 Dev-115 Ens | `frozen` | **0.514** | 0.006 | **0.971** | 0.954 |
| S11 ZS Scratch | `oof_fpr025` | **0.381** | 0.006 | **0.834** | 0.832 |
| S11 ZS Pretrained | `oof_fpr025` | **0.514** | 0.000 | **0.873** | 0.882 |
| S11 Dev-115 5F+TTA | `oof_fpr025` | **0.971** | 0.000 | **0.997** | 0.996 |
| S11 Dev-115 5F+TTA (@5%) | `oof_fpr050` | **0.981** | 0.060 | **0.997** | 0.996 |
| S11 Dev-Exp 5F+TTA | `oof_fpr025` | **0.638** | 0.006 | **0.987** | 0.981 |
| S11 Dev-Exp 5F+TTA (@5%) | `oof_fpr050` | **0.705** | 0.006 | **0.987** | 0.981 |

## Controlled Physics & Stress Benchmarks (`oof_fpr025`)

| Model | Variant | Recall | FPR | ROC AUC |
| :--- | :--- | :---: | :---: | :---: |
| S11 ZS Scratch | `s6_reference` | 1.000 | 0.111 | 0.984 |
| S11 ZS Scratch | `s6_contrast_high` | 0.993 | 0.085 | 0.978 |
| S11 ZS Scratch | `s6_noise_stress` | 0.993 | 0.104 | 0.976 |
| S11 ZS Scratch | `sie_reference` | 0.616 | 0.030 | 0.908 |
| S11 ZS Scratch | `sie_contrast_5x` | 0.374 | 0.005 | 0.860 |
| S11 ZS Scratch | `sie_noise_stress` | 0.537 | 0.025 | 0.889 |
| S11 ZS Pretrained | `s6_reference` | 1.000 | 0.041 | 0.999 |
| S11 ZS Pretrained | `s6_contrast_high` | 0.996 | 0.037 | 0.995 |
| S11 ZS Pretrained | `s6_noise_stress` | 0.993 | 0.048 | 0.997 |
| S11 ZS Pretrained | `sie_reference` | 0.680 | 0.020 | 0.934 |
| S11 ZS Pretrained | `sie_contrast_5x` | 0.433 | 0.005 | 0.869 |
| S11 ZS Pretrained | `sie_noise_stress` | 0.631 | 0.025 | 0.898 |
| S11 Dev-115 5F+TTA | `s6_reference` | 1.000 | 0.163 | 0.996 |
| S11 Dev-115 5F+TTA | `s6_contrast_high` | 1.000 | 0.159 | 0.993 |
| S11 Dev-115 5F+TTA | `s6_noise_stress` | 0.993 | 0.126 | 0.990 |
| S11 Dev-115 5F+TTA | `sie_reference` | 0.852 | 0.158 | 0.920 |
| S11 Dev-115 5F+TTA | `sie_contrast_5x` | 0.783 | 0.335 | 0.819 |
| S11 Dev-115 5F+TTA | `sie_noise_stress` | 0.764 | 0.138 | 0.883 |
| S11 Dev-Exp 5F+TTA | `s6_reference` | 0.874 | 0.026 | 0.991 |
| S11 Dev-Exp 5F+TTA | `s6_contrast_high` | 0.911 | 0.030 | 0.989 |
| S11 Dev-Exp 5F+TTA | `s6_noise_stress` | 0.811 | 0.015 | 0.983 |
| S11 Dev-Exp 5F+TTA | `sie_reference` | 0.576 | 0.015 | 0.911 |
| S11 Dev-Exp 5F+TTA | `sie_contrast_5x` | 0.389 | 0.010 | 0.834 |
| S11 Dev-Exp 5F+TTA | `sie_noise_stress` | 0.527 | 0.015 | 0.871 |
