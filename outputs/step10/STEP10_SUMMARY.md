# Step 10 Summary: Sim-to-Real Normalization, Simulator Calibration, and Domain Adaptation

## Real-HSC Test Performance (N=271 Locked Cutouts: 105 Grade A Lenses + 166 Batch 2 Negatives)

| Pipeline | Condition | Recall | FPR | ROC AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Step 10 (Dev-115) | `dev115_adapted` | 0.597 | 0.028 | **0.954** | 0.929 |
| Step 10 (Zero-Shot) | `fixed` | 0.194 | 0.042 | **0.543** | 0.555 |
| Step 10 (Zero-Shot) | `full_randomization` | 0.213 | 0.006 | **0.425** | 0.542 |
| Step 9 (Baseline) | `fixed` | 0.038 | 0.018 | **0.092** | 0.266 |
| Step 9 (Baseline) | `full_randomization` | 0.063 | 0.092 | **0.123** | 0.287 |
| Step 9 (Baseline) | `without_noise_randomization` | 0.092 | 0.311 | **0.153** | 0.291 |

## Step 6 Controlled Stress Regimes (`contrast_high = 2.0x`, `noise_stress`)

| Pipeline | Condition | Variant | Recall | FPR | ROC AUC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Step 10 (Dev-115) | `dev115_adapted` | `contrast_high` | 0.998 | 0.036 | 0.998 |
| Step 10 (Dev-115) | `dev115_adapted` | `noise_stress` | 0.989 | 0.017 | 0.994 |
| Step 10 (Dev-115) | `dev115_adapted` | `reference` | 1.000 | 0.038 | 0.998 |
| Step 10 (Zero-Shot) | `fixed` | `contrast_high` | 0.988 | 0.001 | 1.000 |
| Step 10 (Zero-Shot) | `fixed` | `noise_stress` | 0.948 | 0.009 | 0.998 |
| Step 10 (Zero-Shot) | `fixed` | `reference` | 0.970 | 0.007 | 1.000 |
| Step 10 (Zero-Shot) | `full_randomization` | `contrast_high` | 0.998 | 0.009 | 1.000 |
| Step 10 (Zero-Shot) | `full_randomization` | `noise_stress` | 0.990 | 0.014 | 0.998 |
| Step 10 (Zero-Shot) | `full_randomization` | `reference` | 0.999 | 0.021 | 1.000 |
| Step 9 (Baseline) | `fixed` | `reference` | 0.993 | 0.000 | 1.000 |
| Step 9 (Baseline) | `fixed` | `noise_stress` | 0.989 | 0.000 | 1.000 |
| Step 9 (Baseline) | `fixed` | `contrast_high` | 0.000 | 0.000 | 0.960 |
| Step 9 (Baseline) | `full_randomization` | `reference` | 1.000 | 0.002 | 1.000 |
| Step 9 (Baseline) | `full_randomization` | `noise_stress` | 0.999 | 0.004 | 1.000 |
| Step 9 (Baseline) | `full_randomization` | `contrast_high` | 0.988 | 0.000 | 1.000 |
