# Gate 3 — Research Evidence, Per-Class Evaluation & Proposed Future Work

All experimental metrics below are derived directly from the archived experiment files (`results/internal_test_model_comparison.json`, `results/INTERNAL_HELDOUT_resnet50_predictions.csv`, `results/INTERNAL_HELDOUT_efficientnet_b0_predictions.csv`, `results/training_dataset_audit.json`, `results/duplicate_audit_summary.json`, `train_config.json`, and `results/messidor1_status.json`).

---

## 1. Dataset Auditing, Exclusion & Split Protocol (VERIFIED)

- **Raw Sources:** APTOS 2019 (`3,662` matched images) + EyePACS 2015 (`35,126` matched images) = `38,788` total records.
- **Exact-Byte Deduplication & Quarantine Policy:** Quarantine contradictory labels and cross-source identical bytes; deduplicate agreeing within-source copies (`38,788` files SHA-256 hashed).
  - Exact duplicate groups found: `123` (`158` duplicate records)
  - Conflicting-label groups quarantined: `30` groups (`62` records, all in APTOS; `1.69%` of APTOS, well below the `10%` quarantine ceiling)
  - Agreeing within-source duplicates removed: `96` records (APTOS)
  - Cross-source identical overlaps: `0`
  - **Final Deduplicated Cohort:** `38,630` records (`3,504` APTOS + `35,126` EyePACS)
- **Splits:** Train `27,038` (70%) | Validation `5,796` (15%: `526` APTOS + `5,270` EyePACS) | Internal Held-Out Test `5,796` (15%: `526` APTOS + `5,270` EyePACS).
- **Patient Independence:** Verified on EyePACS (`true`); unverifiable on APTOS 2019 due to absence of subject IDs in the public release.

## 2. Reproducibility Configuration & Model Selection (VERIFIED)

- **Seed:** `42` | **Hardware:** `NVIDIA L4` | **Image Size:** `256×256` | **CLAHE:** `True` (`v11_colab_fastdecode_crop512_resizefirst_clahe2`)
- **Training Schedule:** `2` head-warmup epochs (`lr=1e-3`) + `10` full fine-tuning epochs (`lr=7e-5`, `weight_decay=1e-4`, `batch_size=32`, `consistency_weight=0.1`, `patience=3`).
- **Model Selection Criterion (`val_score` on validation split):**
  - **ResNet50 (Selected):** `0.657151` (best at fine-tune epoch 7)
  - **EfficientNet-B0 (Baseline):** `0.629918` (best at fine-tune epoch 8)

---

## 3. Overall Internal Held-Out Comparison (VERIFIED)

| Model | Internal Held-Out Cohort | N | 5-Grade Acc | Macro-F1 | QWK | Binary Acc | Binary F1 | Binary ROC-AUC | Sensitivity | Specificity | TN / FP / FN / TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **ResNet50 (Selected)** | APTOS 2019 | 526 | 82.13% | 0.6580 | 0.8887 | 98.10% | 0.9805 | 0.9944 | 98.44% | 97.78% | 264 / 6 / 4 / 252 |
| **EfficientNet-B0** | APTOS 2019 | 526 | 81.37% | 0.6467 | 0.8930 | 97.15% | 0.9706 | 0.9944 | 96.88% | 97.41% | 263 / 7 / 8 / 248 |
| **ResNet50 (Selected)** | EyePACS 2015 | 5,270 | 69.03% | 0.4707 | 0.5941 | 72.03% | 0.5713 | 0.7932 | 70.19% | 72.69% | 2814 / 1057 / 417 / 982 |
| **EfficientNet-B0** | EyePACS 2015 | 5,270 | 58.41% | 0.4175 | 0.5173 | 64.97% | 0.5193 | 0.7566 | 71.27% | 62.70% | 2427 / 1444 / 402 / 997 |

*Binary decision rule: `sigmoid(binary head) >= 0.50` (uncalibrated research baseline).*

---

## 4. Class-Specific (Per-Grade 0–4) Results (VERIFIED)

Computed directly from `results/INTERNAL_HELDOUT_resnet50_predictions.csv` and `results/INTERNAL_HELDOUT_efficientnet_b0_predictions.csv`:

### A. ResNet50 (Selected) — Per-Grade Breakdown

| Grade | APTOS Prec | APTOS Rec | APTOS F1 | APTOS N | EyePACS Prec | EyePACS Rec | EyePACS F1 | EyePACS N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: No DR | 0.9778 | 0.9778 | 0.9778 | 270 | 0.8486 | 0.8034 | 0.8254 | 3,871 |
| 1: Mild | 0.6750 | 0.5294 | 0.5934 | 51 | 0.1070 | 0.1572 | 0.1273 | 388 |
| 2: Moderate | 0.7852 | 0.7681 | 0.7766 | 138 | 0.4377 | 0.4711 | 0.4537 | 760 |
| 3: Severe | 0.3333 | 0.5769 | 0.4225 | 26 | 0.4122 | 0.4091 | 0.4106 | 132 |
| 4: Proliferative DR | 0.5556 | 0.4878 | 0.5195 | 41 | 0.6395 | 0.4622 | 0.5366 | 119 |
| **Macro Avg** | **0.6654** | **0.6680** | **0.6580** | **526** | **0.4890** | **0.4606** | **0.4707** | **5,270** |

### B. EfficientNet-B0 (Baseline) — Per-Grade Breakdown

| Grade | APTOS Prec | APTOS Rec | APTOS F1 | APTOS N | EyePACS Prec | EyePACS Rec | EyePACS F1 | EyePACS N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: No DR | 0.9634 | 0.9741 | 0.9687 | 270 | 0.8395 | 0.6714 | 0.7461 | 3,871 |
| 1: Mild | 0.5556 | 0.4902 | 0.5208 | 51 | 0.1001 | 0.3454 | 0.1553 | 388 |
| 2: Moderate | 0.7361 | 0.7681 | 0.7518 | 138 | 0.4077 | 0.3197 | 0.3584 | 760 |
| 3: Severe | 0.3846 | 0.3846 | 0.3846 | 26 | 0.4057 | 0.3258 | 0.3613 | 132 |
| 4: Proliferative DR | 0.6316 | 0.5854 | 0.6076 | 41 | 0.4403 | 0.4958 | 0.4664 | 119 |
| **Macro Avg** | **0.6542** | **0.6405** | **0.6467** | **526** | **0.4387** | **0.4316** | **0.4175** | **5,270** |

**Key Scientific Observation:** Grade 1 (`Mild` NPDR) exhibits the sharpest degradation under EyePACS domain shift (ResNet50 F1 `0.1273`, n=388), reflecting subtle microaneurysm presentation, severe class imbalance, and higher imaging heterogeneity in EyePACS 2015.

---

## 5. External Messidor-1 Evaluation Status (**PENDING**)

- `Messidor-1.zip` currently contains `492` PNG fundus images without official Messidor-1 severity annotation workbooks (`.xls`/`.xlsx`/`.csv`).
- In strict accordance with scientific integrity rules, these images were **not** scored as if ground-truth reference diagnoses existed.
- Authentic external ground-truth evaluation remains **`PENDING_OFFICIAL_MESSIDOR_1`** until authorized original Messidor-1 annotations are supplied and evaluated via `scripts/evaluate_messidor1.py`.

---

## 6. Proposed Ablation Studies & Novelty Hypotheses (PROPOSED — NOT YET EXECUTED)

> **Important:** The items below are proposed future research investigations and are **not** demonstrated experimental results of the current v1.0.0 baseline.

1. **CLAHE & Resolution Ablation (Proposed):** Compare `256×256` with/without LAB CLAHE against `384×384` and `512×512` inputs to test whether higher spatial resolution improves Grade 1 (`Mild` microaneurysm) recall on EyePACS.
2. **Ordinal / Focal Loss & Consistency Weight Ablation (Proposed):** Evaluate ordinal regression (CORAL/QWK-aware loss) and class-balanced focal loss vs standard cross-entropy + `consistency_weight=0.1` to address severe class imbalance on Grades 1 and 3.
3. **Post-Hoc Probability & Threshold Calibration (Proposed):** Apply temperature scaling and validation-set ROC operating-point selection targeting clinical screening sensitivity (`>= 90%`) before external Messidor-1 testing.
4. **Domain-Generalization & Source-Balanced Sampling (Proposed):** Investigate source-balanced mini-batches and color-jitter/illumination normalization to reduce the APTOS-to-EyePACS performance gap.
5. **Quantitative Explainability & Clinical IQA Validation (Proposed):** Benchmark Grad-CAM overlap against ophthalmologist lesion masks (e.g., IDRiD) and calibrate IQA heuristics against an expert-labeled retinal gradability dataset (e.g., EyeQ).
