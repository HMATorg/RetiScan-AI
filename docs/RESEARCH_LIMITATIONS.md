# Research Limitations & Scientific Qualifications — RetiScan-AI

RetiScan-AI is an academic Final Year Project research prototype. The following limitations are explicitly documented in the application interface, generated PDF reports, and research dashboard:

## 1. Pending External Validation (Messidor-1)
- Original Messidor-1 was strictly excluded from training, validation, and threshold selection (`external_messidor_in_training = False`).
- Per `results/messidor1_status.json`, authenticated Messidor-1 workbooks and images have not yet been verified (`status: PENDING_OFFICIAL_MESSIDOR_1`, `images_indexed: 0`, `matched: 0`).
- Consequently, external out-of-distribution clinical generalizability has **not** yet been established.

## 2. Dataset Domain Shift (APTOS 2019 vs EyePACS 2015)
- On the internal held-out test split, the selected ResNet50 model achieves strong performance on APTOS 2019 (n=526: QWK `0.8887`, Macro-F1 `0.6580`, Binary ROC-AUC `0.9944`), but substantially lower performance on EyePACS 2015 (n=5,270: QWK `0.5941`, Macro-F1 `0.4707`, Binary ROC-AUC `0.7932`).
- This gap reflects real-world variability in camera hardware, illumination, image artifacts, class imbalance, and grading noise across cohorts.

## 3. Uncalibrated Probabilities & Decision Thresholds
- The 5-grade softmax outputs and the binary DR sigmoid probability are raw, uncalibrated neural network scores.
- The binary screening threshold (`0.50`) is a fixed research baseline and has not been clinically calibrated (e.g., via temperature scaling or sensitivity/specificity optimization for a target screening population).

## 4. Uncalibrated Image Quality Assessment (IQA)
- Brightness, contrast, Laplacian sharpness, and foreground coverage checks are preliminary heuristics (`UNVALIDATED: informational only; no automatic rejection`).
- Passing these heuristics does **not** certify that a photograph is clinically gradable.

## 5. Unvalidated Explainability (Grad-CAM)
- Grad-CAM highlights spatial regions in the final convolutional layer (`encoder.layer4[-1]`) that contributed to the predicted class logit.
- It is a post-hoc model attention visualization and is **not** medically validated lesion localization for microaneurysms, hemorrhages, exudates, or neovascularization.

## 6. Subject-Level Independence on APTOS 2019
- Per `results/training_dataset_audit.json`, patient-level independence is verified for EyePACS 2015 (`true`), but is unverifiable for APTOS 2019 because public APTOS releases do not include patient subject identifiers.
- Exact-byte deduplication and label-conflict quarantining (`62` quarantined records, `96` agreeing duplicates removed) were applied to mitigate leakage.

## 7. Non-Clinical Regulatory Status
- RetiScan-AI is **not** a medical device and has no clinical or regulatory clearance. It must not be used for patient diagnosis, triage, or treatment decisions.
