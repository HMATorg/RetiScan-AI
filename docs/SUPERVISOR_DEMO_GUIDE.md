# Supervisor Five-Minute Technical Demonstration Guide — RetiScan-AI

## Pre-Demo Preparation (30 seconds before demo)

1. Confirm environment & tests pass: `.\run_tests.bat` (20/20 passed).
2. Launch the application: `.\run_app.bat` (opens `http://localhost:8501`).
3. Keep one sample retinal fundus image ready (e.g., an image extracted from `Messidor-1.zip`, explicitly noting it is an unlabeled demonstration photograph, not a clinical patient record).

---

## 5-Minute Live Demonstration Script

### Minute 0:00 – 0:45 | Architecture, Safety & Model Provenance
- Point out the persistent red **Clinical & Research Notice** banner and sidebar **Active Model** (`resnet50`, `best_model.pt`, `256×256 CLAHE`, `Messidor-1: PENDING`).
- Briefly open **Project Overview** to highlight the dual-head ResNet50 selection (`val_score = 0.6572` vs EfficientNet-B0 `0.6299`), zero-cloud local privacy posture, and deduplicated 38,630-image APTOS + EyePACS training cohort.

### Minute 0:45 – 2:00 | Live Retinal Image Upload, Preprocessing Parity & Inference
- Switch to **Retinal Image Analysis** and upload the retinal fundus image.
- Highlight:
  1. **IQA Heuristic Banner** — expand **View Detailed IQA Heuristic Measurements** and emphasize these are uncalibrated research heuristics (never automatic clinical rejection).
  2. **Original vs Exact Preprocessed Input (`256×256` LAB CLAHE)** — explain bit-for-bit parity (`0.00e+00` diff) with training preprocessing `v11_colab_fastdecode_crop512_resizefirst_clahe2`.
  3. **5-Grade Classification + Independent Binary DR Head** — show Grade 0–4 probabilities summing to 100%, uncalibrated softmax confidence, and separate binary `P(DR)` compared against the `0.50` research threshold.

### Minute 2:00 – 3:00 | Explainable AI (Grad-CAM) & Academic PDF Report
- Click **Generate Grad-CAM Attribution Overlay** to compute live attribution over ResNet50 `encoder.layer4[-1]`. Emphasize that Grad-CAM visualizes model spatial attention and is *not* medically validated lesion localization.
- Click **Download Academic Screening Report (PDF)** and open the downloaded PDF to show the embedded original/preprocessed/Grad-CAM images, probability table, IQA metrics, UTC timestamp, model provenance, and prominent disclaimers.

### Minute 3:00 – 4:15 | Authentic Research Dashboard & Domain Shift
- Switch to **Research Results & Audit**.
- Walk through the authentic **ResNet50 vs EfficientNet-B0** comparison table and chart, specifically explaining the **APTOS 2019 vs EyePACS 2015 domain gap** (ResNet50 QWK `0.8887` / AUROC `0.9944` on APTOS vs QWK `0.5941` / AUROC `0.7932` on EyePACS).
- Show the **Internal Held-Out Confusion Matrices**, **Training History Learning Curves**, and **Deduplication & Quarantine Audit** (62 label conflicts quarantined, 0 cross-source overlaps).

### Minute 4:15 – 5:00 | Honest Limitations & Remaining Research Work
- Point to the explicit `PENDING_OFFICIAL_MESSIDOR_1` warning banner and explain that while `Messidor-1.zip` supplies 492 PNG images, official Messidor-1 Excel annotation workbooks are required before authentic external validation can be claimed (and `scripts/evaluate_messidor1.py` is already ready for locked offline execution).
- Summarize remaining research requirements: external Messidor-1 annotation verification, probability/threshold calibration, clinical IQA benchmarking, and ablation studies.

---

## University FYP Report Alignment Note

> **Flagged Dependency:** The university's specific seven-chapter FYP thesis template / formatting guidelines were not present in the local workspace. All technical documentation (`docs/ARTIFACT_AUDIT.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/REQUIREMENTS_TRACEABILITY.md`, `docs/MODEL_PARITY_EVIDENCE.md`, `docs/FINAL_TEST_REPORT.md`, `docs/SECURITY_AND_PRIVACY_TEST_REPORT.md`, `docs/RESEARCH_LIMITATIONS.md`) is structured so each artifact maps directly to standard FYP chapters (Introduction, Literature/Design, System Architecture, Implementation, Evaluation & Testing, Research Limitations, and Conclusion/Future Work) without guessing university-specific formatting rules.
