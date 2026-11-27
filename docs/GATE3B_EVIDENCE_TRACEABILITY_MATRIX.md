# Gate 3B — Evidence Traceability Matrix (Thesis <-> Verified Artifacts)

This matrix maps every empirical claim, architectural specification, test outcome, and figure integrated into `docs/academic_submission/RetiScan_AI_FYP_Final_Thesis_Review.docx` and `RetiScan_AI_FYP_Final_Thesis_Review.pdf` directly to its authoritative verified source artifact.

| Thesis Section | Integrated Claim / Evidence | Authoritative Source Artifact | Status |
| --- | --- | --- | :---: |
| Front Matter (Table P.2) | Version 2.0 Gate 1–3B integration entry | `docs/IMPLEMENTATION_LOG.md`, `docs/RELEASE_NOTES.md` | **VERIFIED** |
| Front Matter (Certs) | Certificate of Approval, Declaration, Plagiarism Certificate | Preserved untouched from `D:\FYP-1-Doc\RetiScan_AI_FYP_Complete_Documentation_Draft.docx` | **REQUIRES SUPERVISOR APPROVAL** |
| Abstract | 38,630 cohort; ResNet50 (`0.6572`) vs EfficientNet-B0 (`0.6299`); APTOS/EyePACS metrics; 20/20 QA; Messidor-1 PENDING | `results/internal_test_model_comparison.json`, `results/research_completion_status.json`, `docs/FINAL_TEST_REPORT.md` | **VERIFIED** |
| Chapter 4 (4.3.3.5) | Actual implemented package layout (`app.py`, `src/retiscan/`, `scripts/`, `tests/`) | `docs/SYSTEM_ARCHITECTURE.md`, `app.py`, `src/retiscan/` | **VERIFIED** |
| Chapter 4 (Table 4.3) | Exact pinned Python 3.13.12, PyTorch 2.15.0+cpu, Streamlit 1.67.0, OpenCV 5.1.0, ReportLab 5.1.0, grad-cam 1.5.7 | `docs/FINAL_SOURCE_INTEGRITY_AUDIT.md`, `requirements.txt` | **VERIFIED** |
| Chapter 6 (Table T[19]) | Test cases TC-01..TC-15 outcomes | `docs/FINAL_TEST_REPORT.md`, `docs/SECURITY_AND_PRIVACY_TEST_REPORT.md`, `docs/MODEL_PARITY_EVIDENCE.md` | **VERIFIED** (TC-14 PENDING) |
| Chapter 6 (Table T[21]) | Dataset audit counts (38,788 -> 38,630; 62 quarantined; 96 deduplicated; 0 cross-source) | `results/training_dataset_audit.json`, `results/duplicate_audit_summary.json` | **VERIFIED** |
| Chapter 6 (Table T[22] + 6.7.3) | Overall, binary, and per-grade (0–4) F1 metrics for ResNet50 & EfficientNet-B0 on APTOS & EyePACS | `results/internal_test_model_comparison.json`, `results/INTERNAL_HELDOUT_*_predictions.csv`, `docs/RESEARCH_EVIDENCE_AND_ABLATIONS.md` | **VERIFIED** |
| Chapter 6 (Figures 6.1–6.2) | ResNet50 APTOS (n=526) & EyePACS (n=5,270) confusion matrices | `results/INTERNAL_HELDOUT_resnet50_aptos_confusion.png`, `results/INTERNAL_HELDOUT_resnet50_eyepacs_confusion.png` | **VERIFIED** |
| Chapter 6 (Ablations) | CLAHE, resolution, ordinal loss, calibration, and single-source ablations | Explicitly labeled `PROPOSED (Not Executed)` in `docs/RESEARCH_EVIDENCE_AND_ABLATIONS.md` | **PENDING** |
| Chapter 7 (7.6–7.9) | Limitations: Messidor-1 PENDING (492 PNGs without annotations), uncalibrated outputs/IQA, unvalidated Grad-CAM localization | `results/messidor1_status.json`, `docs/RESEARCH_LIMITATIONS.md`, `docs/RESEARCH_INTEGRITY_REVIEW.md` | **VERIFIED DISCLOSURE** |
| Appendix C | Full reproduction record (checkpoint SHA-256 `8b017dfc...`, release ZIP SHA-256 `a8fc367a...`, fresh-dir 20/20 pytest + HTTP 200) | `docs/RELEASE_REPRODUCIBILITY_REPORT.md`, `docs/FINAL_SOURCE_INTEGRITY_AUDIT.md` | **VERIFIED** |
| Appendix D (Figures D.1–D.6) | Six authentic desktop (1280×900) and mobile (390×844) browser acceptance screenshots | `docs/screenshots/01_*.png` .. `08_*.png`, `docs/UI_ACCEPTANCE_REPORT.md` | **VERIFIED** |
| Appendix E (Table T[24]) | Experiment Evidence Register (`VERIFIED` vs `PENDING` status per artifact) | `results/`, `docs/FINAL_SUBMISSION_CHECKLIST.md` | **VERIFIED** |
| Appendix F | Supervisor review and milestone sign-off | Preserved untouched for official supervisor signature | **REQUIRES SUPERVISOR APPROVAL** |
