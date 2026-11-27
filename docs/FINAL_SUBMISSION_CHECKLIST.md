# Gate 3 — Final Academic Submission Checklist

This checklist distinguishes **VERIFIED** deliverables from **PENDING** external/university dependencies and items that **REQUIRE SUPERVISOR APPROVAL**.

---

## A. VERIFIED (Completed with Execution Evidence)

- [x] **Application Baseline Frozen (v1.0.0):** ResNet50 (`deploy/best_model.pt`) preserved without retraining or threshold changes.
- [x] **Independent Release Reproducibility (`docs/RELEASE_REPRODUCIBILITY_REPORT.md`):** `RetiScan_AI_FYP_Release.zip` (`196,426,336` bytes, SHA-256 `a8fc367ac8e0e6b8143c019df2068b98aeb3a054340080947ba916f633d014ff`) extracted into a fresh directory, installed via `pip install -r requirements.txt` into a fresh Python 3.13 `.venv`, passed `scripts/preflight_check.py`, passed `20/20` pytest tests, and passed live Streamlit `/_stcore/health` (`HTTP 200 ok`).
- [x] **Exact Model Parity (`docs/MODEL_PARITY_EVIDENCE.md`):** `0.00e+00` maximum difference across 5 real fundus images between `deploy/inference.py` and `src/retiscan/inference.py`.
- [x] **Real Browser Acceptance Testing (`docs/UI_ACCEPTANCE_REPORT.md`):** Full desktop (`1280×900`) and mobile (`390×844`) workflow verified with `0` console errors and `8` authentic screenshots archived in `docs/screenshots/`.
- [x] **Security & Privacy Hardening (`docs/SECURITY_AND_PRIVACY_TEST_REPORT.md`):** Adversarial uploads rejected (25 MP bomb, corrupted JPEG, disguised GIF, `> 12 MB`, path traversal), `weights_only=True`, `enableCORS = true`, zero default retention, zero local-path leaks in PDF.
- [x] **Authentic Research Evidence & Class-Specific Metrics (`docs/RESEARCH_EVIDENCE_AND_ABLATIONS.md`):** APTOS & EyePACS overall, binary, and per-grade (0–4) metrics documented directly from archived CSV/JSON files, with proposed ablations clearly separated.
- [x] **System Architecture, Traceability, Limitations, User Guide & 5-Minute Supervisor Demo Plan:** Complete in `docs/SYSTEM_ARCHITECTURE.md`, `docs/REQUIREMENTS_TRACEABILITY.md`, `docs/RESEARCH_LIMITATIONS.md`, `docs/USER_GUIDE.md`, `docs/EXTERNAL_TESTING_GUIDE.md`, `docs/SUPERVISOR_DEMO_GUIDE.md`, and `docs/RELEASE_NOTES.md`.

---

## B. PENDING (Awaiting External / University Inputs)

- [ ] **University FYP Handbook, Formatting Guidelines & Existing RetiScan-AI Thesis Draft:** Not yet supplied in `d:\RetiScan_AI_v11_FYP_Artifacts`. Ready for immediate seven-chapter integration and PDF review export once placed in the workspace.
- [ ] **Official Messidor-1 Ground-Truth External Evaluation (`PENDING_OFFICIAL_MESSIDOR_1`):** `Messidor-1.zip` contains 492 PNG images without official severity annotation workbooks. Locked offline runner (`scripts/evaluate_messidor1.py`) is verified and ready once authorized annotations are supplied.
- [ ] **Proposed Ablation Studies & Clinical IQA / Probability Calibration:** Documented separately as future research work (`docs/RESEARCH_EVIDENCE_AND_ABLATIONS.md`).

---

## C. REQUIRES SUPERVISOR APPROVAL

- [ ] **Academic Thesis Sign-Off & Supervisor Signature:** Cannot be generated or fabricated; requires official supervisor review of the updated seven-chapter thesis draft.
- [ ] **Plagiarism / Similarity Certificate (e.g., Turnitin):** Must be issued through the university's official submission portal after final thesis compilation.
- [ ] **Live 5-Minute Supervisor Demonstration & Viva Sign-Off:** Ready to execute using `run_app.bat` and `docs/SUPERVISOR_DEMO_GUIDE.md`.
- [ ] **Any Public Deployment or Remote Git Push:** Explicitly withheld pending supervisor/user authorization.
