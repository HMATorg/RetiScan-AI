# Engineering Handoff — RetiScan-AI FYP Application

## 1. Delivery Status

RetiScan-AI has been implemented, integrated with the real pretrained ResNet50 checkpoint (`deploy/best_model.pt`), verified via automated tests and live server startup, and documented as a complete Final Year Project research prototype.

- **Original Artifacts Preserved:** `deploy/`, `models/`, `results/`, `logs/`, `train_config.json` were not modified.
- **Model Retraining:** None. Uses the exact pretrained weights and canonical `v11_colab_fastdecode_crop512_resizefirst_clahe2` preprocessing.
- **Automated Verification:** `13 / 13` pytest tests PASSED; live Streamlit server health check returned `200 ok`.

## 2. Exact Commands

### Install Dependencies (from scratch)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

### Launch Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## 3. Key Deliverables

- **Application:** `app.py`, `src/retiscan/`
- **Tests:** `tests/conftest.py`, `tests/test_inference_and_parity.py`, `tests/test_features_and_security.py`, `tests/test_streamlit_app.py`
- **Environment:** `.venv/`, `requirements.txt`
- **Documentation:** `README.md`, `docs/ARTIFACT_AUDIT.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/REQUIREMENTS_TRACEABILITY.md`, `docs/TEST_REPORT.md`, `docs/RESEARCH_LIMITATIONS.md`, `docs/USER_GUIDE.md`, `docs/IMPLEMENTATION_LOG.md`, `docs/HANDOFF.md`

## 4. Remaining Research Work (Out of Scope for Prototype Integration)

1. **External Validation on Original Messidor-1:** Remains `PENDING_OFFICIAL_MESSIDOR_1` until authorized original Messidor-1 images and Excel annotations are supplied and evaluated offline.
2. **Probability & Threshold Calibration:** Temperature scaling and clinically motivated sensitivity/specificity threshold calibration are required prior to any clinical research study.
3. **IQA Benchmark Calibration:** Heuristic thresholds should be evaluated against a labeled clinical gradability dataset before enabling automatic rejection.
4. **Lesion Localization Validation:** Grad-CAM overlays should be quantitatively compared against ophthalmologist lesion annotations (e.g., IDRiD) if localization claims are desired in future work.
