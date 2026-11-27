# Implementation Log — RetiScan-AI

## Phase 0 — Artifact Audit
- Audited workspace `d:\RetiScan_AI_v11_FYP_Artifacts`. Confirmed all archive contents (`deploy/`, `models/`, `results/`, `logs/`, `train_config.json`) were present and preserved unmodified.
- Verified SHA-256 equality between `deploy/best_model.pt` and `models/resnet50_best.pt` (`8b017dfc95f8d8a9...`, 94.4 MB).
- Verified `models/efficientnet_b0_best.pt` (`a62155565afcc1c4...`, 16.4 MB).
- Confirmed both checkpoints load with `weights_only=True`, use `preprocess_version = v11_colab_fastdecode_crop512_resizefirst_clahe2`, `image_size = 256`, `use_clahe = True`, `training_sources = ['aptos', 'eyepacs']`, and `external_messidor_in_training = False`.
- Audited all evaluation JSON/CSV artifacts including `internal_test_model_comparison.json`, `research_completion_status.json`, `messidor1_status.json`, `training_dataset_audit.json`, `duplicate_audit_summary.json`, `iqa_research_profiles.csv`, and model training histories.

## Phase 1 — Reproducible Environment & Project Structure
- Created isolated Python 3.13 virtual environment at `.venv/`.
- Installed required packages (`torch`, `torchvision`, `numpy`, `pandas`, `Pillow`, `opencv-python-headless`, `scikit-learn`, `matplotlib`, `streamlit`, `reportlab`, `grad-cam`, `pytest`, `pypdf`) exclusively inside `.venv/`.
- Froze exact environment lock to `requirements.txt`.
- Organized modular package under `src/retiscan/` with root Streamlit entry point `app.py`.

## Phase 2 — Model Integration & Preprocessing Parity
- Implemented `src/retiscan/model_def.py` matching `deploy/model_def.py` (`RetinaNet`, `GradeHeadView`).
- Implemented `src/retiscan/preprocess.py` preserving exact `v11_colab_fastdecode_crop512_resizefirst_clahe2` decoding, retinal cropping, letterboxing, LAB CLAHE, and ImageNet normalization.
- Implemented `src/retiscan/inference.py` (`RetiScanEngine`) with `weights_only=True`, strict `preprocess_version` validation, and graceful `CheckpointError` handling.
- Verified bit-for-bit preprocessing array parity and numerical prediction parity (`atol=1e-6`) against original `deploy/inference.py` and `deploy/preprocess.py`.

## Phase 3 — Core Application Workflows
- Implemented `src/retiscan/security.py` with upload size limit (12 MB), pixel limit (20 MP), decompression-bomb protection, format/extension verification, filename sanitization, and opt-in anonymous `LocalHistoryStore`.
- Implemented `src/retiscan/quality.py` preserving exact uncalibrated heuristic thresholds from `deploy/quality.py` with structured descriptions and non-clinical warnings.
- Implemented `src/retiscan/explainability.py` (`GradCAMExplainer`) executing live Grad-CAM on `encoder.layer4[-1]` for the uploaded image and predicted class.
- Implemented `src/retiscan/reporting.py` generating multi-section academic ReportLab PDFs with original/preprocessed/Grad-CAM panels, predictions, IQA metrics, provenance, UTC timestamp, and prominent medical disclaimers.

## Phase 4 — Research Dashboard & UI
- Implemented `src/retiscan/research_data.py` loading only verified archived JSON/CSV/PNG artifacts.
- Built modular Streamlit UI (`src/retiscan/ui/styles.py`, `overview.py`, `analysis.py`, `research_dashboard.py`) and root `app.py` with `@st.cache_resource` single-load model caching and explicit Messidor-1 `PENDING` status.

## Phase 5 — Quality Assurance
- Authored 13 automated tests across `tests/test_inference_and_parity.py`, `tests/test_features_and_security.py`, and `tests/test_streamlit_app.py`.
- Executed `pytest -v`: **13 passed, 0 failed in 50.15s**.
- Executed live end-to-end smoke check and headless Streamlit server health verification (`/_stcore/health` returned HTTP `200 ok`).

## Phase 6 — Documentation & Handoff
- Produced `README.md`, `docs/ARTIFACT_AUDIT.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/REQUIREMENTS_TRACEABILITY.md`, `docs/TEST_REPORT.md`, `docs/RESEARCH_LIMITATIONS.md`, `docs/USER_GUIDE.md`, `docs/IMPLEMENTATION_LOG.md`, and `docs/HANDOFF.md`.
