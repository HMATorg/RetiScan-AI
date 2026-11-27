# Requirements Traceability Matrix — RetiScan-AI

| # | Acceptance Criterion | Implementation Module(s) | Verification Test / Evidence | Status |
| --- | --- | --- | --- | --- |
| 1 | Actual ResNet50 checkpoint loads successfully | `src/retiscan/inference.py`, `deploy/best_model.pt` | `test_checkpoint_loads_with_resnet50_provenance` (PASSED) | Verified |
| 2 | Valid retinal image produces real 5-grade prediction | `src/retiscan/inference.py`, `src/retiscan/ui/analysis.py` | `test_real_inference_outputs_valid_probabilities` (PASSED; Grade 0, conf `0.981327`) | Verified |
| 3 | Five class probabilities sum to approximately 1.0 | `src/retiscan/inference.py` | `test_real_inference_outputs_valid_probabilities` (`1.00000005`, tol `1e-5`, PASSED) | Verified |
| 4 | Separate binary DR score and decision threshold (`0.50`) shown correctly | `src/retiscan/inference.py`, `src/retiscan/ui/analysis.py`, `src/retiscan/reporting.py` | `test_real_inference_outputs_valid_probabilities` (`P(DR)=0.028962`, `thresh=0.5`, PASSED) | Verified |
| 5 | Training/application preprocessing parity passes | `src/retiscan/preprocess.py` | `test_preprocessing_parity_with_deploy_preprocess` & `test_numerical_parity_with_original_deploy_predictor` (bit-identical RGB array, `atol=1e-7` tensor, `atol=1e-6` probs, PASSED) | Verified |
| 6 | Image-quality warnings are functional and appropriately qualified | `src/retiscan/quality.py`, `src/retiscan/ui/analysis.py` | `test_iqa_heuristics_detect_dark_and_low_contrast_images` (PASSED) | Verified |
| 7 | Grad-CAM runs against trained ResNet50 network | `src/retiscan/explainability.py`, `src/retiscan/ui/analysis.py` | `test_gradcam_runs_on_real_resnet50` (`encoder.layer4[-1]`, `256x256`, finite heatmap, PASSED) | Verified |
| 8 | Valid PDF report is generated and opens | `src/retiscan/reporting.py` | `test_pdf_report_generation_and_content` (`%PDF-1.4`, `738,897` bytes, parsed via `pypdf`, PASSED) | Verified |
| 9 | Research dashboard uses authentic saved metrics | `src/retiscan/research_data.py`, `src/retiscan/ui/research_dashboard.py` | `test_authentic_research_artifacts_and_messidor_pending` & `test_streamlit_app_boots_and_renders_all_pages` (PASSED) | Verified |
| 10 | Invalid and oversized images are rejected safely | `src/retiscan/security.py`, `src/retiscan/ui/analysis.py` | `test_security_rejects_invalid_and_oversized_uploads` (empty, oversized, bad ext, malformed, tiny — PASSED) | Verified |
| 11 | Streamlit application starts and complete workflow works | `app.py`, `src/retiscan/ui/`, `.streamlit/config.toml` | `test_streamlit_app_boots_and_renders_all_pages` (PASSED) + live multi-viewport browser QA (`1920×1080`, `1366×768`, `768×1024`, `390×844` sidebar closed & open; `0` console errors; `198.3 ms` CPU latency) | Verified |
| 12 | Messidor-1 remains dynamically tracked & honest | `src/retiscan/runtime_status.py`, `docs/MESSIDOR_EVIDENCE_REPORT.md` | Dynamic state machine (`NOT_CONFIGURED`, `IMAGES_ONLY`, `LABELS_VERIFIED`, `EVALUATION_COMPLETE`, `VALIDATION_FAILED`); displays `Messidor-1 — Images Available; Ground Truth Missing` for current unlabeled `Messidor-1.zip` | Verified |
| 13 | Automated tests execute and actual outcomes documented | `tests/`, `docs/FINAL_UI_VERIFICATION.md` | `pytest -v` — **30 passed, 0 failed, 0 skipped** in `11.75s` | Verified |
| 14 | No model retraining or fabricated medical outcomes | `deploy/best_model.pt`, `models/`, `results/` | Original checkpoints & results preserved untouched; verified via SHA-256 & parity tests | Verified |
