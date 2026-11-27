# Test Report — RetiScan-AI

## 1. Test Environment

- **OS:** Windows (`win32`)
- **Python:** `3.13.12` (isolated virtual environment `.venv`)
- **PyTorch:** `2.15.0` (CPU) | **TorchVision:** `0.29.2`
- **Streamlit:** `1.67.0` | **OpenCV:** `5.1.0.95` | **grad-cam:** `1.5.7` | **ReportLab:** `5.1.0`
- **Test Runner:** `pytest 9.2.0`

## 2. Automated Pytest Suite Results

Command executed:
```powershell
.\.venv\Scripts\pytest.exe -v --tb=short
```

**Outcome: 15 passed, 0 failed in 8.06s.** (Pre-flight check `scripts/preflight_check.py`: `[PASS] System is ready for external testing.`)

| Test Case | Module | Result |
| --- | --- | --- |
| `test_messidor1_external_eval_pipeline_on_isolated_mock_dir` | `tests/test_external_eval.py` | PASSED |
| `test_messidor1_indexer_rejects_missing_dir` | `tests/test_external_eval.py` | PASSED |
| `test_iqa_heuristics_detect_dark_and_low_contrast_images` | `tests/test_features_and_security.py` | PASSED |
| `test_gradcam_runs_on_real_resnet50` | `tests/test_features_and_security.py` | PASSED |
| `test_pdf_report_generation_and_content` | `tests/test_features_and_security.py` | PASSED |
| `test_security_rejects_invalid_and_oversized_uploads` | `tests/test_features_and_security.py` | PASSED |
| `test_local_history_store_opt_in_and_deletion` | `tests/test_features_and_security.py` | PASSED |
| `test_authentic_research_artifacts_and_messidor_pending` | `tests/test_features_and_security.py` | PASSED |
| `test_checkpoint_loads_with_resnet50_provenance` | `tests/test_inference_and_parity.py` | PASSED |
| `test_real_inference_outputs_valid_probabilities` | `tests/test_inference_and_parity.py` | PASSED |
| `test_numerical_parity_with_original_deploy_predictor` | `tests/test_inference_and_parity.py` | PASSED |
| `test_preprocessing_parity_with_deploy_preprocess` | `tests/test_inference_and_parity.py` | PASSED |
| `test_efficientnet_checkpoint_also_loads_cleanly` | `tests/test_inference_and_parity.py` | PASSED |
| `test_missing_and_corrupted_checkpoints_handled_gracefully` | `tests/test_inference_and_parity.py` | PASSED |
| `test_streamlit_app_boots_and_renders_all_pages` | `tests/test_streamlit_app.py` | PASSED |

## 3. End-to-End Smoke & Live Server Verification

Executed end-to-end Python smoke pipeline + live headless Streamlit server health probe (`http://127.0.0.1:8509/_stcore/health`):

- **Backbone:** `resnet50`
- **Preprocess Version:** `v11_colab_fastdecode_crop512_resizefirst_clahe2`
- **5-Grade Prediction:** `Grade 0 (No DR)`
- **Uncalibrated Confidence:** `0.981327`
- **Sum of 5 Class Probabilities:** `1.00000005`
- **Binary DR Probability:** `0.028962` | **Flag:** `False` | **Threshold:** `0.50`
- **Grad-CAM Output:** `256×256` RGB overlay from `encoder.layer4[-1]`
- **PDF Output:** `738,897` bytes, valid `%PDF-1.4` header, text verified via `pypdf`
- **Streamlit Live Health Check:** HTTP `200 ok` (cleanly terminated after check)

## 4. Known Test Scope Boundaries

- Inference tests use deterministic synthetic fundus-like RGB images generated in memory (`tests/conftest.py`) to avoid committing external patient datasets to the test suite.
- Authentic experimental metrics on APTOS 2019 (n=526) and EyePACS 2015 (n=5,270) are verified directly from `results/internal_test_model_comparison.json`.
- External Messidor-1 evaluation remains **PENDING** (`results/messidor1_status.json`).
