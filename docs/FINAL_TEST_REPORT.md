# Gate F — Final Automated Verification Report

## 1. Execution Command & Summary

Executed after all Gate B–D fixes (binary flag truncation fix, `enableCORS = true`, PDF image optimization):

```powershell
.\.venv\Scripts\python.exe scripts\preflight_check.py
.\.venv\Scripts\pytest.exe -v --tb=short
```

- **Pre-Flight Check:** `[PASS] System is ready for external testing.`
- **Automated Test Results:**
  - **Passed:** `20`
  - **Failed:** `0`
  - **Skipped:** `0`
  - **Warnings:** `1` (expected `PIL.Image.DecompressionBombWarning` intentionally triggered by `test_security_decompression_bomb_corrupted_header_and_disguised_format` when testing a 25 MP image against our 20 MP safety limit)
  - **Total Duration:** `10.65s`

## 2. Complete Test Case Breakdown

| # | Test File | Test Function | Result |
| --- | --- | --- | :---: |
| 1 | `tests/test_external_eval.py` | `test_messidor1_external_eval_pipeline_on_isolated_mock_dir` | PASSED |
| 2 | `tests/test_external_eval.py` | `test_messidor1_indexer_rejects_missing_dir` | PASSED |
| 3 | `tests/test_features_and_security.py` | `test_iqa_heuristics_detect_dark_and_low_contrast_images` | PASSED |
| 4 | `tests/test_features_and_security.py` | `test_gradcam_runs_on_real_resnet50` | PASSED |
| 5 | `tests/test_features_and_security.py` | `test_pdf_report_generation_and_content` | PASSED |
| 6 | `tests/test_features_and_security.py` | `test_security_rejects_invalid_and_oversized_uploads` | PASSED |
| 7 | `tests/test_features_and_security.py` | `test_local_history_store_opt_in_and_deletion` | PASSED |
| 8 | `tests/test_features_and_security.py` | `test_authentic_research_artifacts_and_messidor_pending` | PASSED |
| 9 | `tests/test_gate2_comprehensive.py` | `test_binary_decision_threshold_boundary_cases` | PASSED |
| 10 | `tests/test_gate2_comprehensive.py` | `test_repeated_inference_determinism_and_finiteness` | PASSED |
| 11 | `tests/test_gate2_comprehensive.py` | `test_security_decompression_bomb_corrupted_header_and_disguised_format` | PASSED |
| 12 | `tests/test_gate2_comprehensive.py` | `test_invalid_image_recovery_does_not_corrupt_engine` | PASSED |
| 13 | `tests/test_gate2_comprehensive.py` | `test_pdf_contains_mandatory_disclaimers_and_no_local_paths` | PASSED |
| 14 | `tests/test_inference_and_parity.py` | `test_checkpoint_loads_with_resnet50_provenance` | PASSED |
| 15 | `tests/test_inference_and_parity.py` | `test_real_inference_outputs_valid_probabilities` | PASSED |
| 16 | `tests/test_inference_and_parity.py` | `test_numerical_parity_with_original_deploy_predictor` | PASSED |
| 17 | `tests/test_inference_and_parity.py` | `test_preprocessing_parity_with_deploy_preprocess` | PASSED |
| 18 | `tests/test_inference_and_parity.py` | `test_efficientnet_checkpoint_also_loads_cleanly` | PASSED |
| 19 | `tests/test_inference_and_parity.py` | `test_missing_and_corrupted_checkpoints_handled_gracefully` | PASSED |
| 20 | `tests/test_streamlit_app.py` | `test_streamlit_app_boots_and_renders_all_pages` | PASSED |

## 3. Gate Coverage Matrix

- End-to-end report generation & PDF disclaimer/leak checks: Tests #5, #13 + Gate B browser PDF check (`retiscan_report_grade0_117a3d17.pdf`).
- Binary decision-threshold boundary cases (`>= threshold`): Test #9.
- Invalid image recovery & security edge cases: Tests #6, #11, #12.
- Missing / corrupted / mismatched checkpoint handling: Test #19.
- Research data consistency & Messidor-1 PENDING status: Test #8.
- Streamlit navigation & startup: Test #20 + Gate B real browser verification.
- Repeated inference determinism: Test #10 + Gate C 5-image parity check (`0.00e+00` diff).
