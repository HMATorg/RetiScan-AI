# Gate 3 — Release Reproducibility Report

## 1. Objective

Independently verify that the frozen distribution package `RetiScan_AI_FYP_Release.zip` (RetiScan-AI v1.0.0) is completely self-contained, passes cryptographic integrity verification, installs cleanly in a brand-new isolated virtual environment from a fresh directory, passes all 20 automated tests, and launches Streamlit cleanly without referencing the original development workspace.

## 2. Cryptographic Integrity Verification

- **Archive Path:** `d:\RetiScan_AI_v11_FYP_Artifacts\RetiScan_AI_FYP_Release.zip`
- **Archive Size:** `196,426,336` bytes (`109` packaged files)
- **Expected SHA-256 (Gate 2):** `a8fc367ac8e0e6b8143c019df2068b98aeb3a054340080947ba916f633d014ff`
- **Actual SHA-256 (Gate 3):** `a8fc367ac8e0e6b8143c019df2068b98aeb3a054340080947ba916f633d014ff`
- **Result:** **EXACT MATCH (`PASS`)**

## 3. Fresh-Directory Independent Execution Results

Executed in an isolated temporary directory (`%TEMP%\retiscan_gate3_fresh_obf183ll`) with working directory set strictly to the extracted release:

| Verification Stage | Command / Action | Duration | Outcome |
| --- | --- | ---: | :---: |
| 1. Clean Extraction | `zipfile.extractall()` (`121` total path entries) | `1.05s` | **PASS** |
| 2. Fresh Virtual Environment | `py -3.13 -m venv .venv` (Python `3.13.12`) | `12.23s` | **PASS** |
| 3. Fresh Dependency Install | `.\.venv\Scripts\pip.exe install -r requirements.txt` | `367.84s` | **PASS** |
| 4. Pre-Flight Integrity Check | `.\.venv\Scripts\python.exe scripts\preflight_check.py` | — | **PASS** |
| 5. Full Automated Test Suite | `.\.venv\Scripts\pytest.exe -v --tb=short` | `18.05s` | **PASS (`20 passed, 0 failed, 0 skipped, 1 expected warning`)** |
| 6. Live Streamlit Launch & Health | `streamlit run app.py --server.headless true --server.port 8511` -> `GET /_stcore/health` | — | **PASS (`HTTP 200 ok`)** |
| 7. Post-Verification Cleanup | Terminated server cleanly and removed temp extraction directory | — | **PASS** |

## 4. Checkpoint & Artifact Verification Inside Extracted Release

- `deploy/best_model.pt`: `sha256:8b017dfc95f8d8a9...` (`94,408,451` bytes) — Verified
- `models/resnet50_best.pt`: `sha256:8b017dfc95f8d8a9...` (`94,408,451` bytes) — Verified
- `models/efficientnet_b0_best.pt`: `sha256:a62155565afcc1c4...` (`16,373,355` bytes) — Verified
- `RetiScanEngine` loaded safely with `weights_only=True` and `preprocess_version = v11_colab_fastdecode_crop512_resizefirst_clahe2`.
- `results/messidor1_status.json`: `PENDING_OFFICIAL_MESSIDOR_1` (`matched=0`).

## 5. Conclusion

`RetiScan_AI_FYP_Release.zip` is **VERIFIED SELF-CONTAINED AND INDEPENDENTLY REPRODUCIBLE** on a clean directory and fresh Python 3.13 virtual environment.
