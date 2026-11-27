# Release Notes — RetiScan-AI v1.0.0 (FYP Application Release)

**Release Status:** APPLICATION RELEASE READY (Research Prototype — External Messidor-1 Validation Pending)

## Highlights

- **Real Pretrained ResNet50 Integration:** Loads `deploy/best_model.pt` (`sha256: 8b017dfc95f8d8a9...`) safely with `weights_only=True`, enforcing `v11_colab_fastdecode_crop512_resizefirst_clahe2` preprocessing parity (`0.00e+00` maximum difference vs original `deploy/inference.py` across 5 real fundus images).
- **Complete Explainable Screening Workflow:** Secure fundus upload (`<= 12 MB`, `<= 20 MP`), side-by-side original and `256×256` LAB-CLAHE preprocessed previews, 5-grade ICDR classification, independent binary DR screening (`threshold = 0.50`), uncalibrated research IQA heuristics, live Grad-CAM (`encoder.layer4[-1]`), and optimized ReportLab academic PDF reports.
- **Authentic Research Audit Dashboard:** Displays verified ResNet50 vs EfficientNet-B0 internal held-out metrics, APTOS vs EyePACS domain-shift analysis, confusion matrices, learning curves, deduplication audit, and explicit `PENDING_OFFICIAL_MESSIDOR_1` status.
- **External Evaluation Readiness:** Includes `scripts/evaluate_messidor1.py` (with `--dry-run`) for zero-tuning locked external binary evaluation once official Messidor-1 workbooks are supplied, plus `scripts/preflight_check.py`, `run_tests.bat`, and `run_app.bat`.
- **Gate 2 QA Fixes Included:**
  - Eliminated desktop metric card truncation on Binary Research Flag (`src/retiscan/ui/analysis.py`).
  - Enabled strict same-origin CORS (`enableCORS = true`) alongside XSRF protection in `.streamlit/config.toml`.
  - Downsampled embedded PDF images to `<= 800 px` (`src/retiscan/reporting.py`), reducing PDF size for 2240×1488 fundus images from `5.9 MB` to `~1.1 MB`.

## Verification Evidence

- **Automated Test Suite:** `20 passed, 0 failed, 0 skipped` (`10.65s`).
- **Browser Acceptance Testing:** Verified end-to-end at desktop (`1280×900`) and mobile (`390×844`) viewports with 8 archived screenshots in `docs/screenshots/` and zero console errors.
- **Release Distribution Package:** `RetiScan_AI_FYP_Release.zip` verified for integrity and clean extraction.
