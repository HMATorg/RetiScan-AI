# Gate B — Real Browser UI Acceptance Report

## 1. Test Execution Metadata

- **Application URL:** `http://localhost:8505` (live Streamlit `1.67.0` server running `app.py`)
- **Test Image Provenance:** Real unlabeled retinal fundus photograph `20051019_38557_0100_PP.png` (`2240×1488`, PNG, `3.8 MB`) extracted from local `Messidor-1.zip` strictly for UI functional testing (not represented as a clinical patient case or externally validated ground-truth evaluation).
- **Viewports Tested:** Desktop (`1280×900`) and Mobile (`390×844`).
- **Browser Console Errors:** `0` across all pages and interactions.

## 2. End-to-End Browser Workflow Verification

| Step | Check | Outcome | Evidence Screenshot |
| --- | --- | --- | --- |
| 1 | Landing page, red medical disclaimer banner, sidebar navigation, active model info (`resnet50`, `best_model.pt`), Messidor-1 `PENDING` badge | **PASS** | `docs/screenshots/01_landing_desktop.png` |
| 2 | Upload real fundus image (`2240×1488` PNG), display Original + exact `256×256` LAB-CLAHE Preprocessed Input side-by-side | **PASS** | `docs/screenshots/02_analysis_prediction_desktop.png` |
| 3 | Real ResNet50 inference: Grade `0 / 4` (`No DR`), Uncalibrated Confidence `92.6%`, Binary `P(DR)` `19.3%` (`>= 0.50`), Binary Flag `Negative`, 5-grade probability bar chart, IQA heuristic banner | **PASS** | `docs/screenshots/02_analysis_prediction_desktop.png` |
| 4 | Click **Generate Grad-CAM Attribution Overlay**: side-by-side Original + `256×256` Grad-CAM (`encoder.layer4[-1]`) with non-clinical disclaimer | **PASS** | `docs/screenshots/03_gradcam_overlay_desktop.png` |
| 5 | Click **Download Academic Screening Report (PDF)**: downloaded `retiscan_report_grade0_117a3d17.pdf` (`1,108,818` bytes, 2 pages). Validated via `pypdf`: `has_disclaimer=True`, `has_gradcam_notice=True`, `has_pending=True`, `path_leaks=[]` | **PASS** | `docs/screenshots/04_pdf_download_section_desktop.png` |
| 6 | Navigate to **Project Overview**: verified ResNet50 provenance, APTOS/EyePACS KPIs, privacy posture, and limitations | **PASS** | `docs/screenshots/05_project_overview_desktop.png` |
| 7 | Navigate to **Research Results & Audit**: verified `PENDING_OFFICIAL_MESSIDOR_1` banner, ResNet50 vs EfficientNet-B0 comparison table/chart, confusion matrices, and training history curves | **PASS** | `docs/screenshots/06_research_dashboard_metrics_desktop.png`, `docs/screenshots/07_research_dashboard_cm_curves_desktop.png` |
| 8 | Mobile responsive check (`390×844`): sidebar auto-collapsed, zero page-level horizontal overflow, banners wrapped cleanly, confusion matrices stacked vertically | **PASS** | `docs/screenshots/08_research_dashboard_mobile_390px.png` |

## 3. Defects Found & Fixed During Gate B

1. **Desktop Metric Card Ellipsis Truncation (FIXED):** In Section 3 (`src/retiscan/ui/analysis.py`), the binary flag value `"Negative (Below Threshold)"` visually truncated at `1280×900`. Shortened the primary metric value to `"Negative"` / `"Positive"` with full threshold detail in the metric delta (`"Below 0.50 threshold"` / `"DR flagged (>= 0.50)"`).
2. **Streamlit CORS Warning (FIXED):** Updated `.streamlit/config.toml` from `enableCORS = false` to `enableCORS = true` so Streamlit enforces strict same-origin CORS alongside `enableXsrfProtection = true`.
3. **PDF Image File Size Optimization (FIXED):** Added `rgb.thumbnail((800, 800), Image.Resampling.LANCZOS)` in `src/retiscan/reporting.py`, reducing PDF size for `2240×1488` fundus uploads from `5.9 MB` to `~1.1 MB` while preserving crisp visual quality.
