# External Testing & Evaluation Guide — RetiScan-AI

This guide prepares external testers, FYP examiners, and independent researchers to verify, launch, and evaluate **RetiScan-AI** on unseen retinal fundus photographs and (when authorized) the official **Messidor-1** external dataset.

---

## 1. Quick Verification for External Testers (Windows)

### Step A — Environment Setup (only needed on a fresh machine)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Step B — Run Pre-Flight Check & Full Automated Test Suite
Double-click `run_tests.bat` or run:
```powershell
.\.venv\Scripts\python.exe scripts\preflight_check.py
.\.venv\Scripts\pytest.exe -v
```

Expected outcome:
- Pre-flight check verifies Python version, all 13 dependencies, SHA-256 hashes of `deploy/best_model.pt`, `models/resnet50_best.pt`, and `models/efficientnet_b0_best.pt`, `weights_only=True` model load, and `v11_colab_fastdecode_crop512_resizefirst_clahe2` preprocessing parity.
- Automated `pytest` suite passes all tests (inference parity, IQA, Grad-CAM, PDF report, security rejection, external eval pipeline, and Streamlit AppTest).

### Step C — Launch the Web Application
Double-click `run_app.bat` or run:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501` in a browser. Note that `.streamlit/config.toml` disables Streamlit telemetry (`gatherUsageStats = false`) and enforces the 12 MB upload limit at the server layer as well as in Python.

---

## 2. User Acceptance Testing (UAT) Checklist

External testers can validate every functional area using this checklist:

| # | Test Scenario | Expected Behavior |
| --- | --- | --- |
| 1 | Launch app & inspect header | Prominent red non-clinical medical disclaimer is visible across all pages. |
| 2 | Upload a valid retinal fundus image (`JPG`/`PNG`/`TIFF`) | Displays Original image alongside exact `256×256` LAB-CLAHE preprocessed input. |
| 3 | Inspect prediction outputs | Displays 5-grade DR prediction (0–4), 5 class probabilities summing to ~100%, uncalibrated confidence, binary `P(DR)`, and threshold `0.50`. |
| 4 | Upload a very dark or blurry image | Triggers uncalibrated IQA heuristic warnings without crashing or hard-rejecting. |
| 5 | Click **Generate Grad-CAM Attribution Overlay** | Displays `256×256` heatmap overlay from `encoder.layer4[-1]` with explicit "not validated lesion localization" notice. |
| 6 | Click **Download Academic Screening Report (PDF)** | Downloads a valid PDF containing images, predictions, IQA warnings, model provenance, UTC timestamp, and medical disclaimers. |
| 7 | Upload an invalid file (e.g., `.txt` renamed to `.png`) or file `> 12 MB` | Safely rejected with a clear validation error message; app remains responsive. |
| 8 | Open **Research Results & Audit** | Displays authentic ResNet50 vs EfficientNet-B0 metrics, APTOS vs EyePACS comparison, confusion matrices, learning curves, and explicit `PENDING_OFFICIAL_MESSIDOR_1` status. |
| 9 | Privacy check | Verify no `.local_history/` file is created unless the user explicitly checks the opt-in box and clicks Save; verify **Clear All Local History** deletes it. |

---

## 3. Running Official Unseen External Evaluation (Messidor-1)

Original **Messidor-1** was strictly excluded from training, validation, and threshold selection (`external_messidor_in_training = False`). When authorized original Messidor-1 images (`.tif`) and annotation workbooks (`.xls`/`.xlsx`/`.csv`) are available locally:

### Step 1 — Dry-Run Verification (no inference)
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_messidor1.py --messidor-dir "C:\path\to\Messidor1" --dry-run
```
Confirm `matched_pairs` matches the expected number of annotated Messidor-1 images (e.g., 1,200). Note: if reading `.xls` / `.xlsx` workbooks directly, install `openpyxl` (for `.xlsx`) or `xlrd` (for legacy `.xls`) inside `.venv`.

### Step 2 — Run Locked External Binary Evaluation
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_messidor1.py `
  --messidor-dir "C:\path\to\Messidor1" `
  --output-dir "external_eval_outputs"
```

This script:
- Loads `deploy/best_model.pt` (`resnet50`) with `weights_only=True` and canonical `v11` preprocessing.
- Maps Messidor-1 `Retinopathy grade` `0 -> 0` (No DR) and `1–3 -> 1` (DR positive).
- Evaluates using the locked `0.50` research threshold (zero retraining or threshold tuning).
- Writes `EXTERNAL_MESSIDOR1_resnet50_metrics.json`, `EXTERNAL_MESSIDOR1_resnet50_predictions.csv`, and `messidor1_external_run_status.json` to `--output-dir`.
