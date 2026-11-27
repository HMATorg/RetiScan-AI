# User Guide — RetiScan-AI

## 1. Prerequisites
- Python 3.11–3.13 (recommended: Python 3.13)
- Local disk space for the virtual environment and PyTorch dependencies (~1.5 GB)
- Supplied model checkpoint `deploy/best_model.pt` in the workspace

## 2. Launching the Application
From the project root directory (`d:\RetiScan_AI_v11_FYP_Artifacts`):

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open the local URL displayed in the terminal (default: `http://localhost:8501`).

## 3. Using the Application

### A. Retinal Image Analysis (Default View)
1. **Upload Image:** Click **Browse files** and select a retinal fundus photograph (`JPG`, `JPEG`, `PNG`, `TIF`, or `TIFF`, up to 12 MB / 20 MP).
2. **Optional Case Reference:** Enter an anonymous identifier (e.g., `FYP-Demo-01`). Do **not** enter real patient names or personal identifiers.
3. **Image Quality Assessment (IQA):** Review any heuristic warnings (dark/bright illumination, low contrast, low sharpness, or low visible retinal coverage). Expand **View Detailed IQA Heuristic Measurements** for raw numbers.
4. **Original vs Preprocessed Input:** Inspect your uploaded image side-by-side with the exact `256×256` LAB-CLAHE cropped input fed to ResNet50.
5. **Screening & Severity Output:**
   - **Predicted DR Grade (0–4):** Five-grade ICDR classification (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`).
   - **Top-Class Confidence:** Uncalibrated softmax probability for the predicted grade.
   - **Binary DR Probability P(DR):** Independent binary screening head output compared against the `0.50` research threshold.
   - **Probability Bar Chart:** Full 5-class probability distribution.
6. **Grad-CAM Attribution:** Click **Generate Grad-CAM Attribution Overlay** to visualize model spatial attention over `encoder.layer4[-1]`.
7. **Download PDF Report:** Click **Download Academic Screening Report (PDF)** to save a formatted report containing images, predictions, IQA warnings, Grad-CAM (if generated), provenance, and disclaimers.
8. **Optional Anonymous History:** Check the opt-in box only if you wish to save an anonymized numeric summary locally. You can delete all entries at any time via **Clear All Local History**.

### B. Project Overview
Displays the system summary, loaded checkpoint provenance, privacy posture, usage workflow, and scientific limitations.

### C. Research Results & Audit
Displays authentic experimental metrics loaded from `results/` and `models/`:
- ResNet50 vs EfficientNet-B0 comparison table and chart across APTOS 2019 and EyePACS 2015.
- Internal held-out confusion matrices.
- Epoch-by-epoch training/validation learning curves.
- Dataset deduplication & label-conflict quarantine audit.
- Archived Grad-CAM, preprocessing, and IQA cohort audits.
- Explicit **PENDING** status for external Messidor-1 evaluation.
