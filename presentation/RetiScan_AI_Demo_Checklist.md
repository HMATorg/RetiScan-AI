# RetiScan-AI — Supervisor Demonstration Checklist

## 1. Pre-Demonstration Verification (2 Minutes Before Defense)

- [ ] Confirm offline readiness: disconnect or verify no external API/Kaggle/Colab dependency is needed.
- [ ] Run `.\run_tests.bat` — verify `scripts/preflight_check.py` prints `[PASS] System is ready for external testing.` and `pytest` passes `21/21` tests.
- [ ] Run `.\run_app.bat` — confirm Streamlit starts cleanly at `http://localhost:8501` (or `http://localhost:8505` if using `--server.port 8505`).
- [ ] Open `presentation/RetiScan_AI_Final_FYP_Presentation.pptx` in presenter mode with speaker notes visible.
- [ ] Keep 1–2 locally authorized demonstration fundus images ready (note: do not redistribute restricted Messidor images publicly; if live upload is skipped, fall back to the verified screenshots in `docs/screenshots/`).

## 2. Live 60-Second Walkthrough Sequence

1. **Header & Disclaimer:** Point out the persistent red non-clinical medical disclaimer and sidebar provenance (`resnet50`, `best_model.pt`, `Messidor-1: PENDING`).
2. **Upload & Real-Time Inference:** Upload a retinal image on **Single Image Analysis**; point out the sub-second latency banner (`~200 ms`), IQA heuristic banner, side-by-side Original vs `256×256` LAB-CLAHE input, 5-grade probabilities, and binary `P(DR)` (`>= 0.50`).
3. **Grad-CAM & PDF:** Click **Generate Grad-CAM Attribution Overlay**, then click **Download Academic Screening Report (PDF)** and open the downloaded PDF.
4. **Research Results & Audit:** Switch to **Research Results & Audit** to show `PENDING_OFFICIAL_MESSIDOR_1`, ResNet50 vs EfficientNet-B0 metrics, APTOS vs EyePACS domain shift, and confusion matrices.

## 3. Troubleshooting & Offline Backup Plan

| Issue | Resolution |
| --- | --- |
| Port 8501 already in use | Launch with `.\.venv\Scripts\streamlit.exe run app.py --server.port 8505` |
| `.venv` missing on presentation laptop | Run `py -3.13 -m venv .venv` then `.\.venv\Scripts\pip.exe install -r requirements.txt` |
| Live demo time constraint or laptop issue | Show backup authentic screenshots `docs/screenshots/01_landing_desktop.png` through `13_mobile_390x844_sidebar_open.png` and Slide 6 of the presentation |
| Examiner asks about Messidor-1 | Show `docs/MESSIDOR_FINAL_DATASET_AUDIT.md` and `scripts/evaluate_messidor1.py --dry-run` |
