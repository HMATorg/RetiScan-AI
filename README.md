# 👁️ RetiScan-AI — Ophthalmic Diabetic Retinopathy Screening Workstation

**RetiScan-AI** is a local-first, real-time web workstation for explainable Diabetic Retinopathy (DR) severity classification (ICDR Grades 0–4) and binary DR screening, powered by a dual-head **ResNet50** deep learning model (`PyTorch`, `Streamlit`, `OpenCV`, `Grad-CAM`, `ReportLab`).

---

## ⚡ Quick Install & Run (Any Device)

### 1. Clone the Repository
```bash
git clone https://github.com/HMATorg/RetiScan-AI.git
cd RetiScan-AI
```

### 2. Run with One Command

#### Windows (1-Click)
Double-click **`install_and_run.bat`** — or run in PowerShell:
```powershell
.\install_and_run.bat
```

#### macOS (Intel & Apple Silicon M1–M4) / Linux (1-Click)
```bash
chmod +x install_and_run.sh
./install_and_run.sh
```

#### Docker (Zero Python Setup — Any OS)
```bash
docker compose up --build
```

Open **`http://localhost:8505`** in your browser.

> **Mobile / Tablet Access (Zero App Install):** Open `http://<your-computer-LAN-IP>:8505` from any phone or tablet on the same Wi-Fi network (shown in the sidebar under *Mobile / Any-Device LAN Access*).

---

## 🛠️ Manual Installation (Optional)

**Prerequisites:** Python `3.11`, `3.12`, or `3.13`

```bash
# 1. Create and activate an isolated virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install cross-platform dependencies
pip install --upgrade pip
pip install -r requirements-portable.txt

# 3. Verify checkpoints & environment
python scripts/preflight_check.py

# 4. Launch the application
streamlit run app.py --server.port 8505
```

---

## ✨ Key Features

- **Real-Time Screening Workstation:** Single-image analysis, multi-image real-time batch queue with throughput telemetry (`img/s`) and CSV export, and live camera capture.
- **Dual-Head ResNet50 Inference:** Five-grade ICDR severity classification (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`) + independent binary DR screening (`threshold = 0.50`) with automatic `CUDA` / `Apple MPS` / `CPU` device selection.
- **Canonical Preprocessing Parity:** Exact `v11_colab_fastdecode_crop512_resizefirst_clahe2` retinal cropping, `256×256` letterboxing, and LAB CLAHE enhancement (`0.00e+00` maximum numerical difference vs original training predictor).
- **Image Quality Profiling:** Illumination, contrast, Laplacian sharpness, and visible retinal field coverage checks.
- **Explainable AI (Grad-CAM):** Live spatial attention overlays over ResNet50 `encoder.layer4[-1]`.
- **Downloadable PDF Reports:** ReportLab screening reports with original, enhanced, and Grad-CAM views, probabilities, quality metrics, and model provenance.
- **100% Local & Private:** Zero cloud uploads, zero telemetry (`gatherUsageStats = false`), strict upload validation (`<= 12 MB`, `<= 20 MP`, decompression-bomb guard), safe `weights_only=True` checkpoint loading, and opt-in anonymous session logging.

---

## 📊 Verified Internal Held-Out Results (APTOS 2019 & EyePACS 2015)

| Model | Internal Held-Out Cohort | N | 5-Grade Acc | Macro-F1 | QWK | Binary ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **ResNet50 (Selected)** | APTOS 2019 | 526 | 82.13% | 0.6580 | 0.8887 | 0.9944 |
| **ResNet50 (Selected)** | EyePACS 2015 | 5,270 | 69.03% | 0.4707 | 0.5941 | 0.7932 |
| **EfficientNet-B0** | APTOS 2019 | 526 | 81.37% | 0.6467 | 0.8930 | 0.9944 |
| **EfficientNet-B0** | EyePACS 2015 | 5,270 | 58.41% | 0.4175 | 0.5173 | 0.7566 |

> **Clinical & External Validation Note:** Original Messidor-1 was excluded from training and external ground-truth evaluation remains `PENDING` until official ADCIS grading workbooks are supplied (locked offline runner provided in `scripts/evaluate_messidor1.py` with `requirements-external-eval.txt`). Outputs are intended for screening support and require review by a qualified ophthalmologist.

---

## ✅ Running Automated Tests

```bash
# Windows
.\run_tests.bat

# Cross-platform
pytest -v
```

---

## 📁 Repository Structure

```text
RetiScan-AI/
├── app.py                           # Main Streamlit workstation entry point
├── install_and_run.bat              # Windows 1-click installer & launcher
├── install_and_run.sh               # macOS / Linux 1-click installer & launcher
├── Dockerfile / docker-compose.yml  # Containerized real-time deployment
├── requirements-portable.txt        # Cross-platform dependencies (Win/Mac/Linux)
├── requirements.txt                 # Exact verified UTF-8 lockfile
├── requirements-external-eval.txt   # Optional Excel deps for Messidor-1 workbooks
├── src/retiscan/                    # Modular inference, IQA, Grad-CAM, PDF, security & UI
├── deploy/                          # Selected ResNet50 checkpoint (best_model.pt)
├── models/                          # ResNet50 & EfficientNet-B0 checkpoints & histories
├── results/                         # Verified metrics, confusion matrices & dataset audits
├── scripts/                         # Pre-flight verifier & locked Messidor-1 eval CLI
├── tests/                           # 30 automated unit, parity, security & AppTest checks
├── presentation/                    # 7-slide FYP defense deck, spoken script & checklist
└── docs/                            # Architecture, audits, QA reports, screenshots & thesis
```
