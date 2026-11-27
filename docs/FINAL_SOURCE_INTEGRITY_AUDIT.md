# Gate A — Final Source Integrity & Reproducibility Audit

## 1. Repository & Original Artifact Preservation

All original supplied directories (`deploy/`, `models/`, `results/`, `logs/`) and `train_config.json` were preserved without modification. All new application modules, tests, scripts, and documentation were added cleanly outside the original artifact directories:

- **Application Code:** `app.py`, `src/retiscan/`, `.streamlit/config.toml`, `pyproject.toml`, `requirements.txt`, `run_app.bat`, `run_tests.bat`
- **Verification & External Eval Scripts:** `scripts/preflight_check.py`, `scripts/evaluate_messidor1.py`
- **Automated Tests:** `tests/conftest.py`, `tests/test_inference_and_parity.py`, `tests/test_features_and_security.py`, `tests/test_external_eval.py`, `tests/test_gate2_comprehensive.py`, `tests/test_streamlit_app.py`
- **Documentation & Screenshots:** `README.md`, `docs/*.md`, `docs/screenshots/*.png`

## 2. Model Checkpoint SHA-256 Checksums

| Checkpoint Path | Size (Bytes) | Full SHA-256 Checksum | Backbone | `preprocess_version` |
| --- | ---: | --- | --- | --- |
| `deploy/best_model.pt` | 94,408,451 | `8b017dfc95f8d8a9afb09db56ee1fa252c61eb1beb30603d78973083b0701469` | `resnet50` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` |
| `models/resnet50_best.pt` | 94,408,451 | `8b017dfc95f8d8a9afb09db56ee1fa252c61eb1beb30603d78973083b0701469` | `resnet50` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` |
| `models/efficientnet_b0_best.pt` | 16,373,355 | `a62155565afcc1c420c0dbb66a08411a6f8ba0914be5c04517b8debec69166d3` | `efficientnet_b0` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` |

**Findings:**
- `deploy/best_model.pt` and `models/resnet50_best.pt` are byte-for-byte identical.
- Selected model is **ResNet50** (`val_score = 0.657151` vs EfficientNet-B0 `0.629918`).
- Application preprocessing version (`PREPROCESS_VERSION = 'v11_colab_fastdecode_crop512_resizefirst_clahe2'`) matches checkpoint metadata exactly and is enforced at load time.

## 3. Audit of User-Supplied `Messidor-1.zip`

- **File:** `D:\RetiScan_AI_v11_FYP_Artifacts\Messidor-1.zip` (`589,660,818` bytes, `sha256: a9254875cca9b194...`, preserved unmodified).
- **Contents:** `493` entries (`492` PNG images under `MESSIDOR/image/` and `1` unrelated HTML export `MESSIDOR/image/Loss Curves Overview.html`).
- **Annotation Workbooks:** `0` (`.xls`, `.xlsx`, `.csv` ground-truth annotation files are absent).
- **Scientific Determination:** Because official Messidor-1 ground-truth workbooks are absent, authentic unseen external evaluation **remains `PENDING_OFFICIAL_MESSIDOR_1`** (`results/messidor1_status.json` preserved unmodified). Five PNG fundus images from `Messidor-1.zip` were used strictly as unlabeled real fundus photographs for UI acceptance and numerical parity testing (never reported as clinically or externally validated results).

## 4. Exact Verified Runtime & Dependency Versions

Verified in isolated `.venv` (reproducible via `pip install -r requirements.txt`):

| Component | Exact Version |
| --- | --- |
| Python | `3.13.12` (`MSC v.1944 64 bit (AMD64)`) |
| `torch` | `2.15.0+cpu` |
| `torchvision` | `0.29.2+cpu` |
| `streamlit` | `1.67.0` |
| `opencv-python-headless` (`cv2`) | `5.1.0` (`5.1.0.95`) |
| `Pillow` (`PIL`) | `13.0.0` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.1` |
| `scikit-learn` | `1.9.1` |
| `reportlab` | `5.1.0` |
| `matplotlib` | `3.11.2` |
| `grad-cam` (`pytorch_grad_cam`) | `1.5.7` |
| `pytest` | `9.2.0` |
| `pypdf` | `7.1.1` |
