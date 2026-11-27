# System Architecture — RetiScan-AI

## 1. High-Level Overview

RetiScan-AI is structured as a modular, single-process Python + Streamlit web application backed by PyTorch inference, OpenCV preprocessing/IQA, `pytorch-grad-cam` explainability, and ReportLab PDF generation. All processing executes locally without external API calls or cloud image transmission.

```mermaid
flowchart TD
    UI["app.py (Streamlit Entry Point)"] --> OV["ui/overview.py"]
    UI --> AN["ui/analysis.py"]
    UI --> RD["ui/research_dashboard.py"]

    AN --> SEC["security.py (Upload Validation & Opt-In History)"]
    AN --> IQA["quality.py (Uncalibrated IQA Heuristics)"]
    AN --> INF["inference.py (RetiScanEngine)"]
    AN --> XAI["explainability.py (GradCAMExplainer)"]
    AN --> PDF["reporting.py (ReportLab PDF Generator)"]

    INF --> MOD["model_def.py (RetinaNet / GradeHeadView)"]
    INF --> PRE["preprocess.py (Canonical v11 CLAHE Pipeline)"]
    INF --> CKPT["deploy/best_model.pt (ResNet50 Checkpoint)"]

    XAI --> INF
    RD --> DATA["research_data.py"]
    DATA --> RES["results/ & models/ & train_config.json"]
```

## 2. Module Responsibilities

| Module | Path | Responsibility |
| --- | --- | --- |
| Entry Point | `app.py` | Page config, `@st.cache_resource` single model load, sidebar navigation, persistent medical disclaimer. |
| Config | `src/retiscan/config.py` | Canonical paths, upload limits (12 MB / 20 MP), grade labels, binary threshold (`0.50`), disclaimers. |
| Security | `src/retiscan/security.py` | Extension/magic-byte/PIL `verify()` validation, decompression bomb guard, filename sanitization, opt-in anonymous `LocalHistoryStore`. |
| Model Def | `src/retiscan/model_def.py` | Exact `RetinaNet` and `GradeHeadView` definitions matching `deploy/model_def.py`. |
| Preprocess | `src/retiscan/preprocess.py` | Canonical `v11_colab_fastdecode_crop512_resizefirst_clahe2` decoding, retinal cropping, 256×256 letterboxing, LAB CLAHE, ImageNet normalization. |
| Inference | `src/retiscan/inference.py` | Safe `weights_only=True` checkpoint loading, `preprocess_version` verification, graceful `CheckpointError` handling, 5-grade + binary inference. |
| Quality | `src/retiscan/quality.py` | Uncalibrated research IQA profiling (brightness, contrast, Laplacian sharpness, foreground coverage) with non-clinical warnings. |
| Explainability | `src/retiscan/explainability.py` | Real Grad-CAM over `encoder.layer4[-1]` via `GradeHeadView`, producing heatmap overlay for the uploaded image's predicted grade. |
| Reporting | `src/retiscan/reporting.py` | ReportLab academic PDF generation with images, predictions, IQA metrics, provenance, timestamp, and medical disclaimers. |
| Research Data | `src/retiscan/research_data.py` | Authentic loader for `results/*.json`, `results/*.csv`, `models/*_history.csv`, and archived confusion matrix / Grad-CAM PNGs. |
| UI Package | `src/retiscan/ui/` | Modular Streamlit views (`styles.py`, `overview.py`, `analysis.py`, `research_dashboard.py`). |

## 3. Data Privacy & Security Design

1. **Zero Cloud Transmission:** All inference, Grad-CAM, IQA, and PDF rendering execute strictly locally.
2. **Zero Default Image Retention:** Uploaded bytes exist only in memory during the Streamlit session.
3. **Opt-In Anonymous History:** Disabled by default; stores only numeric summary metadata (never image bytes or patient PII) in `.local_history/anonymous_history.json` with one-click deletion.
4. **Input Hardening:** Rejects empty files, disallowed extensions, files `> 12 MB`, images `< 32×32 px` or `> 20 MP`, and malformed/corrupted payloads before inference.
5. **Safe Deserialization:** Checkpoints are loaded strictly with `torch.load(..., weights_only=True)` to prevent arbitrary pickle code execution.
