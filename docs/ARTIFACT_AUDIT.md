# Artifact Audit — RetiScan-AI

## 1. Audit Summary

This document records the ground-truth inventory and verification of all supplied RetiScan-AI Final Year Project artifacts prior to application integration. All original files in `deploy/`, `models/`, `results/`, `logs/`, and `train_config.json` were preserved without modification.

## 2. Model Checkpoints Verified

| File | Size (Bytes) | SHA-256 Prefix | Backbone | `preprocess_version` | `val_score` | State Tensors |
| --- | ---: | --- | --- | --- | ---: | ---: |
| `deploy/best_model.pt` | 94,408,451 | `8b017dfc95f8d8a9` | `resnet50` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` | `0.657151` | 322 |
| `models/resnet50_best.pt` | 94,408,451 | `8b017dfc95f8d8a9` | `resnet50` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` | `0.657151` | 322 |
| `models/efficientnet_b0_best.pt` | 16,373,355 | `a62155565afcc1c4` | `efficientnet_b0` | `v11_colab_fastdecode_crop512_resizefirst_clahe2` | `0.629918` | 362 |

**Verification Findings:**
- `deploy/best_model.pt` and `models/resnet50_best.pt` are byte-for-byte identical.
- Both checkpoints load cleanly with `torch.load(..., weights_only=True)`.
- Both record `training_sources = ['aptos', 'eyepacs']` and `external_messidor_in_training = False`.
- Selected model is **ResNet50** based on superior validation score (`0.6572` vs `0.6299`).

## 3. Model Architecture Ground Truth (`deploy/model_def.py`)

- **Class:** `RetinaNet(backbone, pretrained=False)`
- **ResNet50 Encoder:** `torchvision.models.resnet50` with `encoder.fc = nn.Identity()` (feature dim `2048`).
- **EfficientNet-B0 Encoder:** `torchvision.models.efficientnet_b0` with `encoder.classifier = nn.Identity()` (feature dim `1280`).
- **Dual Heads:**
  - `grade5 = nn.Linear(feat, 5)` — 5-grade ICDR logits (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`).
  - `binary = nn.Linear(feat, 1)` — binary DR screening logit (evaluated with `sigmoid >= 0.50`, uncalibrated).
- **Grad-CAM Target Layer:** `encoder.layer4[-1]` (ResNet50) / `encoder.features[-1]` (EfficientNet-B0), wrapped via `GradeHeadView`.

## 4. Canonical Preprocessing Ground Truth (`deploy/preprocess.py`)

- **Version String:** `v11_colab_fastdecode_crop512_resizefirst_clahe2`
- **Pipeline Steps:**
  1. `open_rgb()`: JPEG draft `(1400, 1400)` if format in `('JPEG', 'JPG')` and `max(size) > 1600`; EXIF transpose; `thumbnail((1400, 1400), BILINEAR)`; RGB conversion.
  2. `crop_retina(threshold=12)`: `<=512px` grayscale proxy (`INTER_AREA`), threshold `>12`, bounding box mapped to original coordinates with `2.5%` padding.
  3. `preprocess_rgb(size=256, use_clahe=True)`: aspect-preserving resize (`INTER_AREA` downscale / `INTER_CUBIC` upscale), centered on `256x256` black canvas, LAB CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) on L channel.
  4. `to_tensor()`: `ToTensor()` followed by ImageNet normalization `MEAN=(0.485, 0.456, 0.406)`, `STD=(0.229, 0.224, 0.225)`.

## 5. Dataset & Experimental Results Ground Truth (`results/`)

- **Training Cohort:** APTOS 2019 (`3,662` raw -> `3,504` after dedup; `62` quarantined label conflicts, `96` agreeing duplicates removed) + EyePACS 2015 (`35,126` raw -> `35,126` after dedup). Total `38,788` -> `38,630` records.
- **Splits:** Train `27,038` | Validation `5,796` | Internal Held-Out Test `5,796` (`526` APTOS + `5,270` EyePACS).
- **Internal Held-Out Metrics (Selected ResNet50):**
  - **APTOS (n=526):** 5-Grade Acc `82.13%`, Macro-F1 `0.6580`, QWK `0.8887`, Binary Acc `98.10%`, ROC-AUC `0.9944`, Sensitivity `98.44%`, Specificity `97.78%`.
  - **EyePACS (n=5,270):** 5-Grade Acc `69.03%`, Macro-F1 `0.4707`, QWK `0.5941`, Binary Acc `72.03%`, ROC-AUC `0.7932`, Sensitivity `70.19%`, Specificity `72.69%`.
- **External Messidor-1 Status (`results/messidor1_status.json`):** `PENDING_OFFICIAL_MESSIDOR_1` (`images_indexed: 0`, `matched: 0`).
- **IQA Heuristics (`deploy/quality.py`):** Median brightness (`<25` or `>215`), grayscale contrast std (`<18`), Laplacian variance (`<35`), foreground fraction (`<0.06`). Explicitly marked uncalibrated / informational only.
