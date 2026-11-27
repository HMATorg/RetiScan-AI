# Gate E — Research & Medical-Safety Integrity Review

## 1. Audit of User-Facing Medical & Scientific Distinctions

Every UI view (`src/retiscan/ui/`), sidebar badge (`app.py`), and generated PDF report (`src/retiscan/reporting.py`) was audited against the five required scientific distinctions:

| Required Distinction | Where Enforced | Audit Outcome |
| --- | --- | :---: |
| **Model prediction vs medical diagnosis** | Persistent red disclaimer banner on all pages (`styles.py`), PDF red notice box (`reporting.py`), `GRADE_DESCRIPTIONS` (`config.py`) | **PASS** |
| **Uncalibrated confidence vs calibrated probability** | Analysis metric subtitles (`"Uncalibrated softmax"`, `"Threshold >= 0.50"`), PDF summary rows (`"Uncalibrated"`), Research Limitations section | **PASS** |
| **Research IQA heuristics vs clinically validated IQA** | IQA warning/info banners (`"does NOT certify clinically adequate image quality"`), `describe_iqa_metrics()`, PDF Section 4 & Section 5 | **PASS** |
| **Grad-CAM attention vs verified lesion localization** | Section 4 caption, Grad-CAM image caption (`"Model attention, NOT validated lesion localization"`), PDF Section 3 & Section 5 | **PASS** |
| **Internal held-out testing vs external dataset validation** | Research Dashboard dataset labels (`"(Internal Held-Out)"`), explicit `PENDING_OFFICIAL_MESSIDOR_1` warning banner, sidebar `Messidor-1: PENDING` pill, PDF provenance table | **PASS** |

## 2. Authentic Experimental Metrics Verification

All metrics rendered in `src/retiscan/ui/research_dashboard.py` are loaded dynamically from `results/internal_test_model_comparison.json` and `models/*_history.csv`:

- **Selected ResNet50 (Val Score `0.6572`) vs EfficientNet-B0 (Val Score `0.6299`)**:
  - **APTOS 2019 Internal Held-Out (n=526):** ResNet50 Acc `82.13%`, Macro-F1 `0.6580`, QWK `0.8887`, Binary AUROC `0.9944`, Sens `98.44%`, Spec `97.78%` vs EfficientNet-B0 Acc `81.37%`, Macro-F1 `0.6467`, QWK `0.8930`, Binary AUROC `0.9944`.
  - **EyePACS 2015 Internal Held-Out (n=5,270):** ResNet50 Acc `69.03%`, Macro-F1 `0.4707`, QWK `0.5941`, Binary AUROC `0.7932`, Sens `70.19%`, Spec `72.69%` vs EfficientNet-B0 Acc `58.41%`, Macro-F1 `0.4175`, QWK `0.5173`, Binary AUROC `0.7566`.
- **APTOS vs EyePACS Domain Shift:** Explicitly highlighted in an informational callout and in Section 6 (Documented Research Limitations).
- **Messidor-1 External Validation:** Remains `PENDING_OFFICIAL_MESSIDOR_1` (`images_indexed: 0`, `matched: 0`). Although `Messidor-1.zip` contains 492 PNG fundus images, it contains zero official Messidor-1 annotation workbooks; therefore, no external ground-truth performance claims are made.

## 3. Fabrication Check

- Zero fabricated metrics, clinical sensitivity/specificity claims, or novelty claims.
- Zero model retraining or threshold alteration.
