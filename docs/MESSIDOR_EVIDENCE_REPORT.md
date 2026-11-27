# Gate 4.1 — Messidor-1 Dynamic Evidence Report

## 1. Evidence-Based State Machine

`src/retiscan/runtime_status.py::evaluate_messidor_status()` enforces five strict, verifiable states:

| State | Trigger Condition | UI Display Label |
| --- | --- | --- |
| `EVALUATION_COMPLETE` | Valid `results/EXTERNAL_MESSIDOR1_*_metrics.json` present (`n > 0`, valid binary metrics, `external_messidor_in_training=False`) | `Messidor-1 — Evaluation Complete (n=...)` |
| `LABELS_VERIFIED` | Genuine matched image + annotation pairs verified in local Messidor directory | `Messidor-1 — Labels Verified (N matched)` |
| `IMAGES_ONLY` | Local archive/directory contains retinal images (`> 0`) but `0` official severity grading workbooks | **`Messidor-1 — Images Available; Ground Truth Missing`** |
| `NOT_CONFIGURED` | No eligible local Messidor-1 archive, directory, or evaluation artifact found | `Messidor-1 — Not Configured (Pending)` |
| `VALIDATION_FAILED` | Corrupted archive, corrupted JSON, missing required metric fields, or invalid external-lock provenance | `Messidor-1 — Validation Failed` |

## 2. Current Verified Workspace State

- **Active State:** `IMAGES_ONLY`
- **Displayed UI Label:** **`Messidor-1 — Images Available; Ground Truth Missing`**
- **Evidence Source:** `Messidor-1.zip` (`SHA-256: a9254875cca9b194...`, `492` PNG entries: `246` RGB + `246` binary masks, `234` duplicate hashes, `0` `.xls`/`.xlsx`/`.csv` annotation workbooks) + `results/messidor1_status.json` (`status: PENDING_OFFICIAL_MESSIDOR_1`, `matched: 0`).
- **Missing Requirements Displayed in UI:**
  1. Official ADCIS Messidor-1 grading workbooks (`Annotation_Base11.xls`–`Annotation_Base34.xls`).
  2. Full 1,200-image official TIFF cohort & ADCIS errata.
  3. Locked offline binary evaluation run via `scripts/evaluate_messidor1.py`.

## 3. Automated State-Transition Verification

All five states (`NOT_CONFIGURED`, `IMAGES_ONLY`, `LABELS_VERIFIED`, `EVALUATION_COMPLETE`, and `VALIDATION_FAILED`) are unit-tested and passing in `tests/test_runtime_status.py`.
