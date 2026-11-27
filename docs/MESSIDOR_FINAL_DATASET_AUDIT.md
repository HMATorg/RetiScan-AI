# Gate A — Messidor-1 Final Dataset Forensic Audit

## 1. Executive Determination

**Official External Messidor-1 Ground-Truth Evaluation Status: `PENDING_OFFICIAL_MESSIDOR_1`**

A deep recursive forensic inspection of `D:\RetiScan_AI_v11_FYP_Artifacts\Messidor-1.zip` and a workspace-wide search for separately stored grading workbooks confirmed that **no authentic Messidor-1 retinopathy severity annotations (`.xls`, `.xlsx`, `.csv`, `.json`) are present**. Furthermore, the archive is a derivative **image + binary segmentation-mask subset** containing extensive internal duplication (`234` duplicate content hashes) rather than the official 1,200-image ADCIS Messidor-1 DR grading release.

In strict adherence to scientific integrity:
- No fabricated labels or synthetic ground-truth scores were created.
- Model predictions on unlabeled images were **not** treated as reference diagnoses.
- Messidor-2 was **not** silently substituted, and no model retraining was performed.

---

## 2. Archive Metadata & Recursive Inventory

| Property | Verified Audit Finding |
| --- | --- |
| **Archive Path** | `D:\RetiScan_AI_v11_FYP_Artifacts\Messidor-1.zip` (preserved unmodified) |
| **File Size** | `589,660,818` bytes (`~562.35 MB`) |
| **SHA-256** | `a9254875cca9b19451986a133b770e2477aa95199a681a46cc62d306a3d6a4c2` |
| **Total ZIP Entries** | `493` (`492` `.png` files + `1` unrelated `.html` file) |
| **Nested Archives** | `0` (none found) |
| **Directory Structure** | `MESSIDOR/image/`, `MESSIDOR/mask/`, `MESSIDOR/train/image/`, `MESSIDOR/train/mask/`, `MESSIDOR/test/image/`, `MESSIDOR/test/mask/` |
| **Potential Annotation Files** | `0` inside archive; `0` `.xls`/`.xlsx`/Messidor `.csv` workbooks anywhere in workspace |
| **Non-Image File** | `MESSIDOR/image/Loss Curves Overview.html` (`120,922` bytes — unrelated ChatGPT web export) |
| **Licensing / Provenance Docs** | `0` (no ADCIS license, README, or errata file included) |

---

## 3. Image Content, Format, Resolution & Duplication Findings

- **Image Format:** `492` PNG files (`0` original `.tif`/`.tiff` files).
- **Image Modes:**
  - `246` RGB retinal fundus photographs (`mode='RGB'`)
  - `246` 1-bit binary segmentation masks (`mode='1'`, stored under `*/mask/`)
- **Image Resolutions (`W × H`):**
  - `1440 × 960`: `243` files
  - `2240 × 1488`: `181` files
  - `1500 × 1500`: `68` files
- **Filename Conventions:** Follow authentic Messidor-1 timestamped naming (`YYYYMMDD_XXXXX_XXXX_PP.png`; year prefixes: `2005` = `92`, `2006` = `400`). These match Messidor-1 (not Messidor-2) naming provenance.
- **Internal Duplication:**
  - `129` duplicate filenames and `234` exact SHA-256 content duplicates across `MESSIDOR/image/`, `MESSIDOR/train/image/`, and `MESSIDOR/test/image/` (and corresponding `mask/` folders).
  - Effective unique content is approximately `123` unique RGB fundus images and `123` corresponding binary masks — representing roughly ~10% of the official 1,200-image Messidor-1 benchmark, repackaged for a segmentation task rather than DR grading.

---

## 4. Exact Official Files Required to Complete External Evaluation

To execute authentic, locked external binary DR evaluation (native Messidor-1 grade `0` = negative, grades `1–3` = positive; never equating Messidor-1's 0–3 scale to APTOS/EyePACS's 0–4 scale) via `scripts/evaluate_messidor1.py`, the following official ADCIS Messidor-1 files must be obtained under authorized academic access:

1. **All 12 Image Sets:** `Base11.zip`–`Base14.zip`, `Base21.zip`–`Base24.zip`, `Base31.zip`–`Base34.zip` (`1,200` original `.tif` fundus photographs).
2. **All 12 Official Grading Workbooks:** `Annotation_Base11.xls`–`Annotation_Base34.xls` containing `Image name` and `Retinopathy grade` (`0–3`).
3. **Official ADCIS Errata / Corrected Annotations** (e.g., documented duplicate/mislabeling errata published by ADCIS).
4. **Workbook Dependencies:** Install `openpyxl` and `xlrd` (`pip install -r requirements-external-eval.txt`) before running:
   ```powershell
   .\.venv\Scripts\python.exe scripts\evaluate_messidor1.py --messidor-dir "<path-to-official-messidor1>" --dry-run
   .\.venv\Scripts\python.exe scripts\evaluate_messidor1.py --messidor-dir "<path-to-official-messidor1>" --output-dir external_eval_outputs
   ```

---

## 5. Redistribution Policy

Because `Messidor-1.zip` contains no redistribution license and Messidor-1 is governed by ADCIS research terms, **no Messidor images are bundled inside `RetiScan_AI_FINAL_FYP_DELIVERY.zip`**.
