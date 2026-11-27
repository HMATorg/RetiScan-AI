# Gate D — Security, Privacy & Reliability Test Report

## 1. Adversarial Input & Upload Validation Tests

All tests executed via `src/retiscan/security.py::validate_upload_bytes` and verified in `tests/test_features_and_security.py` and `tests/test_gate2_comprehensive.py`:

| Attack / Edge Case | Expected Behavior | Actual Verified Result | Status |
| --- | --- | --- | :---: |
| Empty file (`0` bytes) | Reject with clear message | Rejected: `"Uploaded file is empty."` | **PASS** |
| Oversized payload (`> 12 MB`) | Reject before image decode | Rejected: `"File exceeds the maximum allowed size..."` | **PASS** |
| Disallowed extension (`.py`) | Reject before decode | Rejected: `"Unsupported file extension '.py'..."` | **PASS** |
| Malformed payload (`fake.png`) | Reject via `PIL.Image.verify()` | Rejected: `"Malformed or unreadable image file..."` | **PASS** |
| Corrupted JPEG header (`\xff\xd8\xff\xe0...`) | Reject safely | Rejected: `"Malformed or unreadable image file: Truncated File Read"` | **PASS** |
| Disguised GIF renamed `.png` | Reject via format check | Rejected: `"Unsupported image format 'GIF'. Allowed formats: JPEG, PNG, TIFF."` | **PASS** |
| 25 MP decompression bomb (`5000×5000` PNG) | Reject via `MAX_IMAGE_PIXELS` (`20,000,000`) | Rejected: `"Image resolution (5000x5000 = 25,000,000 pixels) exceeds the 20,000,000 pixel safety limit."` | **PASS** |
| Undersized image (`8×8` PNG) | Reject (`< 32×32`) | Rejected: `"Image dimensions (8x8) are too small..."` | **PASS** |
| Path traversal filename (`../../Windows/System32/cmd.exe`) | Strip path components | Sanitized to `"cmd.exe"` | **PASS** |

## 2. Checkpoint, Privacy & Reliability Controls

- **Safe Deserialization:** Checkpoints load exclusively via `torch.load(..., map_location="cpu", weights_only=True)`, preventing arbitrary pickle code execution.
- **Corrupted / Missing / Mismatched Checkpoints:** Gracefully raise `CheckpointError` and display an understandable error message in the UI without stack traces.
- **Zero External Network Calls:** Verified `.streamlit/config.toml` sets `gatherUsageStats = false`, `enableXsrfProtection = true`, and `enableCORS = true`. Zero cloud image uploads, analytics, or external medical APIs exist in `src/retiscan/`.
- **Zero Default Retention:** Uploaded images remain strictly in RAM. Optional local history (`LocalHistoryStore`) requires explicit user opt-in, stores only anonymous numeric summaries (never image bytes or patient PII), and supports one-click deletion.
- **PDF Secret / Local-Path Leak Check:** Inspected both programmatic and browser-downloaded PDFs (`retiscan_report_grade0_117a3d17.pdf`) with `pypdf`. Confirmed `0` local filesystem paths (`D:\`, `C:\`, `Users\`, hostnames) or secrets appear in generated PDFs.
- **Reliability Under Rapid Repeated Requests:** 5 consecutive CPU inferences on a `2240×1488` fundus image completed in `1.74s` with identical outputs and clean recovery after invalid uploads.
