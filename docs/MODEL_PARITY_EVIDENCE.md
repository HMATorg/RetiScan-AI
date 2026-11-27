# Gate C — Model Correctness & Numerical Parity Evidence

## 1. Comparison Scope

Compared the unmodified original predictor (`deploy/inference.py::RetiScanPredictor` + `deploy/preprocess.py`) against the modular application engine (`src/retiscan/inference.py::RetiScanEngine` + `src/retiscan/preprocess.py`) using the identical ResNet50 checkpoint (`deploy/best_model.pt`) across **5 real unlabeled retinal fundus PNG images** from `Messidor-1.zip`.

- **Device Verified:** CPU (`torch 2.15.0+cpu`; CUDA unavailable on this host — `torch.cuda.is_available() == False`; device selection logic `cuda if available else cpu` is preserved).
- **Eval Mode Verified:** `orig.model.training == False` and `new.model.training == False`.
- **Canonical Preprocessing:** `v11_colab_fastdecode_crop512_resizefirst_clahe2` (`(3, 256, 256)` normalized float32 tensor).
- **Binary Decision Rule:** Unmodified `sigmoid(binary_logit) >= 0.50` (uncalibrated).

## 2. Per-Image Numerical Parity Results

| Fundus Image (from `Messidor-1.zip`) | Preprocessed RGB Array Equal | Max Tensor Diff | Max Grade5 Logit Diff | Max Binary Logit Diff | Max Softmax Prob Diff | Binary `P(DR)` Diff | Deterministic Repeat | Prob Sum | Predicted Grade & `P(DR)` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| `20051019_38557_0100_PP.png` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `True` | `0.99999996` | Grade 0 (No DR), `0.1928` |
| `20051020_44923_0100_PP.png` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `True` | `1.00000000` | Grade 0 (No DR), `0.1596` |
| `20051020_55346_0100_PP.png` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `True` | `0.99999993` | Grade 3 (Severe), `1.0000` |
| `20051020_55701_0100_PP.png` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `True` | `0.99999988` | Grade 0 (No DR), `0.0268` |
| `20051020_57566_0100_PP.png` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `True` | `0.99999995` | Grade 2 (Moderate), `0.9942` |

## 3. Parity Summary

- **Required Tolerance:** `<= 1e-6`
- **Actual Maximum Observed Difference:**
  - Preprocessed tensor: `0.00e+00` (exact bit-for-bit equality)
  - 5-grade & binary logits: `0.00e+00`
  - 5-grade softmax probabilities: `0.00e+00`
  - Binary `P(DR)`: `0.00e+00`
- **All Outputs Finite & Normalized:** Confirmed (`finite=True`, `sum(probs) == 1.0 ± 2e-7`).
- **Determinism:** Confirmed (`5/5` rapid repeated inferences on identical input produced identical predictions in `1.74s` total).
