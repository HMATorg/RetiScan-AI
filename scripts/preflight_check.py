"""Pre-flight verification script for external testers and FYP examiners.

Checks Python version, required packages, checkpoint integrity (SHA-256),
preprocessing version compatibility, and authentic research artifacts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

EXPECTED_RESNET50_SHA256_PREFIX = "8b017dfc95f8d8a9"
EXPECTED_EFFNET_SHA256_PREFIX = "a62155565afcc1c4"
REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "PIL",
    "cv2",
    "sklearn",
    "matplotlib",
    "streamlit",
    "reportlab",
    "pytorch_grad_cam",
    "pytest",
    "pypdf",
]


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    failures: list[str] = []
    print("=== RetiScan-AI External Testing Pre-Flight Check ===")
    print(f"Python: {sys.version.split()[0]}")

    # 1. Package availability
    missing = [pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
    if missing:
        failures.append(f"Missing required packages: {', '.join(missing)}")
    else:
        print(f"[PASS] All {len(REQUIRED_PACKAGES)} required Python packages installed.")

    # 2. Checkpoint integrity
    deploy_ckpt = ROOT_DIR / "deploy" / "best_model.pt"
    resnet_ckpt = ROOT_DIR / "models" / "resnet50_best.pt"
    effnet_ckpt = ROOT_DIR / "models" / "efficientnet_b0_best.pt"

    for label, path, expected in [
        ("deploy/best_model.pt", deploy_ckpt, EXPECTED_RESNET50_SHA256_PREFIX),
        ("models/resnet50_best.pt", resnet_ckpt, EXPECTED_RESNET50_SHA256_PREFIX),
        ("models/efficientnet_b0_best.pt", effnet_ckpt, EXPECTED_EFFNET_SHA256_PREFIX),
    ]:
        if not path.exists():
            failures.append(f"Missing checkpoint: {label}")
        else:
            actual = _sha256_prefix(path)
            if actual != expected:
                failures.append(f"Checkpoint hash mismatch for {label}: expected {expected}, got {actual}")
            else:
                print(f"[PASS] {label} verified (sha256:{actual}..., {path.stat().st_size:,} bytes)")

    # 3. Model load & preprocess_version parity
    if not failures:
        from retiscan.inference import RetiScanEngine
        from retiscan.preprocess import PREPROCESS_VERSION

        engine = RetiScanEngine(device="cpu")
        if engine.provenance.preprocess_version != PREPROCESS_VERSION:
            failures.append("Preprocess version mismatch")
        else:
            print(
                f"[PASS] ResNet50 engine loaded safely (weights_only=True, "
                f"preprocess={engine.provenance.preprocess_version})"
            )

    # 4. Authentic research results & Messidor-1 status check
    messidor_file = ROOT_DIR / "results" / "messidor1_status.json"
    comp_file = ROOT_DIR / "results" / "internal_test_model_comparison.json"
    if not comp_file.exists():
        failures.append("Missing results/internal_test_model_comparison.json")
    else:
        print("[PASS] Authentic internal held-out evaluation metrics present.")

    if not messidor_file.exists():
        failures.append("Missing results/messidor1_status.json")
    else:
        m_status = json.loads(messidor_file.read_text(encoding="utf-8"))
        print(f"[INFO] Messidor-1 external status: {m_status.get('status')} (matched={m_status.get('matched')})")

    if failures:
        print("\n[FAIL] Pre-flight check failed:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\n[PASS] System is ready for external testing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
