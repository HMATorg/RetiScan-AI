"""Gate F comprehensive QA tests: threshold boundaries, security edge cases,
repeated inference consistency, PDF leak/disclaimer checks, and session isolation.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from retiscan.explainability import GradCAMExplainer
from retiscan.inference import RetiScanEngine
from retiscan.quality import quality_profile
from retiscan.reporting import create_academic_pdf_report
from retiscan.security import (
    UploadValidationError,
    sanitize_filename,
    validate_upload_bytes,
)


def test_binary_decision_threshold_boundary_cases(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    """Verify exact >= threshold semantics around the model's actual p_dr score."""
    base = engine.predict(synthetic_fundus_png, screening_threshold=0.50)
    p = base.p_dr_uncalibrated

    # At exact p -> Positive (>=)
    at_exact = engine.predict(synthetic_fundus_png, screening_threshold=p)
    assert at_exact.dr_flag is True

    # Slightly above p -> Negative
    above = engine.predict(synthetic_fundus_png, screening_threshold=min(1.0, p + 1e-4))
    assert above.dr_flag is False

    # Slightly below p -> Positive
    below = engine.predict(synthetic_fundus_png, screening_threshold=max(0.0, p - 1e-4))
    assert below.dr_flag is True


def test_repeated_inference_determinism_and_finiteness(engine: RetiScanEngine, synthetic_fundus_jpg: bytes):
    """Verify deterministic, finite outputs across rapid repeated inference calls."""
    results = [engine.predict(synthetic_fundus_jpg) for _ in range(5)]
    first = results[0]
    for res in results[1:]:
        assert res.grade_0_to_4 == first.grade_0_to_4
        assert res.dr_flag == first.dr_flag
        assert res.p_dr_uncalibrated == pytest.approx(first.p_dr_uncalibrated, abs=1e-9)
        for k in ("0", "1", "2", "3", "4"):
            assert np.isfinite(res.grade_probabilities[k])
            assert res.grade_probabilities[k] == pytest.approx(first.grade_probabilities[k], abs=1e-9)


def test_security_decompression_bomb_corrupted_header_and_disguised_format():
    """Verify rejection of 25MP decompression bombs, truncated JPEGs, and disguised GIFs."""
    # 25 MP (> 20 MP limit)
    bomb_buf = BytesIO()
    Image.new("RGB", (5000, 5000), (10, 10, 10)).save(bomb_buf, format="PNG")
    with pytest.raises(UploadValidationError, match="pixel safety limit|decompression bomb"):
        validate_upload_bytes(bomb_buf.getvalue(), filename="bomb_25mp.png")

    # Corrupted JPEG header
    with pytest.raises(UploadValidationError, match="Malformed"):
        validate_upload_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIFCORRUPTED", filename="corrupt.jpg")

    # Disguised GIF with .png extension
    gif_buf = BytesIO()
    Image.new("RGB", (64, 64), (100, 50, 20)).save(gif_buf, format="GIF")
    with pytest.raises(UploadValidationError, match="Unsupported image format"):
        validate_upload_bytes(gif_buf.getvalue(), filename="disguised.png")

    # Path traversal filename sanitization
    assert sanitize_filename("../../Windows/System32/cmd.exe") == "cmd.exe"
    assert sanitize_filename("..\\..\\secret\\file.png") == "file.png"


def test_invalid_image_recovery_does_not_corrupt_engine(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    """After rejecting malformed uploads, valid uploads still run cleanly."""
    with pytest.raises(UploadValidationError):
        validate_upload_bytes(b"corrupt payload", filename="bad.png")

    valid = validate_upload_bytes(synthetic_fundus_png, filename="good.png")
    res = engine.predict(valid.raw_bytes)
    assert 0 <= res.grade_0_to_4 <= 4
    assert sum(res.grade_probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_pdf_contains_mandatory_disclaimers_and_no_local_paths(
    engine: RetiScanEngine, synthetic_fundus_png: bytes
):
    """Verify PDF includes medical/Grad-CAM/IQA/Messidor disclaimers and leaks no local machine paths."""
    val = validate_upload_bytes(synthetic_fundus_png, filename="eye.png")
    pred = engine.predict(val.raw_bytes)
    iqa = quality_profile(val.raw_bytes)
    cam = GradCAMExplainer(engine).explain(val.raw_bytes, target_grade=pred.grade_0_to_4)

    pdf_bytes = create_academic_pdf_report(pred, iqa, val.display_image, cam.overlay_image, "QA-SAFE-01")
    assert len(pdf_bytes) < 2_000_000  # Optimized embedded images keep PDF compact

    reader = PdfReader(BytesIO(pdf_bytes))
    text = "\n".join(p.extract_text() or "" for p in reader.pages)

    assert "RESEARCH PROTOTYPE ONLY" in text
    assert "NOT medically validated lesion localization" in text
    assert "uncalibrated research heuristics" in text
    assert "PENDING" in text
    for forbidden in ("D:\\", "C:\\", "Users\\", "HMAT"):
        assert forbidden not in text


def test_realtime_warmup_and_latency_telemetry(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    """Verify warmup runs cleanly and live inference reports positive finite millisecond latency."""
    warm_ms = engine.warmup()
    assert warm_ms > 0.0 and np.isfinite(warm_ms)
    res = engine.predict(synthetic_fundus_png)
    assert res.inference_ms > 0.0 and np.isfinite(res.inference_ms)
