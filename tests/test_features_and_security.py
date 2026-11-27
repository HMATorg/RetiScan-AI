"""Tests for IQA heuristics, Grad-CAM explainability, PDF reporting, security, and research data."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from retiscan.explainability import GradCAMExplainer
from retiscan.inference import RetiScanEngine
from retiscan.quality import describe_iqa_metrics, quality_profile
from retiscan.reporting import create_academic_pdf_report
from retiscan.research_data import (
    build_model_comparison_table,
    load_research_artifacts,
    parse_iqa_cohort_summary,
)
from retiscan.security import (
    LocalHistoryStore,
    UploadValidationError,
    validate_upload_bytes,
)


def test_iqa_heuristics_detect_dark_and_low_contrast_images():
    dark = Image.new("RGB", (256, 256), (5, 5, 5))
    buf = BytesIO()
    dark.save(buf, format="PNG")
    profile = quality_profile(buf.getvalue())

    assert "Very dark image (heuristic)" in profile["heuristic_warnings"]
    assert "Low contrast (heuristic)" in profile["heuristic_warnings"]
    assert "Low sharpness (heuristic)" in profile["heuristic_warnings"]
    assert "Low visible image coverage" in " ".join(profile["heuristic_warnings"])
    assert "UNVALIDATED" in profile["status"]
    rows = describe_iqa_metrics(profile)
    assert len(rows) == 4


def test_gradcam_runs_on_real_resnet50(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    pred = engine.predict(synthetic_fundus_png)
    explainer = GradCAMExplainer(engine)
    cam_res = explainer.explain(synthetic_fundus_png, target_grade=pred.grade_0_to_4)

    assert cam_res.overlay_image.size == (256, 256)
    assert cam_res.target_grade == pred.grade_0_to_4
    assert cam_res.target_layer_name == "encoder.layer4[-1]"
    assert cam_res.heatmap_array.shape == (256, 256)
    assert np.isfinite(cam_res.heatmap_array).all()
    assert "NOT medically validated lesion localization" in cam_res.disclaimer


def test_pdf_report_generation_and_content(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    validated = validate_upload_bytes(synthetic_fundus_png, filename="sample_eye.png")
    quality = quality_profile(validated.raw_bytes)
    pred = engine.predict(validated.raw_bytes)
    cam_res = GradCAMExplainer(engine).explain(validated.raw_bytes, target_grade=pred.grade_0_to_4)

    pdf_bytes = create_academic_pdf_report(
        prediction=pred,
        quality=quality,
        original_image=validated.display_image,
        heatmap_image=cam_res.overlay_image,
        case_reference="FYP-TEST-001",
    )

    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "RetiScan-AI" in full_text
    assert "RESEARCH PROTOTYPE ONLY" in full_text
    assert "FYP-TEST-001" in full_text
    assert "resnet50" in full_text
    assert "PENDING" in full_text


def test_security_rejects_invalid_and_oversized_uploads():
    # Empty
    with pytest.raises(UploadValidationError, match="empty"):
        validate_upload_bytes(b"", filename="empty.png")

    # Oversized (> max_bytes)
    with pytest.raises(UploadValidationError, match="maximum allowed size"):
        validate_upload_bytes(b"0" * 2048, filename="huge.jpg", max_bytes=1024)

    # Disallowed extension
    with pytest.raises(UploadValidationError, match="Unsupported file extension"):
        validate_upload_bytes(b"hello", filename="script.py")

    # Malformed bytes masquerading as PNG
    with pytest.raises(UploadValidationError, match="Malformed"):
        validate_upload_bytes(b"not-an-image-payload", filename="fake.png")

    # Too small image
    tiny = BytesIO()
    Image.new("RGB", (8, 8), (100, 50, 20)).save(tiny, format="PNG")
    with pytest.raises(UploadValidationError, match="too small"):
        validate_upload_bytes(tiny.getvalue(), filename="tiny.png")


def test_local_history_store_opt_in_and_deletion(tmp_path: Path):
    store = LocalHistoryStore(history_path=tmp_path / "hist.json")
    assert store.load() == []

    entries = store.append(
        {
            "case_reference": "Case-A",
            "grade_0_to_4": 2,
            "grade_name": "Moderate",
            "grade_confidence_uncalibrated": 0.85,
            "p_dr_uncalibrated": 0.92,
            "dr_flag": True,
            "iqa_warning_count": 0,
            "model_backbone": "resnet50",
        }
    )
    assert len(entries) == 1
    assert entries[0]["case_reference"] == "Case-A"

    store.clear()
    assert store.load() == []


def test_authentic_research_artifacts_and_messidor_pending():
    artifacts = load_research_artifacts()
    assert artifacts.messidor1_status["status"] == "PENDING_OFFICIAL_MESSIDOR_1"
    assert artifacts.messidor1_status["matched"] == 0

    comp_df = build_model_comparison_table(artifacts.internal_test_comparison)
    assert len(comp_df) == 4  # ResNet50 & EfficientNet-B0 x APTOS & EyePACS
    assert set(comp_df["Model"]) == {"ResNet50 (Selected)", "EfficientNet-B0 (Baseline)"}

    iqa_df = parse_iqa_cohort_summary(artifacts.iqa_profiles)
    assert not iqa_df.empty
    assert len(artifacts.figure_paths) >= 4
