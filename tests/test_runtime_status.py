"""Gate 4.1 automated tests for the data-driven runtime status engine."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from conftest import make_synthetic_fundus_bytes
from retiscan.config import DEFAULT_CHECKPOINT_PATH, RESULTS_DIR
from retiscan.inference import RetiScanEngine
from retiscan.runtime_status import (
    DEFAULT_MESSIDOR_ZIP,
    build_system_runtime_status,
    evaluate_device_status,
    evaluate_messidor_status,
    evaluate_model_status,
    evaluate_research_evidence_status,
)


def test_checkpoint_metadata_detection_with_sha256(engine: RetiScanEngine):
    status = evaluate_model_status(DEFAULT_CHECKPOINT_PATH, engine=engine)
    assert status.state == "VERIFIED"
    assert status.metadata["backbone"] == "resnet50"
    assert status.metadata["checkpoint_name"] == "best_model.pt"
    assert status.metadata["checkpoint_sha256"].startswith("8b017dfc95f8d8a9")
    assert status.metadata["grade_count"] == 5
    assert status.metadata["binary_threshold"] == pytest.approx(0.50)
    assert status.metadata["loaded"] is True


def test_missing_and_corrupted_checkpoint_status(tmp_path: Path):
    missing = evaluate_model_status(tmp_path / "missing.pt")
    assert missing.state == "VALIDATION_FAILED"
    assert missing.metadata["loaded"] is False

    corrupt = tmp_path / "bad.pt"
    corrupt.write_bytes(b"corrupted-checkpoint-bytes")
    bad_status = evaluate_model_status(corrupt)
    assert bad_status.state == "VALIDATION_FAILED"
    assert bad_status.metadata["loaded"] is False


def test_dynamic_cpu_and_mocked_cuda_device_detection():
    dev = evaluate_device_status()
    assert dev.state == "VERIFIED"
    assert dev.metadata["device"] in {"cpu", "cuda"}

    with patch("retiscan.runtime_status.torch.cuda.is_available", return_value=True), patch(
        "retiscan.runtime_status.torch.cuda.get_device_name", return_value="NVIDIA L4"
    ):
        cuda_dev = evaluate_device_status()
        assert cuda_dev.state == "VERIFIED"
        assert cuda_dev.metadata["device"] == "cuda"
        assert "NVIDIA L4" in cuda_dev.display_label


def test_messidor_missing_dataset_returns_not_configured(tmp_path: Path):
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "messidor1_status.json").write_text(
        json.dumps({"status": "PENDING_OFFICIAL_MESSIDOR_1", "matched": 0, "reason": "Not supplied"}),
        encoding="utf-8",
    )
    status = evaluate_messidor_status(
        results_dir=res_dir,
        messidor_zip_path=tmp_path / "nonexistent.zip",
        messidor_dir_path=None,
    )
    assert status.state == "NOT_CONFIGURED"
    assert status.missing_requirements


def test_messidor_images_without_labels_returns_images_only(tmp_path: Path):
    # 1. Verify against real workspace Messidor-1.zip if present
    if DEFAULT_MESSIDOR_ZIP.exists():
        real_status = evaluate_messidor_status(
            results_dir=RESULTS_DIR,
            messidor_zip_path=DEFAULT_MESSIDOR_ZIP,
        )
        assert real_status.state == "IMAGES_ONLY"
        assert real_status.display_label == "Messidor-1 — Images Available; Ground Truth Missing"

    # 2. Verify against isolated directory with images only
    img_dir = tmp_path / "messidor_imgs_only"
    img_dir.mkdir()
    (img_dir / "sample1.png").write_bytes(make_synthetic_fundus_bytes((128, 128), "PNG"))
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    dir_status = evaluate_messidor_status(
        results_dir=res_dir,
        messidor_zip_path=None,
        messidor_dir_path=img_dir,
    )
    assert dir_status.state == "IMAGES_ONLY"
    assert dir_status.display_label == "Messidor-1 — Images Available; Ground Truth Missing"


def test_messidor_genuine_matched_labels_returns_labels_verified(tmp_path: Path):
    mdir = tmp_path / "messidor_labeled"
    mdir.mkdir()
    (mdir / "20051020_43808_0100_PP.tif").write_bytes(make_synthetic_fundus_bytes((128, 128), "TIFF"))
    pd.DataFrame([{"Image name": "20051020_43808_0100_PP.tif", "Retinopathy grade": 2}]).to_csv(
        mdir / "Annotation_Base11.csv", index=False
    )
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    status = evaluate_messidor_status(
        results_dir=res_dir,
        messidor_zip_path=None,
        messidor_dir_path=mdir,
    )
    assert status.state == "LABELS_VERIFIED"
    assert status.metadata["matched"] == 1


def test_messidor_evaluation_complete_loading_and_invalid_rejection(tmp_path: Path):
    res_dir = tmp_path / "res_ok"
    res_dir.mkdir()
    (res_dir / "EXTERNAL_MESSIDOR1_resnet50_metrics.json").write_text(
        json.dumps(
            {
                "n": 1200,
                "binary_accuracy": 0.85,
                "sensitivity": 0.84,
                "specificity": 0.86,
                "tn": 500,
                "fp": 80,
                "fn": 100,
                "tp": 520,
                "external_messidor_in_training": False,
                "evaluated_at_utc": "2026-11-22T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    ok_status = evaluate_messidor_status(results_dir=res_dir, messidor_zip_path=None)
    assert ok_status.state == "EVALUATION_COMPLETE"
    assert "n=1200" in ok_status.display_label

    # Corrupted external metrics JSON -> VALIDATION_FAILED
    res_bad = tmp_path / "res_bad"
    res_bad.mkdir()
    (res_bad / "EXTERNAL_MESSIDOR1_resnet50_metrics.json").write_text("{corrupt json", encoding="utf-8")
    bad_status = evaluate_messidor_status(results_dir=res_bad, messidor_zip_path=None)
    assert bad_status.state == "VALIDATION_FAILED"


def test_corrupted_research_metadata_detected(tmp_path: Path):
    res_dir = tmp_path / "corrupt_res"
    res_dir.mkdir()
    (res_dir / "internal_test_model_comparison.json").write_text("{not valid json", encoding="utf-8")
    status = evaluate_research_evidence_status(
        results_dir=res_dir,
        models_dir=tmp_path,
        train_config_path=tmp_path / "train_config.json",
    )
    assert status.state == "VALIDATION_FAILED"


def test_dynamic_system_runtime_status_consistency(engine: RetiScanEngine):
    sys_status = build_system_runtime_status(checkpoint_path=DEFAULT_CHECKPOINT_PATH, engine=engine)
    assert sys_status.model.state == "VERIFIED"
    assert sys_status.device.state == "VERIFIED"
    assert sys_status.research.state == "VERIFIED"
    assert sys_status.iqa.state == "VERIFIED"
    assert sys_status.iqa.metadata["self_check_passed"] is True
    assert sys_status.messidor.state in {"IMAGES_ONLY", "NOT_CONFIGURED"}
    assert len(sys_status.as_list()) == 6
