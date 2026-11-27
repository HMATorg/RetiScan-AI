"""Tests for the external Messidor-1 evaluation pipeline (using isolated tmp_path fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from retiscan.config import RESULTS_DIR
from retiscan.external_eval import (
    index_messidor1_directory,
    run_messidor1_external_evaluation,
)
from conftest import make_synthetic_fundus_bytes


def test_messidor1_external_eval_pipeline_on_isolated_mock_dir(tmp_path: Path):
    """Verify indexing, binary mapping, real inference, and output export without touching results/."""
    messidor_dir = tmp_path / "mock_messidor1"
    messidor_dir.mkdir()

    # Create 4 synthetic TIFF fundus images (2 grade 0, 1 grade 1, 1 grade 3)
    samples = [
        ("20051020_43808_0100_PP.tif", 0, 120),
        ("20051020_43832_0100_PP.tif", 0, 110),
        ("20051020_43882_0100_PP.tif", 1, 95),
        ("20051020_43906_0100_PP.tif", 3, 130),
    ]
    rows = []
    for fname, grade, bright in samples:
        (messidor_dir / fname).write_bytes(
            make_synthetic_fundus_bytes((256, 256), fmt="TIFF", brightness=bright)
        )
        rows.append({"Image name": fname, "Retinopathy grade": grade})

    pd.DataFrame(rows).to_csv(messidor_dir / "Annotation_Base11.csv", index=False)

    idx = index_messidor1_directory(messidor_dir)
    assert idx.images_indexed == 4
    assert idx.annotation_rows == 4
    assert len(idx.matched_records) == 4
    assert idx.matched_records["binary_label"].tolist() == [0, 0, 1, 1]

    out_dir = tmp_path / "external_out"
    metrics = run_messidor1_external_evaluation(
        messidor_root=messidor_dir,
        output_dir=out_dir,
        device="cpu",
    )

    assert metrics["evaluation_type"] == "EXTERNAL_UNSEEN_MESSIDOR_1_BINARY"
    assert metrics["backbone"] == "resnet50"
    assert metrics["n"] == 4
    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == 4
    assert metrics["external_messidor_in_training"] is False
    assert (out_dir / "EXTERNAL_MESSIDOR1_resnet50_metrics.json").exists()
    assert (out_dir / "EXTERNAL_MESSIDOR1_resnet50_predictions.csv").exists()
    assert (out_dir / "messidor1_external_run_status.json").exists()

    # Confirm authentic archived Messidor-1 status remains untouched and PENDING
    real_status = json.loads((RESULTS_DIR / "messidor1_status.json").read_text(encoding="utf-8"))
    assert real_status["status"] == "PENDING_OFFICIAL_MESSIDOR_1"
    assert real_status["matched"] == 0


def test_messidor1_indexer_rejects_missing_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        index_messidor1_directory(tmp_path / "does_not_exist")
