"""Tests for model checkpoint loading, numerical parity with deploy/, and preprocessing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from retiscan.config import DEFAULT_CHECKPOINT_PATH, EFFICIENTNET_CHECKPOINT_PATH, RESNET50_CHECKPOINT_PATH
from retiscan.inference import CheckpointError, RetiScanEngine
from retiscan.preprocess import PREPROCESS_VERSION, to_tensor


def _load_deploy_predictor():
    """Import the unmodified original deploy/inference.py for numerical parity checks."""
    deploy_dir = str(Path(__file__).resolve().parents[1] / "deploy")
    if deploy_dir not in sys.path:
        sys.path.insert(0, deploy_dir)
    spec = importlib.util.spec_from_file_location("deploy_inference", Path(deploy_dir) / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RetiScanPredictor


def test_checkpoint_loads_with_resnet50_provenance(engine: RetiScanEngine):
    assert engine.provenance.backbone == "resnet50"
    assert engine.provenance.preprocess_version == PREPROCESS_VERSION
    assert engine.provenance.image_size == 256
    assert engine.provenance.use_clahe is True
    assert engine.provenance.external_messidor_in_training is False
    assert set(engine.provenance.training_sources) == {"aptos", "eyepacs"}


def test_real_inference_outputs_valid_probabilities(engine: RetiScanEngine, synthetic_fundus_png: bytes):
    result = engine.predict(synthetic_fundus_png)
    assert 0 <= result.grade_0_to_4 <= 4
    assert result.grade_name in {"No DR", "Mild", "Moderate", "Severe", "Proliferative DR"}
    assert len(result.grade_probabilities) == 5
    prob_sum = sum(result.grade_probabilities.values())
    assert prob_sum == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= result.grade_confidence_uncalibrated <= 1.0
    assert 0.0 <= result.p_dr_uncalibrated <= 1.0
    assert result.dr_flag == (result.p_dr_uncalibrated >= 0.5)
    assert result.screening_threshold == pytest.approx(0.5)
    assert result.preprocessed_image.size == (256, 256)


def test_numerical_parity_with_original_deploy_predictor(engine: RetiScanEngine, synthetic_fundus_jpg: bytes):
    DeployPredictor = _load_deploy_predictor()
    orig = DeployPredictor(model_path=DEFAULT_CHECKPOINT_PATH, device="cpu")
    orig_out = orig.predict(synthetic_fundus_jpg)
    new_out = engine.predict(synthetic_fundus_jpg).to_legacy_dict()

    assert new_out["grade_0_to_4"] == orig_out["grade_0_to_4"]
    assert new_out["grade_name"] == orig_out["grade_name"]
    assert new_out["dr_flag"] == orig_out["dr_flag"]
    assert new_out["grade_confidence_uncalibrated"] == pytest.approx(
        orig_out["grade_confidence_uncalibrated"], abs=1e-6
    )
    assert new_out["p_dr_uncalibrated"] == pytest.approx(
        orig_out["p_dr_uncalibrated"], abs=1e-6
    )
    for k in ("0", "1", "2", "3", "4"):
        assert new_out["grade_probabilities"][k] == pytest.approx(
            orig_out["grade_probabilities"][k], abs=1e-6
        )


def test_preprocessing_parity_with_deploy_preprocess(synthetic_fundus_jpg: bytes):
    deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
    spec = importlib.util.spec_from_file_location("deploy_preprocess", deploy_dir / "preprocess.py")
    deploy_pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy_pre)

    t_orig, arr_orig = deploy_pre.to_tensor(synthetic_fundus_jpg, 256, True)
    t_new, arr_new = to_tensor(synthetic_fundus_jpg, 256, True)

    assert np.array_equal(arr_orig, arr_new)
    assert torch.allclose(t_orig, t_new, atol=1e-7)


def test_efficientnet_checkpoint_also_loads_cleanly():
    eff_engine = RetiScanEngine(model_path=EFFICIENTNET_CHECKPOINT_PATH, device="cpu")
    assert eff_engine.provenance.backbone == "efficientnet_b0"
    assert eff_engine.provenance.preprocess_version == PREPROCESS_VERSION


def test_missing_and_corrupted_checkpoints_handled_gracefully(tmp_path: Path):
    with pytest.raises(CheckpointError, match="not found"):
        RetiScanEngine(model_path=tmp_path / "nonexistent.pt", device="cpu")

    bad_file = tmp_path / "corrupted.pt"
    bad_file.write_bytes(b"not a valid pytorch checkpoint")
    with pytest.raises(CheckpointError, match="Failed to load checkpoint"):
        RetiScanEngine(model_path=bad_file, device="cpu")

    mismatch_ckpt = tmp_path / "wrong_version.pt"
    torch.save({"preprocess_version": "v8_incompatible", "backbone": "resnet50", "state_dict": {}, "config": {}}, mismatch_ckpt)
    with pytest.raises(CheckpointError, match="mismatch"):
        RetiScanEngine(model_path=mismatch_ckpt, device="cpu")
