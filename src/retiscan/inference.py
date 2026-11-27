"""Core model loading and inference engine for RetiScan-AI.

Loads the real pretrained checkpoint with weights_only=True, verifies exact
preprocess_version compatibility, and runs genuine 5-grade + binary DR inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from retiscan.config import (
    BINARY_RESEARCH_THRESHOLD,
    DEFAULT_CHECKPOINT_PATH,
    GRADE_DESCRIPTIONS,
    GRADE_NAMES,
)
from retiscan.model_def import RetinaNet
from retiscan.preprocess import PREPROCESS_VERSION, to_tensor


class CheckpointError(RuntimeError):
    """Raised when a model checkpoint is missing, corrupted, or incompatible."""


@dataclass(frozen=True)
class ModelProvenance:
    """Metadata verified directly from the loaded PyTorch checkpoint."""

    checkpoint_path: str
    checkpoint_name: str
    backbone: str
    preprocess_version: str
    image_size: int
    use_clahe: bool
    val_score: Optional[float]
    training_sources: Tuple[str, ...]
    external_messidor_in_training: bool
    schema: str
    device: str
    checkpoint_sha256: str = ""


@dataclass(frozen=True)
class PredictionResult:
    """Structured output from a single RetiScan-AI forward pass."""

    grade_0_to_4: int
    grade_name: str
    grade_description: str
    grade_confidence_uncalibrated: float
    grade_probabilities: Dict[str, float]
    p_dr_uncalibrated: float
    dr_flag: bool
    screening_threshold: float
    preprocessed_image: Image.Image
    provenance: ModelProvenance
    warning: str
    inference_ms: float = 0.0

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Dictionary matching deploy/inference.py keys for parity verification."""
        return {
            "grade_0_to_4": self.grade_0_to_4,
            "grade_name": self.grade_name,
            "grade_confidence_uncalibrated": self.grade_confidence_uncalibrated,
            "grade_probabilities": dict(self.grade_probabilities),
            "p_dr_uncalibrated": self.p_dr_uncalibrated,
            "dr_flag": self.dr_flag,
            "warning": self.warning,
        }


def select_best_device() -> str:
    """Select the fastest available PyTorch execution device (CUDA -> Apple MPS -> CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RetiScanEngine:
    """Thread-safe inference engine wrapping the real RetiScan-AI checkpoint."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        resolved_device = device or select_best_device()
        self.device = torch.device(resolved_device)
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT_PATH

        if not self.model_path.exists():
            raise CheckpointError(
                f"Model checkpoint not found at '{self.model_path}'. "
                "Verify that deploy/best_model.pt is present."
            )

        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to load checkpoint '{self.model_path.name}' safely "
                f"(file may be corrupted or unsupported): {exc}"
            ) from exc

        if not isinstance(ckpt, dict):
            raise CheckpointError("Invalid checkpoint structure: expected a dictionary.")

        ckpt_preproc = ckpt.get("preprocess_version")
        if ckpt_preproc != PREPROCESS_VERSION:
            raise CheckpointError(
                f"Checkpoint/preprocessor mismatch: checkpoint requires '{ckpt_preproc}', "
                f"but application provides '{PREPROCESS_VERSION}'."
            )

        for required_key in ("backbone", "state_dict", "config"):
            if required_key not in ckpt:
                raise CheckpointError(f"Corrupted checkpoint: missing required key '{required_key}'.")

        self.config: Dict[str, Any] = dict(ckpt["config"])
        backbone = str(ckpt["backbone"])

        try:
            self.model = RetinaNet(backbone=backbone, pretrained=False).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"], strict=True)
            self.model.eval()
        except Exception as exc:
            raise CheckpointError(
                f"Failed to instantiate or load weights for backbone '{backbone}': {exc}"
            ) from exc

        h = hashlib.sha256()
        with self.model_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        ckpt_sha = h.hexdigest()

        self.provenance = ModelProvenance(
            checkpoint_path=str(self.model_path),
            checkpoint_name=self.model_path.name,
            backbone=backbone,
            preprocess_version=str(ckpt_preproc),
            image_size=int(self.config.get("image_size", 256)),
            use_clahe=bool(self.config.get("use_clahe", True)),
            val_score=float(ckpt["val_score"]) if ckpt.get("val_score") is not None else None,
            training_sources=tuple(ckpt.get("training_sources", ("aptos", "eyepacs"))),
            external_messidor_in_training=bool(ckpt.get("external_messidor_in_training", False)),
            schema=str(ckpt.get("schema", "unknown")),
            device=str(self.device),
            checkpoint_sha256=ckpt_sha,
        )

    def preprocess(self, image: Any) -> Tuple[torch.Tensor, np.ndarray]:
        """Run exact canonical preprocessing matching checkpoint config."""
        return to_tensor(
            image,
            size=self.provenance.image_size,
            use_clahe=self.provenance.use_clahe,
        )

    def warmup(self) -> float:
        """Run a single dummy forward pass to warm up PyTorch kernels for low-latency realtime inference."""
        t0 = time.perf_counter()
        dummy = torch.zeros(
            (1, 3, self.provenance.image_size, self.provenance.image_size),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            _ = self.model(dummy)
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def predict(
        self,
        image: Any,
        screening_threshold: float = BINARY_RESEARCH_THRESHOLD,
    ) -> PredictionResult:
        """Run real 5-grade and binary DR inference on an image or raw bytes."""
        t0 = time.perf_counter()
        tensor, ready_rgb = self.preprocess(image)
        with torch.inference_mode():
            outputs = self.model(tensor.unsqueeze(0).to(self.device))

        probs = outputs["grade5"].softmax(dim=1)[0].cpu().numpy()
        p_dr = float(outputs["binary"].sigmoid()[0].item())
        grade_idx = int(probs.argmax())
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PredictionResult(
            grade_0_to_4=grade_idx,
            grade_name=GRADE_NAMES[grade_idx],
            grade_description=GRADE_DESCRIPTIONS[grade_idx],
            grade_confidence_uncalibrated=float(probs[grade_idx]),
            grade_probabilities={str(i): float(p) for i, p in enumerate(probs)},
            p_dr_uncalibrated=p_dr,
            dr_flag=bool(p_dr >= screening_threshold),
            screening_threshold=float(screening_threshold),
            preprocessed_image=Image.fromarray(ready_rgb),
            provenance=self.provenance,
            warning="Research prototype; no clinical validation, calibration or diagnostic authorization.",
            inference_ms=elapsed_ms,
        )
