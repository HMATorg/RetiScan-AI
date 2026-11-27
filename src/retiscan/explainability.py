"""Grad-CAM explainability module for RetiScan-AI.

Runs real Grad-CAM against the loaded RetinaNet checkpoint's final convolutional
block (encoder.layer4[-1] for ResNet50). Model attention is NOT medically
validated lesion localization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from retiscan.config import GRADCAM_DISCLAIMER, GRADE_NAMES
from retiscan.inference import RetiScanEngine
from retiscan.model_def import GradeHeadView


@dataclass(frozen=True)
class GradCAMResult:
    """Grad-CAM attribution output tied to a specific image and predicted grade."""

    overlay_image: Image.Image
    preprocessed_image: Image.Image
    heatmap_array: np.ndarray
    target_grade: int
    target_grade_name: str
    target_layer_name: str
    disclaimer: str


class GradCAMExplainer:
    """Computes Grad-CAM attributions using the real loaded RetiScanEngine model."""

    def __init__(self, engine: RetiScanEngine):
        self.engine = engine

    def explain(
        self,
        image: Any,
        target_grade: Optional[int] = None,
    ) -> GradCAMResult:
        """Generate Grad-CAM heatmap overlay for the given image and target grade.

        If target_grade is None, uses the model's own argmax predicted grade for
        the exact same preprocessed input tensor.
        """
        tensor, prepared_rgb = self.engine.preprocess(image)
        input_batch = tensor.unsqueeze(0).to(self.engine.device)
        view = GradeHeadView(self.engine.model)

        if target_grade is None:
            with torch.no_grad():
                target_idx = int(view(input_batch).argmax(dim=1).item())
        else:
            target_idx = int(target_grade)
            if not 0 <= target_idx <= 4:
                raise ValueError(f"target_grade must be between 0 and 4, got {target_idx}")

        target_layer = self.engine.model.cam_layer
        with GradCAM(model=view, target_layers=[target_layer]) as cam:
            grayscale_cam = cam(
                input_tensor=input_batch,
                targets=[ClassifierOutputTarget(target_idx)],
            )[0]

        rgb_float = prepared_rgb.astype(np.float32) / 255.0
        overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

        layer_desc = (
            "encoder.layer4[-1]"
            if self.engine.provenance.backbone == "resnet50"
            else "encoder.features[-1]"
        )

        return GradCAMResult(
            overlay_image=Image.fromarray(overlay_rgb),
            preprocessed_image=Image.fromarray(prepared_rgb),
            heatmap_array=grayscale_cam,
            target_grade=target_idx,
            target_grade_name=GRADE_NAMES[target_idx],
            target_layer_name=layer_desc,
            disclaimer=GRADCAM_DISCLAIMER,
        )
