"""Research-only fundus Image Quality Assessment (IQA) profiling.

Thresholds match deploy/quality.py exactly. They are uncalibrated heuristics
for informational profiling only and must never be presented as clinically
validated image-quality criteria or used to certify images.
"""

from typing import Any, Dict, List

import cv2
import numpy as np

from retiscan.config import IQA_DISCLAIMER
from retiscan.preprocess import crop_retina, open_rgb

# Exact heuristic thresholds from deploy/quality.py
BRIGHTNESS_LOW_THRESHOLD = 25.0
BRIGHTNESS_HIGH_THRESHOLD = 215.0
CONTRAST_LOW_THRESHOLD = 18.0
SHARPNESS_LOW_THRESHOLD = 35.0
FOREGROUND_LOW_THRESHOLD = 0.06


def quality_profile(image: Any) -> Dict[str, Any]:
    """Compute uncalibrated research IQA heuristics for a retinal image.

    Returns exact keys from deploy/quality.py plus a disclaimer note.
    Never hard-rejects images.
    """
    rgb = open_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crop = crop_retina(rgb)
    gray_c = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    brightness = float(np.median(gray_c))
    contrast = float(np.std(gray_c))
    lap_var = float(cv2.Laplacian(gray_c, cv2.CV_64F).var())
    foreground = float((gray > 12).mean())

    warnings: List[str] = []
    if brightness < BRIGHTNESS_LOW_THRESHOLD:
        warnings.append("Very dark image (heuristic)")
    if brightness > BRIGHTNESS_HIGH_THRESHOLD:
        warnings.append("Very bright image (heuristic)")
    if contrast < CONTRAST_LOW_THRESHOLD:
        warnings.append("Low contrast (heuristic)")
    if lap_var < SHARPNESS_LOW_THRESHOLD:
        warnings.append("Low sharpness (heuristic)")
    if foreground < FOREGROUND_LOW_THRESHOLD:
        warnings.append("Low visible image coverage / possible non-retinal upload")

    return {
        "median_brightness": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "laplacian_variance": round(lap_var, 2),
        "foreground_fraction": round(foreground, 3),
        "heuristic_warnings": warnings,
        "status": "UNVALIDATED: informational only; no automatic rejection",
        "disclaimer": IQA_DISCLAIMER,
    }


def describe_iqa_metrics(profile: Dict[str, Any]) -> List[Dict[str, str]]:
    """Format IQA heuristic measurements into a display-ready breakdown."""
    b = profile["median_brightness"]
    c = profile["contrast_std"]
    s = profile["laplacian_variance"]
    f = profile["foreground_fraction"]

    return [
        {
            "Metric": "Illumination (Median Brightness)",
            "Value": f"{b:.2f} / 255",
            "Heuristic Range": f"{BRIGHTNESS_LOW_THRESHOLD:.0f} – {BRIGHTNESS_HIGH_THRESHOLD:.0f}",
            "Observation": (
                "Suspiciously dark (heuristic)"
                if b < BRIGHTNESS_LOW_THRESHOLD
                else "Suspiciously bright (heuristic)"
                if b > BRIGHTNESS_HIGH_THRESHOLD
                else "Within heuristic range (not clinically validated)"
            ),
        },
        {
            "Metric": "Contrast (Grayscale Std Dev)",
            "Value": f"{c:.2f}",
            "Heuristic Range": f">= {CONTRAST_LOW_THRESHOLD:.0f}",
            "Observation": (
                "Low contrast (heuristic)"
                if c < CONTRAST_LOW_THRESHOLD
                else "Within heuristic range (not clinically validated)"
            ),
        },
        {
            "Metric": "Sharpness / Blur (Laplacian Variance)",
            "Value": f"{s:.2f}",
            "Heuristic Range": f">= {SHARPNESS_LOW_THRESHOLD:.0f}",
            "Observation": (
                "Low sharpness / potential blur (heuristic)"
                if s < SHARPNESS_LOW_THRESHOLD
                else "Within heuristic range (not clinically validated)"
            ),
        },
        {
            "Metric": "Visible Retinal Field Coverage",
            "Value": f"{f:.1%}",
            "Heuristic Range": f">= {FOREGROUND_LOW_THRESHOLD:.0%}",
            "Observation": (
                "Low visible field / possible non-retinal image (heuristic)"
                if f < FOREGROUND_LOW_THRESHOLD
                else "Within heuristic range (not clinically validated)"
            ),
        },
    ]
