"""Pytest fixtures and path setup for RetiScan-AI test suite."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
DEPLOY_DIR = ROOT_DIR / "deploy"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def make_synthetic_fundus_bytes(
    size: tuple[int, int] = (512, 512),
    fmt: str = "PNG",
    brightness: int = 120,
    with_texture: bool = True,
) -> bytes:
    """Create a synthetic fundus-like retinal disc image in memory for testing."""
    w, h = size
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    margin = int(min(w, h) * 0.08)
    # Fundus orange-red circular disc
    r = min(255, int(brightness * 1.4))
    g = min(255, int(brightness * 0.7))
    b = min(255, int(brightness * 0.35))
    draw.ellipse([margin, margin, w - margin, h - margin], fill=(r, g, b))
    # Bright optic disc
    cx, cy = int(w * 0.35), int(h * 0.48)
    rad = max(8, int(min(w, h) * 0.07))
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(min(255, r + 60), min(255, g + 80), min(255, b + 60)))
    if with_texture:
        # Simulated vascular arcs for realistic sharpness / Laplacian variance
        for offset in (-40, -15, 15, 45):
            draw.line(
                [(cx, cy), (int(w * 0.65), cy + offset), (int(w * 0.8), cy + offset * 2)],
                fill=(max(0, r - 60), max(0, g - 45), max(0, b - 25)),
                width=max(2, w // 160),
            )
        rng = np.random.default_rng(42)
        arr = np.asarray(img, dtype=np.int16)
        mask = arr.sum(axis=2) > 20
        noise = rng.integers(-12, 13, size=arr.shape)
        arr[mask] = np.clip(arr[mask] + noise[mask], 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))

    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="session")
def synthetic_fundus_png() -> bytes:
    return make_synthetic_fundus_bytes(size=(512, 512), fmt="PNG")


@pytest.fixture(scope="session")
def synthetic_fundus_jpg() -> bytes:
    return make_synthetic_fundus_bytes(size=(640, 480), fmt="JPEG")


@pytest.fixture(scope="session")
def engine():
    from retiscan.inference import RetiScanEngine
    return RetiScanEngine(device="cpu")
