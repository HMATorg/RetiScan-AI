"""Canonical RetiScan-AI preprocessing pipeline.

Mathematically identical to deploy/preprocess.py
(PREPROCESS_VERSION = 'v11_colab_fastdecode_crop512_resizefirst_clahe2').
Do NOT alter operation order, interpolation modes, padding, CLAHE parameters,
or ImageNet normalization statistics.
"""

from io import BytesIO
from typing import Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PREPROCESS_VERSION = "v11_colab_fastdecode_crop512_resizefirst_clahe2"


def open_rgb(value) -> np.ndarray:
    """Matching training/inference decoding: reduce huge inputs before pixel operations.

    JPEG draft decoding reduces resolution at decoder level. The same function is
    used for cached training and live inference.
    """
    if isinstance(value, (bytes, bytearray)):
        return open_rgb(Image.open(BytesIO(value)))
    if isinstance(value, str) or hasattr(value, "__fspath__"):
        with Image.open(value) as im:
            if im.format in ("JPEG", "JPG") and max(im.size) > 1600:
                im.draft("RGB", (1400, 1400))
            im = ImageOps.exif_transpose(im)
            im.thumbnail((1400, 1400), Image.Resampling.BILINEAR)
            return np.asarray(im.convert("RGB"))
    if isinstance(value, Image.Image):
        if value.format in ("JPEG", "JPG") and max(value.size) > 1600:
            value.draft("RGB", (1400, 1400))
        im = ImageOps.exif_transpose(value)
        im.thumbnail((1400, 1400), Image.Resampling.BILINEAR)
        return np.asarray(im.convert("RGB"))
    if hasattr(value, "seek"):
        value.seek(0)
        return open_rgb(Image.open(value))
    arr = np.asarray(value)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected RGB image")
    im = Image.fromarray(arr.astype(np.uint8))
    im.thumbnail((1400, 1400), Image.Resampling.BILINEAR)
    return np.asarray(im)


def crop_retina(rgb: np.ndarray, threshold: int = 12) -> np.ndarray:
    """Find border on <=512px grayscale proxy; crop original pixels with mapped coordinates."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 1:
        proxy = cv2.resize(
            rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        proxy = rgb
    gray = cv2.cvtColor(proxy, cv2.COLOR_RGB2GRAY)
    mask = (gray > threshold).astype("uint8")
    coords = cv2.findNonZero(mask)
    if coords is None or cv2.countNonZero(mask) < 0.03 * gray.size:
        return rgb
    x, y, pw, ph = cv2.boundingRect(coords)
    f_x = w / gray.shape[1]
    f_y = h / gray.shape[0]
    pad = int(max(h, w) * 0.025)
    x0 = max(0, int(x * f_x) - pad)
    x1 = min(w, int(np.ceil((x + pw) * f_x)) + pad)
    y0 = max(0, int(y * f_y) - pad)
    y1 = min(h, int(np.ceil((y + ph) * f_y)) + pad)
    if x1 <= x0 or y1 <= y0:
        return rgb
    return rgb[y0:y1, x0:x1]


def preprocess_rgb(rgb: np.ndarray, size: int = 256, use_clahe: bool = True) -> np.ndarray:
    """Crop retinal border, letterbox-resize to square, and apply LAB CLAHE."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB image expected")
    rgb = crop_retina(rgb)
    h, w = rgb.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Empty retinal crop")
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    scaled = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas[y : y + nh, x : x + nw] = scaled
    if use_clahe:
        lab = cv2.cvtColor(canvas, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        canvas = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return canvas


def to_tensor(
    image: Union[bytes, str, Image.Image, np.ndarray],
    size: int = 256,
    use_clahe: bool = True,
) -> Tuple["torch.Tensor", np.ndarray]:
    """Decode, preprocess, and convert an image to normalized PyTorch tensor + uint8 RGB preview."""
    ready = preprocess_rgb(open_rgb(image), size, use_clahe)
    tensor = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])(Image.fromarray(ready))
    return tensor, ready
