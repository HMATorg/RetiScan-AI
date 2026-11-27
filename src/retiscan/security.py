"""Upload validation, security controls, and opt-in anonymous local history."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from retiscan.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_PIL_FORMATS,
    LOCAL_HISTORY_FILE,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIMENSION,
)

# Guard Pillow globally against decompression bombs
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails security or image integrity checks."""


@dataclass(frozen=True)
class ValidatedUpload:
    """Container for a validated uploaded retinal image."""

    raw_bytes: bytes
    display_image: Image.Image
    original_format: str
    width: int
    height: int
    size_bytes: int
    safe_filename: str


def sanitize_filename(filename: Optional[str]) -> str:
    """Strip path components and unsafe characters from a filename."""
    if not filename:
        return "uploaded_image"
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:100] or "uploaded_image"


def validate_upload_bytes(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> ValidatedUpload:
    """Validate uploaded bytes for size, extension, format, dimensions, and integrity.

    Raises UploadValidationError on any malformed, unsupported, or oversized input.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise UploadValidationError("Uploaded file is empty.")

    size_bytes = len(raw_bytes)
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"File exceeds the maximum allowed size of {max_mb:.1f} MB "
            f"(received {size_bytes / (1024 * 1024):.2f} MB)."
        )

    safe_name = sanitize_filename(filename)
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise UploadValidationError(
                f"Unsupported file extension '{ext}'. Allowed formats: JPG, JPEG, PNG, TIF, TIFF."
            )

    # First pass: verify image header and structure without decoding full pixels
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise UploadValidationError(
                    f"Unsupported image format '{fmt or 'UNKNOWN'}'. Allowed formats: JPEG, PNG, TIFF."
                )
            width, height = probe.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise UploadValidationError(
                    f"Image dimensions ({width}x{height}) are too small "
                    f"(minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels)."
                )
            if width * height > max_pixels:
                raise UploadValidationError(
                    f"Image resolution ({width}x{height} = {width * height:,} pixels) "
                    f"exceeds the {max_pixels:,} pixel safety limit."
                )
            probe.verify()
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError(f"Image rejected as potential decompression bomb: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UploadValidationError(f"Malformed or unreadable image file: {exc}") from exc

    # Second pass: safely decode to RGB for display (EXIF-transposed)
    try:
        with Image.open(BytesIO(raw_bytes)) as raw_im:
            display_image = ImageOps.exif_transpose(raw_im).convert("RGB")
            disp_w, disp_h = display_image.size
            if disp_w * disp_h > max_pixels:
                raise UploadValidationError(
                    f"Decoded image resolution ({disp_w}x{disp_h}) exceeds pixel safety limit."
                )
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError(f"Could not decode image pixels safely: {exc}") from exc

    return ValidatedUpload(
        raw_bytes=bytes(raw_bytes),
        display_image=display_image,
        original_format=fmt,
        width=disp_w,
        height=disp_h,
        size_bytes=size_bytes,
        safe_filename=safe_name,
    )


class LocalHistoryStore:
    """Opt-in anonymous local analysis history (metadata only, never stores images or PII)."""

    def __init__(self, history_path: Path = LOCAL_HISTORY_FILE):
        self.history_path = Path(history_path)

    def load(self) -> List[Dict[str, Any]]:
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def append(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Save an anonymized summary entry (no raw image bytes, no patient identity)."""
        entries = self.load()
        entry = {
            "id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "case_reference": str(record.get("case_reference", "Anonymous case"))[:64],
            "grade_0_to_4": int(record["grade_0_to_4"]),
            "grade_name": str(record["grade_name"]),
            "grade_confidence_uncalibrated": round(float(record["grade_confidence_uncalibrated"]), 4),
            "p_dr_uncalibrated": round(float(record["p_dr_uncalibrated"]), 4),
            "dr_flag": bool(record["dr_flag"]),
            "iqa_warning_count": int(record.get("iqa_warning_count", 0)),
            "model_backbone": str(record.get("model_backbone", "resnet50")),
        }
        entries.insert(0, entry)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(json.dumps(entries[:100], indent=2), encoding="utf-8")
        return entries

    def delete_entry(self, entry_id: str) -> List[Dict[str, Any]]:
        entries = [e for e in self.load() if e.get("id") != entry_id]
        if self.history_path.exists():
            self.history_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        return entries

    def clear(self) -> None:
        if self.history_path.exists():
            self.history_path.unlink()
