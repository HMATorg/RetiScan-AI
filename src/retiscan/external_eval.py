"""Authentic external binary evaluation runner for unseen Messidor-1 cohorts.

Designed for offline execution once authorized original Messidor-1 fundus images
and annotation workbooks (.xls, .xlsx, or .csv) are supplied. Never fabricates
metrics, retrains weights, or tunes thresholds on external data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from retiscan.config import BINARY_RESEARCH_THRESHOLD, DEFAULT_CHECKPOINT_PATH
from retiscan.inference import RetiScanEngine

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
ANNOTATION_EXTENSIONS = {".csv", ".xls", ".xlsx"}


@dataclass(frozen=True)
class MessidorIndex:
    """Indexed summary of a supplied Messidor-1 directory."""

    root: Path
    images_indexed: int
    annotation_files: Tuple[str, ...]
    annotation_rows: int
    matched_records: pd.DataFrame


def _find_column(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lowered = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _load_annotation_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported annotation file format: {path.suffix}")


def index_messidor1_directory(messidor_root: Path) -> MessidorIndex:
    """Discover images and annotation workbooks under a supplied Messidor-1 directory."""
    root = Path(messidor_root)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Messidor-1 directory not found: {root}")

    image_map: Dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[p.name.lower()] = p
            image_map[p.stem.lower()] = p

    ann_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ANNOTATION_EXTENSIONS
    )

    matched_rows: List[Dict[str, Any]] = []
    total_ann_rows = 0

    for ann_path in ann_files:
        df = _load_annotation_table(ann_path)
        img_col = _find_column(
            list(df.columns),
            ("image name", "image_name", "filename", "image", "image_id"),
        )
        grade_col = _find_column(
            list(df.columns),
            ("retinopathy grade", "retinopathy_grade", "dr_grade", "grade", "label"),
        )
        if img_col is None or grade_col is None:
            continue

        total_ann_rows += len(df)
        for _, row in df.iterrows():
            raw_name = str(row[img_col]).strip()
            if not raw_name or raw_name.lower() == "nan":
                continue
            try:
                grade = int(float(row[grade_col]))
            except (TypeError, ValueError):
                continue

            img_path = image_map.get(raw_name.lower()) or image_map.get(Path(raw_name).stem.lower())
            if img_path is None:
                continue

            matched_rows.append(
                {
                    "image_name": raw_name,
                    "image_path": str(img_path),
                    "annotation_file": ann_path.name,
                    "messidor_grade": grade,
                    "binary_label": int(grade > 0),
                }
            )

    matched_df = pd.DataFrame(matched_rows)
    if not matched_df.empty:
        matched_df = matched_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)

    return MessidorIndex(
        root=root,
        images_indexed=len({str(v) for v in image_map.values()}),
        annotation_files=tuple(p.name for p in ann_files),
        annotation_rows=total_ann_rows,
        matched_records=matched_df,
    )


def run_messidor1_external_evaluation(
    messidor_root: Path,
    output_dir: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    device: Optional[str] = None,
    threshold: float = BINARY_RESEARCH_THRESHOLD,
) -> Dict[str, Any]:
    """Run locked, zero-tuning external binary evaluation on Messidor-1."""
    index = index_messidor1_directory(messidor_root)
    if index.matched_records.empty:
        raise ValueError(
            f"No matched Messidor-1 image/annotation pairs found under '{messidor_root}'. "
            f"(images_indexed={index.images_indexed}, annotation_files={len(index.annotation_files)})"
        )

    engine = RetiScanEngine(model_path=checkpoint_path, device=device)
    pred_rows: List[Dict[str, Any]] = []

    for _, row in index.matched_records.iterrows():
        img_path = Path(row["image_path"])
        raw_bytes = img_path.read_bytes()
        pred = engine.predict(raw_bytes, screening_threshold=threshold)
        pred_rows.append(
            {
                "image_name": row["image_name"],
                "annotation_file": row["annotation_file"],
                "messidor_grade": int(row["messidor_grade"]),
                "binary_label": int(row["binary_label"]),
                "pred_grade_0_to_4": pred.grade_0_to_4,
                "pred_grade_confidence": pred.grade_confidence_uncalibrated,
                "p_dr_uncalibrated": pred.p_dr_uncalibrated,
                "binary_pred": int(pred.dr_flag),
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    y_true = pred_df["binary_label"].to_numpy(dtype=int)
    y_pred = pred_df["binary_pred"].to_numpy(dtype=int)
    y_prob = pred_df["p_dr_uncalibrated"].to_numpy(dtype=float)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None

    metrics: Dict[str, Any] = {
        "evaluation_type": "EXTERNAL_UNSEEN_MESSIDOR_1_BINARY",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backbone": engine.provenance.backbone,
        "checkpoint": engine.provenance.checkpoint_name,
        "preprocess_version": engine.provenance.preprocess_version,
        "n": int(len(pred_df)),
        "binary_accuracy": float(accuracy_score(y_true, y_pred)),
        "binary_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "binary_auroc": auroc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "decision_rule": f"sigmoid(binary head) >= {threshold:.2f}; NOT clinically calibrated",
        "external_messidor_in_training": engine.provenance.external_messidor_in_training,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"EXTERNAL_MESSIDOR1_{engine.provenance.backbone}"
    (out / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred_df.to_csv(out / f"{stem}_predictions.csv", index=False)

    status_payload = {
        "status": "EVALUATED_EXTERNAL_MESSIDOR_1",
        "images_indexed": index.images_indexed,
        "annotation_workbooks": list(index.annotation_files),
        "annotation_rows": index.annotation_rows,
        "matched": int(len(pred_df)),
        "metrics_file": f"{stem}_metrics.json",
        "evaluated_at_utc": metrics["evaluated_at_utc"],
    }
    (out / "messidor1_external_run_status.json").write_text(
        json.dumps(status_payload, indent=2), encoding="utf-8"
    )
    return metrics
