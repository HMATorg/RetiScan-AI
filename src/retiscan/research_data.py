"""Authentic research artifact loader for the RetiScan-AI dashboard.

Reads only verified experimental JSON, CSV, and PNG artifacts produced during
training and internal held-out evaluation. Never fabricates metrics or claims
external Messidor-1 evaluation is complete.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from retiscan.config import MODELS_DIR, RESULTS_DIR, TRAIN_CONFIG_PATH


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@dataclass(frozen=True)
class ResearchArtifacts:
    """Container for all authentic archived experimental results."""

    train_config: Dict[str, Any]
    completion_status: Dict[str, Any]
    internal_test_comparison: Dict[str, Any]
    messidor1_status: Dict[str, Any]
    dataset_audit: Dict[str, Any]
    duplicate_audit: Dict[str, Any]
    gradcam_status: Dict[str, Any]
    validation_comparison: pd.DataFrame
    resnet50_history: pd.DataFrame
    efficientnet_history: pd.DataFrame
    iqa_profiles: pd.DataFrame
    figure_paths: Dict[str, Path]


def load_research_artifacts(
    results_dir: Path = RESULTS_DIR,
    models_dir: Path = MODELS_DIR,
    train_config_path: Path = TRAIN_CONFIG_PATH,
) -> ResearchArtifacts:
    """Load all verified research JSON/CSV/PNG artifacts from disk."""
    figures_spec = {
        "resnet50_aptos_cm": results_dir / "INTERNAL_HELDOUT_resnet50_aptos_confusion.png",
        "resnet50_eyepacs_cm": results_dir / "INTERNAL_HELDOUT_resnet50_eyepacs_confusion.png",
        "efficientnet_aptos_cm": results_dir / "INTERNAL_HELDOUT_efficientnet_b0_aptos_confusion.png",
        "efficientnet_eyepacs_cm": results_dir / "INTERNAL_HELDOUT_efficientnet_b0_eyepacs_confusion.png",
        "gradcam_aptos": results_dir / "gradcam_aptos_validation.png",
        "gradcam_eyepacs": results_dir / "gradcam_eyepacs_validation.png",
        "preprocessing_audit": results_dir / "preprocessing_visual_audit.png",
        "duplicate_conflicts": results_dir / "conflicting_duplicate_examples.png",
    }
    existing_figures = {k: v for k, v in figures_spec.items() if v.exists()}

    return ResearchArtifacts(
        train_config=_read_json(train_config_path),
        completion_status=_read_json(results_dir / "research_completion_status.json"),
        internal_test_comparison=_read_json(results_dir / "internal_test_model_comparison.json"),
        messidor1_status=_read_json(results_dir / "messidor1_status.json"),
        dataset_audit=_read_json(results_dir / "training_dataset_audit.json"),
        duplicate_audit=_read_json(results_dir / "duplicate_audit_summary.json"),
        gradcam_status=_read_json(results_dir / "gradcam_status.json"),
        validation_comparison=_read_csv(results_dir / "validation_model_comparison.csv"),
        resnet50_history=_read_csv(models_dir / "resnet50_history.csv"),
        efficientnet_history=_read_csv(models_dir / "efficientnet_b0_history.csv"),
        iqa_profiles=_read_csv(results_dir / "iqa_research_profiles.csv"),
        figure_paths=existing_figures,
    )


def build_model_comparison_table(internal_test_comparison: Dict[str, Any]) -> pd.DataFrame:
    """Build a structured comparison table for ResNet50 vs EfficientNet-B0 on APTOS & EyePACS."""
    rows: List[Dict[str, Any]] = []
    model_labels = {
        "resnet50": "ResNet50 (Selected)",
        "efficientnet_b0": "EfficientNet-B0 (Baseline)",
    }
    dataset_labels = {
        "aptos": "APTOS 2019 (Internal Held-Out)",
        "eyepacs": "EyePACS 2015 (Internal Held-Out)",
    }
    for model_key in ("resnet50", "efficientnet_b0"):
        model_data = internal_test_comparison.get(model_key, {})
        for ds_key in ("aptos", "eyepacs"):
            m = model_data.get(ds_key)
            if not m:
                continue
            rows.append(
                {
                    "Model": model_labels[model_key],
                    "Dataset": dataset_labels[ds_key],
                    "N": int(m["n"]),
                    "5-Grade Acc": round(float(m["grade5_accuracy"]), 4),
                    "Macro-F1": round(float(m["grade5_macro_f1"]), 4),
                    "QWK": round(float(m["grade5_qwk"]), 4),
                    "Binary ROC-AUC": round(float(m["binary_auroc"]), 4),
                    "Binary Acc": round(float(m["binary_accuracy"]), 4),
                    "Sensitivity": round(float(m["sensitivity"]), 4),
                    "Specificity": round(float(m["specificity"]), 4),
                    "TN": int(m["tn"]),
                    "FP": int(m["fp"]),
                    "FN": int(m["fn"]),
                    "TP": int(m["tp"]),
                }
            )
    return pd.DataFrame(rows)


def parse_iqa_cohort_summary(iqa_df: pd.DataFrame) -> pd.DataFrame:
    """Expand results/iqa_research_profiles.csv JSON column into numeric summary rows."""
    if iqa_df.empty or "profile_json" not in iqa_df.columns:
        return pd.DataFrame()
    records = []
    for _, row in iqa_df.iterrows():
        try:
            prof = json.loads(row["profile_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        records.append(
            {
                "source": str(row.get("source", "")).upper(),
                "image_id": str(row.get("image_id", "")),
                "label": int(row.get("label", -1)),
                "median_brightness": float(prof.get("median_brightness", 0)),
                "contrast_std": float(prof.get("contrast_std", 0)),
                "laplacian_variance": float(prof.get("laplacian_variance", 0)),
                "foreground_fraction": float(prof.get("foreground_fraction", 0)),
                "warning_count": len(prof.get("heuristic_warnings", [])),
                "warnings": ", ".join(prof.get("heuristic_warnings", [])) or "None",
            }
        )
    return pd.DataFrame(records)
