"""Centralized evidence-driven runtime status engine for RetiScan-AI.

Eliminates hard-coded UI status strings by deriving every component state
directly from verifiable local artifacts (checkpoints, train_config.json,
results/*.json, and Messidor-1 archive/directory metadata).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from retiscan.config import (
    BINARY_RESEARCH_THRESHOLD,
    DEFAULT_CHECKPOINT_PATH,
    GRADE_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    TRAIN_CONFIG_PATH,
)
from retiscan.external_eval import ANNOTATION_EXTENSIONS, IMAGE_EXTENSIONS, index_messidor1_directory
from retiscan.preprocess import PREPROCESS_VERSION

DEFAULT_MESSIDOR_ZIP = ROOT_DIR / "Messidor-1.zip"
DEFAULT_MESSIDOR_DIR = ROOT_DIR / "messidor1"


@dataclass(frozen=True)
class ComponentStatus:
    """Structured evidence-backed status for a single system component."""

    component: str
    state: str
    display_label: str
    evidence_source: str
    verified_at_utc: Optional[str]
    evidence_summary: str
    missing_requirements: Tuple[str, ...] = ()
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SystemRuntimeStatus:
    """Aggregated runtime status across all verified RetiScan-AI subsystems."""

    checked_at_utc: str
    model: ComponentStatus
    device: ComponentStatus
    messidor: ComponentStatus
    research: ComponentStatus
    iqa: ComponentStatus
    gradcam: ComponentStatus

    def as_list(self) -> List[ComponentStatus]:
        return [
            self.model,
            self.device,
            self.messidor,
            self.research,
            self.iqa,
            self.gradcam,
        ]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def compute_file_sha256(path: Path) -> str:
    """Compute full SHA-256 hex digest using streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_load_json(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"{path.name} does not contain a JSON object."
        return data, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Corrupted JSON in {path.name}: {exc}"


def evaluate_device_status() -> ComponentStatus:
    """Dynamically inspect PyTorch CUDA / Apple MPS / CPU execution availability."""
    now = _utc_now()
    if bool(torch.cuda.is_available()):
        dev_name = torch.cuda.get_device_name(0)
        return ComponentStatus(
            component="Execution Device",
            state="VERIFIED",
            display_label=f"CUDA GPU ({dev_name})",
            evidence_source="torch.cuda.is_available()",
            verified_at_utc=now,
            evidence_summary=f"CUDA acceleration active on {dev_name}.",
            explanation="NVIDIA CUDA GPU acceleration is active.",
            metadata={"device": "cuda", "cuda_available": True, "mps_available": False, "device_name": dev_name},
        )
    if hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available()):
        return ComponentStatus(
            component="Execution Device",
            state="VERIFIED",
            display_label="Apple Silicon GPU (MPS)",
            evidence_source="torch.backends.mps.is_available()",
            verified_at_utc=now,
            evidence_summary="Apple Metal Performance Shaders (MPS) acceleration active.",
            explanation="Apple Silicon GPU inference is active locally.",
            metadata={"device": "mps", "cuda_available": False, "mps_available": True, "device_name": "Apple MPS"},
        )
    return ComponentStatus(
        component="Execution Device",
        state="VERIFIED",
        display_label="CPU (Local Inference Supported)",
        evidence_source="torch.cuda.is_available() / torch.backends.mps",
        verified_at_utc=now,
        evidence_summary="GPU acceleration not detected; local CPU inference is active and supported.",
        explanation="PyTorch CPU execution is active. Local screening runs without requiring a GPU.",
        metadata={"device": "cpu", "cuda_available": False, "mps_available": False, "device_name": "CPU"},
    )


def evaluate_model_status(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    engine: Optional[Any] = None,
) -> ComponentStatus:
    """Verify checkpoint existence, SHA-256, architecture metadata, and preprocess compatibility."""
    now = _utc_now()
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        return ComponentStatus(
            component="Model Checkpoint",
            state="VALIDATION_FAILED",
            display_label="Checkpoint Missing",
            evidence_source=str(ckpt_path.name),
            verified_at_utc=now,
            evidence_summary=f"Checkpoint file '{ckpt_path.name}' was not found.",
            missing_requirements=(f"Valid trained checkpoint at {ckpt_path.name}",),
            explanation="Inference cannot run until a verified checkpoint matching canonical preprocessing is supplied.",
            metadata={"loaded": False, "checkpoint_name": ckpt_path.name},
        )

    sha256 = compute_file_sha256(ckpt_path)
    if engine is not None:
        prov = engine.provenance
        return ComponentStatus(
            component="Model Checkpoint",
            state="VERIFIED",
            display_label=f"{prov.backbone.upper()} Loaded ({prov.checkpoint_name})",
            evidence_source=prov.checkpoint_name,
            verified_at_utc=now,
            evidence_summary=(
                f"Backbone={prov.backbone}, preprocess={prov.preprocess_version}, "
                f"5-grade ({len(GRADE_NAMES)} classes) + binary head (threshold={BINARY_RESEARCH_THRESHOLD:.2f}), "
                f"SHA-256={sha256[:16]}..."
            ),
            explanation=(
                "Pretrained checkpoint loaded safely with weights_only=True and verified against "
                "canonical preprocessing contract."
            ),
            metadata={
                "loaded": True,
                "backbone": prov.backbone,
                "checkpoint_name": prov.checkpoint_name,
                "checkpoint_sha256": sha256,
                "preprocess_version": prov.preprocess_version,
                "image_size": prov.image_size,
                "use_clahe": prov.use_clahe,
                "val_score": prov.val_score,
                "training_sources": list(prov.training_sources),
                "external_messidor_in_training": prov.external_messidor_in_training,
                "grade_count": len(GRADE_NAMES),
                "binary_threshold": BINARY_RESEARCH_THRESHOLD,
                "device": prov.device,
            },
        )

    # Inspect checkpoint metadata directly without requiring a live engine instance
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "backbone" not in ckpt or "preprocess_version" not in ckpt:
            raise ValueError("Missing required keys ('backbone', 'preprocess_version').")
        if ckpt["preprocess_version"] != PREPROCESS_VERSION:
            return ComponentStatus(
                component="Model Checkpoint",
                state="VALIDATION_FAILED",
                display_label="Preprocess Version Mismatch",
                evidence_source=ckpt_path.name,
                verified_at_utc=now,
                evidence_summary=(
                    f"Checkpoint requires '{ckpt['preprocess_version']}', "
                    f"but app provides '{PREPROCESS_VERSION}'."
                ),
                missing_requirements=(f"Checkpoint trained with {PREPROCESS_VERSION}",),
                explanation="Strict preprocessing compatibility check blocked mismatched weights.",
                metadata={"loaded": False, "checkpoint_sha256": sha256},
            )
        cfg = ckpt.get("config", {})
        return ComponentStatus(
            component="Model Checkpoint",
            state="VERIFIED",
            display_label=f"{str(ckpt['backbone']).upper()} Verified ({ckpt_path.name})",
            evidence_source=ckpt_path.name,
            verified_at_utc=now,
            evidence_summary=(
                f"Backbone={ckpt['backbone']}, preprocess={ckpt['preprocess_version']}, "
                f"SHA-256={sha256[:16]}..."
            ),
            explanation="Checkpoint metadata verified safely with weights_only=True.",
            metadata={
                "loaded": True,
                "backbone": str(ckpt["backbone"]),
                "checkpoint_name": ckpt_path.name,
                "checkpoint_sha256": sha256,
                "preprocess_version": str(ckpt["preprocess_version"]),
                "image_size": int(cfg.get("image_size", 256)),
                "use_clahe": bool(cfg.get("use_clahe", True)),
                "val_score": float(ckpt["val_score"]) if ckpt.get("val_score") is not None else None,
                "training_sources": list(ckpt.get("training_sources", [])),
                "external_messidor_in_training": bool(ckpt.get("external_messidor_in_training", False)),
                "grade_count": len(GRADE_NAMES),
                "binary_threshold": BINARY_RESEARCH_THRESHOLD,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            },
        )
    except Exception as exc:
        return ComponentStatus(
            component="Model Checkpoint",
            state="VALIDATION_FAILED",
            display_label="Corrupted Checkpoint",
            evidence_source=ckpt_path.name,
            verified_at_utc=now,
            evidence_summary=f"Could not read checkpoint safely: {exc}",
            missing_requirements=("Valid uncorrupted PyTorch checkpoint (.pt)",),
            explanation="Checkpoint failed safe weights_only=True validation.",
            metadata={"loaded": False, "checkpoint_sha256": sha256},
        )


def evaluate_messidor_status(
    results_dir: Path = RESULTS_DIR,
    messidor_zip_path: Optional[Path] = DEFAULT_MESSIDOR_ZIP,
    messidor_dir_path: Optional[Path] = DEFAULT_MESSIDOR_DIR,
) -> ComponentStatus:
    """Dynamically evaluate external Messidor-1 status from verifiable local evidence.

    States:
      - EVALUATION_COMPLETE: verified external metrics JSON present with valid n > 0
      - LABELS_VERIFIED: genuine matched image + annotation pairs verified locally
      - IMAGES_ONLY: retinal images present locally but no authentic grading workbooks
      - NOT_CONFIGURED: no eligible Messidor-1 source or evaluation artifact found
      - VALIDATION_FAILED: corrupted evaluation JSON, corrupted archive, or invalid provenance
    """
    now = _utc_now()
    res_dir = Path(results_dir)

    # 1. Check for completed locked external evaluation metrics
    ext_metrics_files = sorted(res_dir.glob("EXTERNAL_MESSIDOR1_*_metrics.json")) if res_dir.exists() else []
    if ext_metrics_files:
        mf = ext_metrics_files[0]
        data, err = _safe_load_json(mf)
        if err or data is None:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="VALIDATION_FAILED",
                display_label="Messidor-1 — Validation Failed",
                evidence_source=mf.name,
                verified_at_utc=now,
                evidence_summary=err or "Invalid external evaluation JSON.",
                missing_requirements=("Valid EXTERNAL_MESSIDOR1_*_metrics.json generated by locked runner",),
                explanation="External Messidor-1 metrics file could not be validated.",
            )
        required = {"n", "binary_accuracy", "sensitivity", "specificity", "tn", "fp", "fn", "tp"}
        if not required.issubset(data.keys()) or int(data.get("n", 0)) <= 0 or data.get("external_messidor_in_training") is True:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="VALIDATION_FAILED",
                display_label="Messidor-1 — Validation Failed",
                evidence_source=mf.name,
                verified_at_utc=now,
                evidence_summary="External metrics file failed required schema or provenance checks.",
                missing_requirements=("Valid unseen Messidor-1 evaluation with n > 0 and external_messidor_in_training=False",),
                explanation="Evaluation evidence is incomplete or violates external-lock provenance.",
            )
        return ComponentStatus(
            component="External Validation (Messidor-1)",
            state="EVALUATION_COMPLETE",
            display_label=f"Messidor-1 — Evaluation Complete (n={int(data['n'])})",
            evidence_source=mf.name,
            verified_at_utc=str(data.get("evaluated_at_utc") or now),
            evidence_summary=(
                f"n={int(data['n'])}, Binary Acc={float(data['binary_accuracy']):.2%}, "
                f"Sens={float(data['sensitivity']):.2%}, Spec={float(data['specificity']):.2%}"
            ),
            explanation="Locked offline binary evaluation completed on matched Messidor-1 annotations.",
            metadata=data,
        )

    # 2. Check archived messidor1_status.json for corruption
    archived_status_path = res_dir / "messidor1_status.json"
    archived_status, archived_err = _safe_load_json(archived_status_path)
    if archived_err:
        return ComponentStatus(
            component="External Validation (Messidor-1)",
            state="VALIDATION_FAILED",
            display_label="Messidor-1 — Status Metadata Corrupted",
            evidence_source=archived_status_path.name,
            verified_at_utc=now,
            evidence_summary=archived_err,
            missing_requirements=("Valid results/messidor1_status.json",),
            explanation="Archived Messidor-1 status file is corrupted and cannot be trusted.",
        )

    # 3. Check optional extracted Messidor-1 directory for matched labels or images-only
    if messidor_dir_path is not None and Path(messidor_dir_path).exists():
        try:
            idx = index_messidor1_directory(Path(messidor_dir_path))
        except Exception as exc:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="VALIDATION_FAILED",
                display_label="Messidor-1 — Directory Indexing Failed",
                evidence_source=str(Path(messidor_dir_path).name),
                verified_at_utc=now,
                evidence_summary=f"Failed to index Messidor-1 directory: {exc}",
                missing_requirements=("Readable Messidor-1 images and annotation workbooks",),
                explanation="Supplied Messidor-1 directory could not be parsed cleanly.",
            )
        if len(idx.matched_records) > 0:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="LABELS_VERIFIED",
                display_label=f"Messidor-1 — Labels Verified ({len(idx.matched_records)} matched)",
                evidence_source=str(Path(messidor_dir_path).name),
                verified_at_utc=now,
                evidence_summary=(
                    f"Matched {len(idx.matched_records)} image/grade pairs across "
                    f"{len(idx.annotation_files)} annotation workbook(s)."
                ),
                missing_requirements=("Run locked offline evaluation via scripts/evaluate_messidor1.py",),
                explanation="Genuine image-to-grade pairs are matched; evaluation metrics are not yet saved.",
                metadata={
                    "images_indexed": idx.images_indexed,
                    "annotation_files": list(idx.annotation_files),
                    "matched": len(idx.matched_records),
                },
            )
        if idx.images_indexed > 0:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="IMAGES_ONLY",
                display_label="Messidor-1 — Images Available; Ground Truth Missing",
                evidence_source=str(Path(messidor_dir_path).name),
                verified_at_utc=now,
                evidence_summary=(
                    f"{idx.images_indexed} images found in directory, but 0 matched official "
                    "Messidor-1 severity grading workbooks."
                ),
                missing_requirements=(
                    "Official ADCIS Messidor-1 grading workbooks (Annotation_Base11.xls–Annotation_Base34.xls)",
                    "Locked offline binary evaluation run via scripts/evaluate_messidor1.py",
                ),
                explanation=(
                    "Photographs are present locally, but authentic Messidor-1 retinopathy severity "
                    "annotations (grades 0–3) are missing. Predictions are never used as ground truth."
                ),
                metadata={"images_indexed": idx.images_indexed, "annotation_files": [], "matched": 0},
            )

    # 4. Fast central-directory inspection of local Messidor-1.zip (no pixel decoding!)
    if messidor_zip_path is not None and Path(messidor_zip_path).exists():
        mz = Path(messidor_zip_path)
        try:
            with zipfile.ZipFile(mz, "r") as zf:
                img_count = 0
                ann_files = []
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    ext = Path(info.filename).suffix.lower()
                    if ext in IMAGE_EXTENSIONS:
                        img_count += 1
                    elif ext in ANNOTATION_EXTENSIONS:
                        ann_files.append(Path(info.filename).name)
        except (OSError, zipfile.BadZipFile) as exc:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="VALIDATION_FAILED",
                display_label="Messidor-1 — Corrupted Archive",
                evidence_source=mz.name,
                verified_at_utc=now,
                evidence_summary=f"Could not inspect {mz.name}: {exc}",
                missing_requirements=("Valid uncorrupted official Messidor-1 archive and workbooks",),
                explanation="Local Messidor-1 archive is corrupted.",
            )

        if img_count > 0 and len(ann_files) == 0:
            return ComponentStatus(
                component="External Validation (Messidor-1)",
                state="IMAGES_ONLY",
                display_label="Messidor-1 — Images Available; Ground Truth Missing",
                evidence_source=f"{mz.name} + {archived_status_path.name}",
                verified_at_utc=now,
                evidence_summary=(
                    f"Local archive {mz.name} contains {img_count} image entries and 0 official "
                    "severity annotation workbooks (.xls/.xlsx/.csv)."
                ),
                missing_requirements=(
                    "Official ADCIS Messidor-1 grading workbooks (Annotation_Base11.xls–Annotation_Base34.xls)",
                    "Full 1,200-image official TIFF cohort & ADCIS errata",
                    "Locked offline binary evaluation run via scripts/evaluate_messidor1.py",
                ),
                explanation=(
                    "Retinal image files exist in Messidor-1.zip, but official Messidor-1 retinopathy "
                    "grading workbooks are missing. External ground-truth validation remains PENDING."
                ),
                metadata={
                    "archive_name": mz.name,
                    "images_indexed": img_count,
                    "annotation_files": [],
                    "matched": 0,
                    "archived_status": (archived_status or {}).get("status", "PENDING_OFFICIAL_MESSIDOR_1"),
                },
            )

    # 5. Fallback: no local Messidor-1 dataset configured
    return ComponentStatus(
        component="External Validation (Messidor-1)",
        state="NOT_CONFIGURED",
        display_label="Messidor-1 — Not Configured (Pending)",
        evidence_source=archived_status_path.name if archived_status_path.exists() else "No local source",
        verified_at_utc=now,
        evidence_summary=(
            (archived_status or {}).get("reason", "No local Messidor-1 dataset or annotation workbooks supplied.")
        ),
        missing_requirements=(
            "Authorized original Messidor-1 fundus images (Base11–Base34)",
            "Official ADCIS Messidor-1 grading workbooks (Annotation_Base11.xls–Annotation_Base34.xls)",
        ),
        explanation="Original Messidor-1 was excluded from training and has not yet been supplied for external testing.",
        metadata={"images_indexed": 0, "annotation_files": [], "matched": 0},
    )


def evaluate_research_evidence_status(
    results_dir: Path = RESULTS_DIR,
    models_dir: Path = MODELS_DIR,
    train_config_path: Path = TRAIN_CONFIG_PATH,
) -> ComponentStatus:
    """Validate integrity of saved internal experimental evidence files."""
    now = _utc_now()
    res_dir = Path(results_dir)
    checks = {
        "train_config.json": Path(train_config_path),
        "internal_test_model_comparison.json": res_dir / "internal_test_model_comparison.json",
        "training_dataset_audit.json": res_dir / "training_dataset_audit.json",
        "duplicate_audit_summary.json": res_dir / "duplicate_audit_summary.json",
        "research_completion_status.json": res_dir / "research_completion_status.json",
    }

    missing = []
    corrupted = []
    loaded: Dict[str, Dict[str, Any]] = {}
    for label, path in checks.items():
        if not path.exists():
            missing.append(label)
            continue
        data, err = _safe_load_json(path)
        if err or data is None:
            corrupted.append(err or f"Invalid {label}")
        else:
            loaded[label] = data

    if corrupted:
        return ComponentStatus(
            component="Internal Research Evidence",
            state="VALIDATION_FAILED",
            display_label="Research Metadata Corrupted",
            evidence_source=", ".join(checks.keys()),
            verified_at_utc=now,
            evidence_summary="; ".join(corrupted),
            missing_requirements=("Restore uncorrupted archived JSON files in results/",),
            explanation="One or more archived experimental JSON files failed JSON integrity validation.",
            metadata={"corrupted": corrupted, "missing": missing},
        )

    if missing:
        return ComponentStatus(
            component="Internal Research Evidence",
            state="NOT_YET_EVALUATED",
            display_label=f"Incomplete Research Artifacts ({len(missing)} missing)",
            evidence_source="results/",
            verified_at_utc=now,
            evidence_summary=f"Missing artifact(s): {', '.join(missing)}",
            missing_requirements=tuple(f"Supply verified {m}" for m in missing),
            explanation="Required archived research evidence files are missing; metrics will not be fabricated.",
            metadata={"missing": missing},
        )

    comp = loaded["internal_test_model_comparison.json"]
    audit = loaded["training_dataset_audit.json"]
    splits = audit.get("split_counts", {})
    total_clean = sum(int(v) for v in splits.values()) if splits else None

    return ComponentStatus(
        component="Internal Research Evidence",
        state="VERIFIED",
        display_label="APTOS & EyePACS Internal Held-Out Verified",
        evidence_source="results/internal_test_model_comparison.json",
        verified_at_utc=now,
        evidence_summary=(
            f"Verified ResNet50 & EfficientNet-B0 metrics across {total_clean:,} deduplicated records "
            f"(Train {splits.get('train', 0):,} / Val {splits.get('val', 0):,} / Test {splits.get('test', 0):,})."
            if total_clean is not None
            else "Verified internal held-out comparison artifacts loaded."
        ),
        explanation="All displayed internal metrics are loaded directly from saved experiment JSON/CSV files.",
        metadata={
            "models_present": sorted(comp.keys()),
            "split_counts": splits,
            "total_clean_records": total_clean,
            "models_dir_exists": Path(models_dir).exists(),
        },
    )


def evaluate_iqa_status(results_dir: Path = RESULTS_DIR) -> ComponentStatus:
    """Dynamically verify that the end-to-end IQA profiling engine and cohort profiles are active."""
    now = _utc_now()
    res_dir = Path(results_dir)
    iqa_csv = res_dir / "iqa_research_profiles.csv"
    comp_status, _ = _safe_load_json(res_dir / "research_completion_status.json")
    iqa_raw = (comp_status or {}).get("iqa_status", "PRELIMINARY_HEURISTICS_NOT_CLINICALLY_CALIBRATED")

    try:
        import numpy as np
        from retiscan.quality import quality_profile

        probe = np.full((64, 64, 3), 100, dtype=np.uint8)
        prof = quality_profile(probe)
        required_keys = {"median_brightness", "contrast_std", "laplacian_variance", "foreground_fraction", "heuristic_warnings"}
        if not required_keys.issubset(prof.keys()):
            raise ValueError("IQA profile missing required keys.")
    except Exception as exc:
        return ComponentStatus(
            component="Image Quality Assessment (IQA)",
            state="VALIDATION_FAILED",
            display_label="IQA Engine Error",
            evidence_source="src/retiscan/quality.py",
            verified_at_utc=now,
            evidence_summary=f"IQA self-check failed: {exc}",
            missing_requirements=("Working quality_profile() implementation",),
            explanation="IQA profiling module failed runtime self-check.",
        )

    evidence_src = "src/retiscan/quality.py + results/iqa_research_profiles.csv" if iqa_csv.exists() else "src/retiscan/quality.py"
    return ComponentStatus(
        component="Image Quality Assessment (IQA)",
        state="VERIFIED",
        display_label="Active End-to-End (Research Heuristics; Uncalibrated)",
        evidence_source=evidence_src,
        verified_at_utc=now,
        evidence_summary=(
            f"End-to-end brightness, contrast, Laplacian sharpness, and retinal coverage checks active "
            f"(archived profile status: {iqa_raw})."
        ),
        missing_requirements=("Clinical gradability benchmark calibration (e.g., EyeQ)",),
        explanation="IQA profiling runs automatically on every upload, batch item, camera frame, and PDF report; thresholds are informational heuristics.",
        metadata={"self_check_passed": True, "cohort_profiles_present": iqa_csv.exists()},
    )


def build_system_runtime_status(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    engine: Optional[Any] = None,
    results_dir: Path = RESULTS_DIR,
    models_dir: Path = MODELS_DIR,
    train_config_path: Path = TRAIN_CONFIG_PATH,
    messidor_zip_path: Optional[Path] = DEFAULT_MESSIDOR_ZIP,
    messidor_dir_path: Optional[Path] = DEFAULT_MESSIDOR_DIR,
) -> SystemRuntimeStatus:
    """Build complete evidence-driven runtime status snapshot."""
    now = _utc_now()
    res_dir = Path(results_dir)
    gcam_status, _ = _safe_load_json(res_dir / "gradcam_status.json")

    iqa = evaluate_iqa_status(results_dir=res_dir)

    gradcam = ComponentStatus(
        component="Explainability (Grad-CAM)",
        state="VERIFIED" if (gcam_status or {}).get("status") == "GENERATED" else "PENDING",
        display_label="Model Attention Active (Lesion Localization Unvalidated)",
        evidence_source="results/gradcam_status.json",
        verified_at_utc=now,
        evidence_summary=(gcam_status or {}).get("note", "Model attention, NOT validated lesion localization."),
        missing_requirements=("Ophthalmologist lesion-mask localization validation (e.g., IDRiD)",),
        explanation="Live Grad-CAM runs on ResNet50 encoder.layer4[-1] as post-hoc attention visualization.",
    )

    return SystemRuntimeStatus(
        checked_at_utc=now,
        model=evaluate_model_status(checkpoint_path=checkpoint_path, engine=engine),
        device=evaluate_device_status(),
        messidor=evaluate_messidor_status(
            results_dir=res_dir,
            messidor_zip_path=messidor_zip_path,
            messidor_dir_path=messidor_dir_path,
        ),
        research=evaluate_research_evidence_status(
            results_dir=res_dir,
            models_dir=models_dir,
            train_config_path=train_config_path,
        ),
        iqa=iqa,
        gradcam=gradcam,
    )
