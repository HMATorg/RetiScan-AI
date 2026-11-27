"""Centralized configuration, paths, constants, and safety limits for RetiScan-AI."""

from pathlib import Path

# Repository root (d:\RetiScan_AI_v11_FYP_Artifacts)
ROOT_DIR = Path(__file__).resolve().parents[2]
DEPLOY_DIR = ROOT_DIR / "deploy"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = ROOT_DIR / "logs"
TRAIN_CONFIG_PATH = ROOT_DIR / "train_config.json"

# Selected checkpoint (ResNet50 — verified byte-identical to models/resnet50_best.pt)
DEFAULT_CHECKPOINT_PATH = DEPLOY_DIR / "best_model.pt"
RESNET50_CHECKPOINT_PATH = MODELS_DIR / "resnet50_best.pt"
EFFICIENTNET_CHECKPOINT_PATH = MODELS_DIR / "efficientnet_b0_best.pt"

# Optional opt-in local anonymous history directory (never written unless user opts in)
LOCAL_HISTORY_DIR = ROOT_DIR / ".local_history"
LOCAL_HISTORY_FILE = LOCAL_HISTORY_DIR / "anonymous_history.json"

# Security & upload validation limits
MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_IMAGE_PIXELS = 20_000_000        # 20 megapixels
MIN_IMAGE_DIMENSION = 32             # Minimum width/height in pixels
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "TIFF"}

# Research screening decision threshold (uncalibrated)
BINARY_RESEARCH_THRESHOLD = 0.50

# Canonical 5-grade DR taxonomy (ICDR / APTOS / EyePACS)
GRADE_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

GRADE_DESCRIPTIONS = {
    0: "No apparent diabetic retinopathy features detected by the model.",
    1: "Mild non-proliferative diabetic retinopathy (research classification).",
    2: "Moderate non-proliferative diabetic retinopathy (research classification).",
    3: "Severe non-proliferative diabetic retinopathy (research classification).",
    4: "Proliferative diabetic retinopathy (research classification).",
}

# Mandatory research & non-clinical disclaimers
MEDICAL_DISCLAIMER = (
    "RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE. "
    "RetiScan-AI is an academic Final Year Project prototype for explainable diabetic retinopathy "
    "screening research. It is NOT clinically validated, NOT cleared by any regulatory authority, "
    "and MUST NOT be used for clinical diagnosis, triage, or patient treatment decisions. "
    "Model probabilities, binary screening thresholds, and image-quality metrics are uncalibrated. "
    "Always consult a qualified ophthalmologist or eye-care professional."
)

GRADCAM_DISCLAIMER = (
    "Grad-CAM visualizes spatial regions that influenced the neural network's predicted class score. "
    "It is a post-hoc model attention map and is NOT medically validated lesion localization."
)

IQA_DISCLAIMER = (
    "Image Quality Assessment (IQA) metrics are uncalibrated research heuristics for informational "
    "profiling only. They do NOT represent validated medical image-quality standards and do NOT "
    "certify an image as clinically gradable."
)

MESSIDOR_DISCLAIMER = (
    "Original Messidor-1 is reserved strictly for unseen external evaluation and was excluded from "
    "training, validation, and threshold tuning. Authenticated Messidor-1 external evaluation "
    "remains PENDING."
)
