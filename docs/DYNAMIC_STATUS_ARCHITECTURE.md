# Gate 4.1 — Dynamic Runtime Status Architecture

## 1. Purpose

Eliminate static or manually maintained UI status literals by introducing a centralized, evidence-driven runtime status service (`src/retiscan/runtime_status.py`). Every displayed model, device, dataset, research, IQA, and Grad-CAM state is derived dynamically from verifiable local artifacts.

## 2. Core Data Model (`src/retiscan/runtime_status.py`)

```python
@dataclass(frozen=True)
class ComponentStatus:
    component: str
    state: str                 # VERIFIED | PENDING | NOT_CONFIGURED | IMAGES_ONLY | LABELS_VERIFIED | EVALUATION_COMPLETE | VALIDATION_FAILED | NOT_YET_EVALUATED
    display_label: str
    evidence_source: str
    verified_at_utc: Optional[str]
    evidence_summary: str
    missing_requirements: Tuple[str, ...]
    explanation: str
    metadata: Dict[str, Any]
```

## 3. Evidence Sources & Evaluation Rules

| Subsystem | Evaluator Function | Authoritative Source(s) | Caching & Refresh |
| --- | --- | --- | --- |
| **Model Checkpoint** | `evaluate_model_status()` | `deploy/best_model.pt` (`weights_only=True`, live SHA-256, `preprocess_version` strict check, `config`, `val_score`) | Cached via `@st.cache_resource` + `@st.cache_data` |
| **Execution Device** | `evaluate_device_status()` | Dynamic `torch.cuda.is_available()` & `torch.cuda.get_device_name(0)` | Evaluated with runtime status; CPU fallback explicitly explained |
| **External Messidor-1** | `evaluate_messidor_status()` | `results/EXTERNAL_MESSIDOR1_*_metrics.json`, `results/messidor1_status.json`, local `Messidor-1.zip` central directory, or configured directory | Cached via `@st.cache_data` (fast ZIP central directory scan; zero pixel decoding); manual **Recheck Runtime Status** button clears cache |
| **Internal Research** | `evaluate_research_evidence_status()` | `train_config.json`, `results/internal_test_model_comparison.json`, `results/training_dataset_audit.json`, `results/duplicate_audit_summary.json`, `results/research_completion_status.json` | Detects corrupted JSON (`VALIDATION_FAILED`) and missing files (`NOT_YET_EVALUATED`); never substitutes `0` defaults |
| **IQA & Grad-CAM** | `build_system_runtime_status()` | `results/research_completion_status.json`, `results/gradcam_status.json` | Preserves non-clinical qualification & missing clinical benchmarks |

## 4. Hard-Coded Literals Removed

- Removed hard-coded `"Messidor-1: PENDING"` sidebar badge -> replaced with dynamic `runtime_status.messidor.display_label` (`Messidor-1 — Images Available; Ground Truth Missing` when `IMAGES_ONLY`, or `Evaluation Complete` when valid external metrics exist).
- Removed hard-coded `"Val Score: 0.6572"` in `overview.py` -> reads `provenance.val_score` dynamically.
- Removed hard-coded APTOS/EyePACS QWK/AUROC numbers in `research_dashboard.py` callout -> generated dynamically from `artifacts.internal_test_comparison` & `artifacts.validation_comparison`.
- Removed `0` numeric defaults for missing metrics -> displays `"NOT YET EVALUATED"` when absent.
