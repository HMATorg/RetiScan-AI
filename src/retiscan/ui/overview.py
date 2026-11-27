"""Page 1: Project Overview, Dynamic Model Provenance, Runtime Status & Usage Guide."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from retiscan.config import BINARY_RESEARCH_THRESHOLD, GRADE_NAMES
from retiscan.inference import ModelProvenance
from retiscan.research_data import ResearchArtifacts
from retiscan.runtime_status import SystemRuntimeStatus


def _fmt_metric(val, fmt: str = ".4f") -> str:
    if val is None:
        return "NOT YET EVALUATED"
    return f"{float(val):{fmt}}"


def render_overview_page(
    provenance: ModelProvenance,
    artifacts: ResearchArtifacts,
    runtime_status: SystemRuntimeStatus,
) -> None:
    """Render the data-driven project overview and runtime verification dashboard."""
    st.subheader("Project Overview & System Status")
    st.write(
        "RetiScan-AI is an ophthalmic AI screening workstation powered by a "
        f"dual-head deep neural network (**{provenance.backbone.upper()}**) "
        "for five-grade Diabetic Retinopathy (DR) severity classification, binary DR screening, "
        "automated image quality profiling, Grad-CAM visual attribution, "
        "and downloadable PDF screening reports."
    )

    comp = artifacts.internal_test_comparison.get(provenance.backbone, {})
    aptos = comp.get("aptos") or {}
    eyepacs = comp.get("eyepacs") or {}
    splits = artifacts.dataset_audit.get("split_counts") or {}
    total_records = sum(int(v) for v in splits.values()) if splits else None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val_delta = f"Val Score: {provenance.val_score:.4f}" if provenance.val_score is not None else "Val Score: N/A"
        st.metric("Loaded Architecture", provenance.backbone.upper(), val_delta)
    with c2:
        st.metric(
            "APTOS Held-Out QWK",
            _fmt_metric(aptos.get("grade5_qwk")),
            f"AUROC: {_fmt_metric(aptos.get('binary_auroc'))}" if aptos.get("binary_auroc") is not None else "PENDING",
        )
    with c3:
        st.metric(
            "EyePACS Held-Out QWK",
            _fmt_metric(eyepacs.get("grade5_qwk")),
            f"AUROC: {_fmt_metric(eyepacs.get('binary_auroc'))}" if eyepacs.get("binary_auroc") is not None else "PENDING",
        )
    with c4:
        st.metric(
            "Deduplicated Cohort",
            f"{total_records:,}" if total_records is not None else "NOT YET EVALUATED",
            ", ".join(s.upper() for s in provenance.training_sources) or "Unverified",
        )

    # Dynamic Evidence-Driven System Status Table
    st.markdown("### Live Evidence-Driven Component Status")
    status_rows = [
        {
            "Component": s.component,
            "State": s.state,
            "Status Summary": s.display_label,
            "Evidence Source": s.evidence_source,
            "Verified (UTC)": s.verified_at_utc or "N/A",
        }
        for s in runtime_status.as_list()
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.markdown("### Verified Checkpoint Provenance")
        st.markdown(
            f"""
            - **Load Status:** `{runtime_status.model.state}`
            - **Checkpoint File:** `{provenance.checkpoint_name}`
            - **Checkpoint SHA-256:** `{provenance.checkpoint_sha256}`
            - **Backbone:** `{provenance.backbone}` ({len(GRADE_NAMES)}-grade ICDR + binary head, threshold `{BINARY_RESEARCH_THRESHOLD:.2f}`)
            - **Canonical Preprocessing:** `{provenance.preprocess_version}`
            - **Input Resolution & Enhancement:** `{provenance.image_size}×{provenance.image_size}` RGB + LAB CLAHE (`use_clahe={provenance.use_clahe}`)
            - **Training Sources:** `{', '.join(s.upper() for s in provenance.training_sources)}`
            - **Messidor-1 in Training:** `{provenance.external_messidor_in_training}`
            - **Execution Device:** `{runtime_status.device.display_label}` ({runtime_status.device.explanation})
            """
        )

        st.markdown("### Privacy & Security Posture")
        st.markdown(
            """
            - **100% Local Processing:** Uploaded retinal photographs are processed locally in memory. No cloud uploads, third-party analytics, or external medical API calls occur.
            - **Zero Default Retention:** Uploaded images are never persisted to disk by default.
            - **Opt-In Anonymous History:** Users may optionally save anonymized numeric summaries locally (no image bytes, no patient PII) with full deletion controls.
            - **Strict Input Validation:** Enforces file format (JPG/PNG/TIFF), size (<= 12 MB), pixel budget (<= 20 MP), and decompression-bomb checks.
            """
        )

    with right:
        st.markdown("### System Usage Instructions")
        st.markdown(
            """
            1. Open the sidebar toggle (top-left) and select **Retinal Image Analysis**.
            2. Upload a retinal fundus photograph (`JPG`, `PNG`, or `TIFF`, max 12 MB), run a multi-image batch queue, or capture a live camera frame.
            3. Inspect the **Original** photograph alongside the exact **256×256 CLAHE Preprocessed Input** fed to the network.
            4. Review the **5-Grade Classification**, **Class Probabilities**, **Binary DR Probability** (threshold `0.50`), and **IQA Heuristic Warnings**.
            5. Generate a **Grad-CAM Attribution Overlay** tied to the uploaded image and predicted grade.
            6. Optionally download a formatted **Academic PDF Screening Report**.
            7. Explore **Research Results & Audit** for authentic model metrics, confusion matrices, and live external validation status.
            """
        )

        st.markdown("### External Validation & Limitations")
        mess = runtime_status.messidor
        st.markdown(f"- **{mess.display_label}:** {mess.explanation}")
        remaining = artifacts.completion_status.get("remaining_requirements", [])
        for item in remaining:
            st.markdown(f"- {item}")
        st.markdown(
            "- **Uncalibrated Probabilities:** Softmax and sigmoid outputs are raw model scores and do not represent calibrated clinical risk probabilities."
        )
