"""Commercial-grade ophthalmic workstation CSS styling, header, and visual cards."""

from __future__ import annotations

import streamlit as st

from retiscan.runtime_status import SystemRuntimeStatus

GRADE_PALETTE = {
    0: ("#0f766e", "#f0fdfa", "#99f6e4"),  # Emerald / Teal (No DR)
    1: ("#b45309", "#fffbeb", "#fde68a"),  # Amber (Mild)
    2: ("#c2410c", "#fff7ed", "#fed7aa"),  # Deep Orange (Moderate)
    3: ("#b91c1c", "#fef2f2", "#fecaca"),  # Crimson (Severe)
    4: ("#991b1b", "#fef2f2", "#fca5a5"),  # Dark Crimson (Proliferative DR)
}

CLINICAL_CDS_NOTICE = (
    "RetiScan-AI provides AI-assisted diabetic retinopathy screening support and visual "
    "attribution maps for review by qualified eye-care professionals. Outputs are intended "
    "to assist screening workflows and do not replace a comprehensive clinical examination "
    "or formal diagnosis by an ophthalmologist. External multi-center clinical validation "
    "and regulatory clearance are not claimed."
)


def inject_custom_styles() -> None:
    """Apply clean, realistic ophthalmic workstation styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 4.0rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
        }
        .ws-header {
            background: linear-gradient(100deg, #0b1f33 0%, #153e66 60%, #1c5a8a 100%);
            color: #ffffff;
            padding: 0.85rem 1.25rem;
            border-radius: 10px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            margin-bottom: 0.55rem;
        }
        .ws-title {
            font-size: 1.38rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #ffffff;
            margin: 0;
            line-height: 1.2;
        }
        .ws-sub {
            font-size: 0.82rem;
            color: #cbd5e1;
            margin: 0.1rem 0 0 0;
        }
        .ws-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
        }
        .ws-pill {
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .ws-pill-ok {
            background: rgba(16, 185, 129, 0.2);
            color: #a7f3d0;
            border: 1px solid rgba(52, 211, 153, 0.45);
        }
        .ws-pill-info {
            background: rgba(56, 189, 248, 0.18);
            color: #bae6fd;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .ws-pill-neutral {
            background: rgba(255, 255, 255, 0.12);
            color: #e2e8f0;
            border: 1px solid rgba(226, 232, 240, 0.3);
        }
        .ws-cds-bar {
            background-color: #f8fafc;
            border-left: 3.5px solid #1c4e80;
            border-top: 1px solid #e2e8f0;
            border-right: 1px solid #e2e8f0;
            border-bottom: 1px solid #e2e8f0;
            color: #334155;
            padding: 0.46rem 0.85rem;
            border-radius: 6px;
            font-size: 0.81rem;
            line-height: 1.35;
        }
        .ws-grade-card {
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.7rem;
        }
        .ws-grade-kicker {
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.85;
        }
        .ws-grade-title {
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0.15rem 0;
        }
        .ws-grade-meta {
            font-size: 0.83rem;
            opacity: 0.9;
        }
        .ws-iqa-strip {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.55rem 0.8rem;
            font-size: 0.8rem;
            margin-top: 0.45rem;
            color: #334155;
        }
        .retiscan-pill-pending {
            display: inline-block;
            background-color: #fefcbf;
            color: #744210;
            border: 1px solid #ecc94b;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .retiscan-pill-ok {
            display: inline-block;
            background-color: #c6f6d5;
            color: #22543d;
            border: 1px solid #68d391;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_workstation_header(runtime_status: SystemRuntimeStatus | None = None) -> None:
    """Render sleek ophthalmic workstation header with subtle CDS notice."""
    pills_html = ""
    if runtime_status is not None:
        m = runtime_status.model
        d = runtime_status.device
        m_name = str(m.metadata.get("backbone", "resnet50")).upper()
        d_short = str(d.metadata.get("device", "cpu")).upper()
        pills_html = (
            f'<div class="ws-pills">'
            f'<span class="ws-pill ws-pill-ok">● {m_name} ACTIVE</span>'
            f'<span class="ws-pill ws-pill-info">{d_short} Real-Time</span>'
            f'<span class="ws-pill ws-pill-neutral">Local Secure Mode</span>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="ws-header">
            <div>
                <div class="ws-title">👁️ RetiScan-AI</div>
                <div class="ws-sub">Ophthalmic Diabetic Retinopathy Screening &amp; Explainable Severity Workstation</div>
            </div>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Backward-compatible wrapper for header rendering."""
    render_workstation_header(None)


def render_severity_card(
    grade_idx: int,
    grade_name: str,
    confidence: float,
    inference_ms: float,
    device: str,
    description: str,
) -> None:
    """Render a color-coded clinical severity summary card."""
    fg, bg, border = GRADE_PALETTE.get(grade_idx, ("#1e293b", "#f8fafc", "#cbd5e1"))
    clean_desc = description.replace(" (research classification)", "")
    st.markdown(
        f"""
        <div class="ws-grade-card" style="background:{bg}; border:1.5px solid {border}; color:{fg};">
            <div class="ws-grade-kicker">ICDR Severity Classification</div>
            <div class="ws-grade-title">Grade {grade_idx} / 4 — {grade_name}</div>
            <div class="ws-grade-meta">
                Model confidence: <strong>{confidence:.1%}</strong> &nbsp;|&nbsp;
                ⚡ <strong>{inference_ms:.1f} ms</strong> ({device.upper()})
            </div>
            <div style="font-size:0.79rem; margin-top:0.35rem; color:#334155;">{clean_desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
