"""RetiScan-AI — Main Streamlit Application Entry Point.

Launch locally with:
    streamlit run app.py --server.port 8505
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

# Ensure src/ is importable when running `streamlit run app.py` directly
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

from retiscan.config import DEFAULT_CHECKPOINT_PATH
from retiscan.inference import CheckpointError, RetiScanEngine, select_best_device
from retiscan.research_data import load_research_artifacts
from retiscan.runtime_status import SystemRuntimeStatus, build_system_runtime_status
from retiscan.ui.analysis import render_analysis_page
from retiscan.ui.overview import render_overview_page
from retiscan.ui.research_dashboard import render_research_dashboard
from retiscan.ui.styles import inject_custom_styles, render_workstation_header

PAGES = [
    "Retinal Image Analysis",
    "Project Overview",
    "Research Results & Audit",
]

st.set_page_config(
    page_title="RetiScan-AI | Ophthalmic DR Screening Workstation",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading & warming up pretrained ResNet50 checkpoint...")
def get_engine() -> RetiScanEngine:
    engine = RetiScanEngine(model_path=DEFAULT_CHECKPOINT_PATH, device=select_best_device())
    engine.warmup()
    return engine


@st.cache_data(show_spinner=False)
def get_research_artifacts():
    return load_research_artifacts()


@st.cache_data(show_spinner=False)
def get_runtime_status(_engine_id: str) -> SystemRuntimeStatus:
    """Cache validated runtime status safely across reruns; refreshable on demand."""
    return build_system_runtime_status(checkpoint_path=DEFAULT_CHECKPOINT_PATH)


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "localhost"


def main() -> None:
    inject_custom_styles()
    artifacts = get_research_artifacts()

    try:
        engine = get_engine()
    except CheckpointError as exc:
        render_workstation_header(None)
        st.error(f"Model Checkpoint Error: {exc}")
        st.info(
            "Verify that `deploy/best_model.pt` exists, is uncorrupted, and matches "
            "canonical preprocessing version `v11_colab_fastdecode_crop512_resizefirst_clahe2`."
        )
        st.stop()

    runtime_status = get_runtime_status(
        f"{engine.provenance.checkpoint_sha256}:{engine.provenance.device}"
    )
    render_workstation_header(runtime_status)

    m_meta = runtime_status.model.metadata
    d_meta = runtime_status.device.metadata
    mess = runtime_status.messidor

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = PAGES[0]

    def _sync_from_sidebar() -> None:
        st.session_state["active_page"] = st.session_state["sidebar_nav_radio"]

    def _sync_from_top() -> None:
        st.session_state["active_page"] = st.session_state["top_nav_radio"]

    # Sidebar: diagnostics, provenance, mobile LAN access, and manual status refresh
    with st.sidebar:
        st.markdown("## Navigation")
        st.radio(
            "Select Workspace",
            options=PAGES,
            index=PAGES.index(st.session_state["active_page"]),
            key="sidebar_nav_radio",
            on_change=_sync_from_sidebar,
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("### Active Model (Verified)")
        st.markdown(
            f"- **Status:** `{runtime_status.model.state}`\n"
            f"- **Backbone:** `{engine.provenance.backbone}`\n"
            f"- **Checkpoint:** `{engine.provenance.checkpoint_name}`\n"
            f"- **SHA-256:** `{engine.provenance.checkpoint_sha256[:12]}...`\n"
            f"- **Device:** `{runtime_status.device.display_label}`\n"
            f"- **Heads:** `{m_meta.get('grade_count', 5)}-grade + binary (>={m_meta.get('binary_threshold', 0.50):.2f})`"
        )
        if not d_meta.get("cuda_available", False) and not d_meta.get("mps_available", False):
            st.caption("Local CPU inference active.")

        st.markdown("---")
        with st.expander("Mobile / Any-Device LAN Access", expanded=False):
            lan_ip = _detect_lan_ip()
            st.caption(
                f"Open on any phone or tablet on the same Wi-Fi:\n\n"
                f"`http://{lan_ip}:8505`"
            )

        if st.button("🔄 Recheck Runtime Status", use_container_width=True):
            get_runtime_status.clear()
            get_research_artifacts.clear()
            st.rerun()

        st.caption(f"Last verified: {runtime_status.checked_at_utc}")
        st.caption("Local-only processing · Zero cloud image transmission.")

    # Always-accessible compact top navigation bar (no sidebar needed on desktop or mobile!)
    st.radio(
        "Workspace",
        options=PAGES,
        index=PAGES.index(st.session_state["active_page"]),
        key="top_nav_radio",
        on_change=_sync_from_top,
        horizontal=True,
        label_visibility="collapsed",
    )

    active_page = st.session_state["active_page"]
    if active_page == "Project Overview":
        render_overview_page(engine.provenance, artifacts, runtime_status)
    elif active_page == "Retinal Image Analysis":
        render_analysis_page(engine)
    else:
        render_research_dashboard(artifacts, runtime_status)


if __name__ == "__main__":
    main()
