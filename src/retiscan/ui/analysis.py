"""Page 2: Real-Time Ophthalmic Screening Workstation — Single, Batch & Live Camera."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from retiscan.config import (
    BINARY_RESEARCH_THRESHOLD,
    GRADE_NAMES,
    MAX_UPLOAD_BYTES,
)
from retiscan.explainability import GradCAMExplainer
from retiscan.inference import RetiScanEngine
from retiscan.quality import describe_iqa_metrics, quality_profile
from retiscan.reporting import create_academic_pdf_report
from retiscan.security import (
    LocalHistoryStore,
    UploadValidationError,
    validate_upload_bytes,
)
from retiscan.ui.styles import render_severity_card


def render_analysis_page(engine: RetiScanEngine) -> None:
    """Render the interactive real-time retinal screening workstation."""
    st.subheader("Retinal Image Analysis")

    tab_single, tab_batch, tab_camera = st.tabs(
        [
            "🔬 Single Image Screening",
            "⚡ Real-Time Batch Queue",
            "📷 Live Camera Capture",
        ]
    )

    history_store = LocalHistoryStore()

    with tab_single:
        _render_single_image_mode(engine, history_store)

    with tab_batch:
        _render_batch_screening_mode(engine)

    with tab_camera:
        _render_live_camera_mode(engine, history_store)


def _render_single_image_mode(engine: RetiScanEngine, history_store: LocalHistoryStore) -> None:
    col_up, col_ref = st.columns([3.2, 1.5])
    with col_up:
        uploaded = st.file_uploader(
            "Upload Retinal Fundus Photograph (JPG, PNG, TIFF — max 12 MB)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            help="Processed locally in memory. Images are not stored on disk.",
            key="single_fundus_uploader",
        )
    with col_ref:
        case_reference = st.text_input(
            "Case Reference ID",
            value="CASE-001",
            max_chars=64,
            help="Use an anonymized case identifier.",
            key="single_case_ref",
        )
        auto_gradcam = st.checkbox(
            "Auto-generate Grad-CAM",
            value=False,
            help="Automatically computes spatial attention overlay on upload.",
            key="single_auto_gradcam",
        )

    if uploaded is None:
        _render_local_history_section(history_store)
        return

    _run_workstation_analysis(
        engine=engine,
        raw_bytes=uploaded.getvalue(),
        filename=uploaded.name,
        case_reference=case_reference,
        auto_gradcam=auto_gradcam,
        history_store=history_store,
        key_prefix="single",
    )


def _render_live_camera_mode(engine: RetiScanEngine, history_store: LocalHistoryStore) -> None:
    st.caption(
        "Capture a live frame from a connected retinal camera or optical adapter for instant local screening."
    )
    cam_col, opt_col = st.columns([3, 1.5])
    with cam_col:
        cam_photo = st.camera_input("Capture Retinal Image", key="realtime_camera_input")
    with opt_col:
        case_ref = st.text_input(
            "Case Reference ID",
            value="CAM-001",
            max_chars=64,
            key="cam_case_ref",
        )
        auto_cam = st.checkbox("Auto-generate Grad-CAM", value=False, key="cam_auto_gradcam")

    if cam_photo is None:
        return

    _run_workstation_analysis(
        engine=engine,
        raw_bytes=cam_photo.getvalue(),
        filename="camera_capture.jpg",
        case_reference=case_ref,
        auto_gradcam=auto_cam,
        history_store=history_store,
        key_prefix="camera",
    )


def _run_workstation_analysis(
    engine: RetiScanEngine,
    raw_bytes: bytes,
    filename: str,
    case_reference: str,
    auto_gradcam: bool,
    history_store: LocalHistoryStore,
    key_prefix: str,
) -> None:
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        st.error(
            f"Upload rejected: file size ({len(raw_bytes) / (1024 * 1024):.2f} MB) "
            f"exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )
        return

    try:
        validated = validate_upload_bytes(raw_bytes, filename=filename)
    except UploadValidationError as exc:
        st.error(f"Invalid image upload: {exc}")
        return

    image_digest = hashlib.sha256(validated.raw_bytes).hexdigest()[:16]
    digest_key = f"{key_prefix}_last_image_digest"
    cam_key = f"{key_prefix}_gradcam_result"

    if st.session_state.get(digest_key) != image_digest:
        st.session_state[digest_key] = image_digest
        st.session_state[cam_key] = None

    with st.spinner("Running preprocessing, image quality checks, and ResNet50 inference..."):
        quality = quality_profile(validated.raw_bytes)
        prediction = engine.predict(validated.raw_bytes, screening_threshold=BINARY_RESEARCH_THRESHOLD)

    if auto_gradcam and st.session_state.get(cam_key) is None:
        with st.spinner("Generating Grad-CAM attribution overlay..."):
            try:
                st.session_state[cam_key] = GradCAMExplainer(engine).explain(
                    validated.raw_bytes, target_grade=prediction.grade_0_to_4
                )
            except Exception as exc:
                st.error(f"Grad-CAM generation failed: {exc}")

    cam_result = st.session_state.get(cam_key)

    # --- SINGLE-SCREEN OPHTHALMIC WORKSTATION SPLIT ---
    col_viewer, col_panel = st.columns([1.22, 1.0], gap="large")

    with col_viewer:
        view_options = ["Side-by-Side (Original + Enhanced)", "Original", "Enhanced (256×256 CLAHE)"]
        if cam_result is not None:
            view_options.append("Grad-CAM Overlay")

        selected_view = st.radio(
            "Image View",
            options=view_options,
            index=len(view_options) - 1 if (cam_result is not None and auto_gradcam) else 0,
            horizontal=True,
            key=f"{key_prefix}_view_mode",
            label_visibility="collapsed",
        )

        if selected_view == "Side-by-Side (Original + Enhanced)":
            v1, v2 = st.columns(2)
            v1.image(
                validated.display_image,
                caption=f"Original ({validated.width}×{validated.height}, {validated.original_format})",
                use_container_width=True,
            )
            v2.image(
                prediction.preprocessed_image,
                caption=f"CLAHE Enhanced ({prediction.provenance.image_size}×{prediction.provenance.image_size})",
                use_container_width=True,
            )
        elif selected_view == "Original":
            st.image(
                validated.display_image,
                caption=f"Original Photograph ({validated.width}×{validated.height}, {validated.original_format})",
                use_container_width=True,
            )
        elif selected_view == "Enhanced (256×256 CLAHE)":
            st.image(
                prediction.preprocessed_image,
                caption="CLAHE Enhanced Model Input (256×256)",
                use_container_width=True,
            )
        elif selected_view == "Grad-CAM Overlay" and cam_result is not None:
            g1, g2 = st.columns(2)
            g1.image(validated.display_image, caption="Original Photograph", use_container_width=True)
            g2.image(
                cam_result.overlay_image,
                caption=f"Grad-CAM Attention Map — Grade {cam_result.target_grade} ({cam_result.target_layer_name})",
                use_container_width=True,
            )

        # Compact Image Quality Strip (clean inline readout, no alert banners)
        warnings_list = [w.replace(" (heuristic)", "") for w in quality["heuristic_warnings"]]
        status_html = (
            f"<span style='color:#b45309;font-weight:600;'>Advisories: {' · '.join(warnings_list)}</span>"
            if warnings_list
            else "<span style='color:#0f766e;font-weight:600;'>No quality advisories</span>"
        )
        st.markdown(
            f'<div class="ws-iqa-strip">'
            f"<strong>Image Quality Profile:</strong> "
            f"Brightness <code>{quality['median_brightness']:.1f}</code> · "
            f"Contrast <code>{quality['contrast_std']:.1f}</code> · "
            f"Sharpness <code>{quality['laplacian_variance']:.1f}</code> · "
            f"Field Coverage <code>{quality['foreground_fraction']:.0%}</code> "
            f"— {status_html}"
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Detailed Image Quality Metrics", expanded=False):
            st.dataframe(pd.DataFrame(describe_iqa_metrics(quality)), use_container_width=True, hide_index=True)

    with col_panel:
        render_severity_card(
            grade_idx=prediction.grade_0_to_4,
            grade_name=prediction.grade_name,
            confidence=prediction.grade_confidence_uncalibrated,
            inference_ms=prediction.inference_ms,
            device=prediction.provenance.device,
            description=prediction.grade_description,
        )

        b1, b2 = st.columns(2)
        b1.metric(
            "DR Screening Probability",
            f"{prediction.p_dr_uncalibrated:.1%}",
            f"Threshold >= {prediction.screening_threshold:.2f}",
        )
        b2.metric(
            "Screening Decision",
            "Positive" if prediction.dr_flag else "Negative",
            f"Above {prediction.screening_threshold:.2f} threshold"
            if prediction.dr_flag
            else f"Below {prediction.screening_threshold:.2f} threshold",
        )
        st.progress(
            min(max(float(prediction.p_dr_uncalibrated), 0.0), 1.0),
            text=f"DR Screening Score: {prediction.p_dr_uncalibrated:.1%} (Cutoff: 50%)",
        )

        st.markdown("**ICDR Grade Probability Distribution**")
        for i in range(5):
            prob = float(prediction.grade_probabilities[str(i)])
            marker = " ◀" if i == prediction.grade_0_to_4 else ""
            st.progress(min(max(prob, 0.0), 1.0), text=f"Grade {i} — {GRADE_NAMES[i]}: {prob:.1%}{marker}")

        st.markdown("---")
        act1, act2 = st.columns(2)
        with act1:
            if st.button(
                "🔥 Generate Grad-CAM" if cam_result is None else "🔄 Refresh Grad-CAM",
                type="primary",
                use_container_width=True,
                key=f"{key_prefix}_btn_cam",
            ):
                with st.spinner("Generating Grad-CAM attention overlay..."):
                    try:
                        st.session_state[cam_key] = GradCAMExplainer(engine).explain(
                            validated.raw_bytes, target_grade=prediction.grade_0_to_4
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Grad-CAM failed: {exc}")
        with act2:
            try:
                pdf_bytes = create_academic_pdf_report(
                    prediction=prediction,
                    quality=quality,
                    original_image=validated.display_image,
                    heatmap_image=cam_result.overlay_image if cam_result is not None else None,
                    case_reference=case_reference,
                )
                st.download_button(
                    label="📄 Download Screening Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"retiscan_report_grade{prediction.grade_0_to_4}_{image_digest[:8]}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"{key_prefix}_pdf_dl",
                )
            except Exception as exc:
                st.error(f"PDF generation error: {exc}")

        st.caption("Grad-CAM highlights model attention regions for clinical review; confirm all findings via ophthalmologic exam.")

    st.markdown("---")
    opt_in = st.checkbox(
        "Save anonymized case summary to local session log (no image stored)",
        value=False,
        key=f"{key_prefix}_opt_in_local_history",
    )
    if opt_in and st.button("Save Case Summary", key=f"{key_prefix}_save_hist"):
        history_store.append(
            {
                "case_reference": case_reference,
                "grade_0_to_4": prediction.grade_0_to_4,
                "grade_name": prediction.grade_name,
                "grade_confidence_uncalibrated": prediction.grade_confidence_uncalibrated,
                "p_dr_uncalibrated": prediction.p_dr_uncalibrated,
                "dr_flag": prediction.dr_flag,
                "iqa_warning_count": len(quality["heuristic_warnings"]),
                "model_backbone": prediction.provenance.backbone,
            }
        )
        st.success("Anonymized case summary saved to local session log.")

    _render_local_history_section(history_store)


def _render_batch_screening_mode(engine: RetiScanEngine) -> None:
    st.caption(
        "Upload multiple retinal fundus photographs to run real-time batch screening with live throughput telemetry."
    )
    batch_files = st.file_uploader(
        "Upload Multiple Retinal Images (JPG, PNG, TIFF — max 12 MB each)",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
        key="batch_fundus_uploader",
    )
    if not batch_files:
        return

    progress = st.progress(0.0, text="Initializing batch screening queue...")
    rows = []
    total = len(batch_files)
    for idx, f in enumerate(batch_files, start=1):
        raw = f.getvalue()
        try:
            val = validate_upload_bytes(raw, filename=f.name)
            iqa = quality_profile(val.raw_bytes)
            pred = engine.predict(val.raw_bytes, screening_threshold=BINARY_RESEARCH_THRESHOLD)
            clean_warn = [w.replace(" (heuristic)", "") for w in iqa["heuristic_warnings"]]
            rows.append(
                {
                    "Filename": val.safe_filename,
                    "Status": "OK",
                    "Predicted Grade": f"{pred.grade_0_to_4} ({pred.grade_name})",
                    "Confidence": round(pred.grade_confidence_uncalibrated, 4),
                    "DR Probability": round(pred.p_dr_uncalibrated, 4),
                    "Screening Flag (>=0.50)": "Positive" if pred.dr_flag else "Negative",
                    "Quality Advisories": "; ".join(clean_warn) or "None",
                    "Latency (ms)": pred.inference_ms,
                }
            )
        except UploadValidationError as exc:
            rows.append(
                {
                    "Filename": f.name,
                    "Status": f"REJECTED: {exc}",
                    "Predicted Grade": "—",
                    "Confidence": None,
                    "DR Probability": None,
                    "Screening Flag (>=0.50)": "—",
                    "Quality Advisories": "—",
                    "Latency (ms)": None,
                }
            )
        progress.progress(idx / total, text=f"Processed {idx}/{total}: {f.name}")

    progress.empty()
    df = pd.DataFrame(rows)
    ok_latencies = df["Latency (ms)"].dropna()
    if not ok_latencies.empty:
        mean_ms = float(ok_latencies.mean())
        throughput = 1000.0 / max(mean_ms, 1e-3)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images Processed", f"{len(ok_latencies)} / {total}")
        c2.metric("Mean Latency", f"{mean_ms:.1f} ms")
        c3.metric("Throughput", f"{throughput:.1f} img/s")
        c4.metric("Positive Flags (>=0.50)", int((df["Screening Flag (>=0.50)"] == "Positive").sum()))

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        label="📥 Download Batch Screening Summary (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="retiscan_batch_screening_summary.csv",
        mime="text/csv",
        key="batch_csv_dl",
    )


def _render_local_history_section(history_store: LocalHistoryStore) -> None:
    entries = history_store.load()
    if not entries:
        return
    with st.expander(f"Local Session Log ({len(entries)} entries)", expanded=False):
        st.caption("Contains anonymized case summaries saved by the operator. No retinal images are stored.")
        st.dataframe(pd.DataFrame(entries), use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear Session Log"):
            history_store.clear()
            st.success("Local session log cleared.")
            st.rerun()
