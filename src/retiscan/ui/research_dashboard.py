"""Page 3: Data-Driven Research Results, Model Comparison, Audits & Dynamic Status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from retiscan.research_data import (
    ResearchArtifacts,
    build_model_comparison_table,
    parse_iqa_cohort_summary,
)
from retiscan.runtime_status import SystemRuntimeStatus


def _fmt_int(val) -> str:
    return f"{int(val):,}" if val is not None else "NOT YET EVALUATED"


def render_research_dashboard(
    artifacts: ResearchArtifacts,
    runtime_status: SystemRuntimeStatus,
) -> None:
    """Render verified experimental results loaded directly from archived files."""
    st.subheader("Research Results & Experimental Audit Dashboard")
    st.caption(
        "All metrics, confusion matrices, training histories, and component statuses below are "
        "computed dynamically from verified files in `results/`, `models/`, and `train_config.json`."
    )

    # 1. Dynamic External Messidor-1 Status (clean inline readout, no alert banners)
    mess = runtime_status.messidor
    missing_str = (" — Missing: " + "; ".join(mess.missing_requirements)) if mess.missing_requirements else ""
    st.markdown(
        f"**External Validation:** {mess.display_label} (`{mess.state}` · Source: `{mess.evidence_source}`){missing_str}"
    )

    # Research Completion Overview Table (VERIFIED / PENDING / IMAGES_ONLY / VALIDATION_FAILED)
    st.markdown("### 1. Research Completion & Verification Overview")
    overview_rows = [
        {
            "Area": s.component,
            "Status": s.state,
            "Summary": s.display_label,
            "Evidence Source": s.evidence_source,
        }
        for s in runtime_status.as_list()
    ]
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

    # 2. ResNet50 vs EfficientNet-B0 Internal Held-Out Comparison
    st.markdown("### 2. Model Comparison: ResNet50 vs EfficientNet-B0 (Internal Held-Out Test)")
    if runtime_status.research.state == "VALIDATION_FAILED":
        st.error(f"Research evidence validation failed: {runtime_status.research.evidence_summary}")
        return

    comp_df = build_model_comparison_table(artifacts.internal_test_comparison)
    if not comp_df.empty:
        st.caption("Source: `results/internal_test_model_comparison.json` (VERIFIED)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        short_model = {
            "ResNet50 (Selected)": "ResNet50",
            "EfficientNet-B0 (Baseline)": "EffNet-B0",
        }
        short_ds = {
            "APTOS 2019 (Internal Held-Out)": "APTOS",
            "EyePACS 2015 (Internal Held-Out)": "EyePACS",
        }
        chart_df = comp_df[["Model", "Dataset", "Macro-F1", "QWK", "Binary ROC-AUC", "5-Grade Acc"]].copy()
        chart_df["Cohort"] = (
            chart_df["Model"].map(short_model).fillna(chart_df["Model"])
            + " ("
            + chart_df["Dataset"].map(short_ds).fillna(chart_df["Dataset"])
            + ")"
        )
        st.bar_chart(
            chart_df.set_index("Cohort")[["5-Grade Acc", "Macro-F1", "QWK", "Binary ROC-AUC"]],
            stack=False,
            use_container_width=True,
        )

        # Dynamically generated APTOS vs EyePACS domain-shift callout (zero hard-coded metrics!)
        r50 = artifacts.internal_test_comparison.get("resnet50", {})
        r50_apt = r50.get("aptos")
        r50_eye = r50.get("eyepacs")
        if r50_apt and r50_eye:
            val_scores = {}
            if not artifacts.validation_comparison.empty and {"model", "val_score"}.issubset(
                artifacts.validation_comparison.columns
            ):
                val_scores = dict(
                    zip(artifacts.validation_comparison["model"], artifacts.validation_comparison["val_score"])
                )
            val_note = (
                f" Validation selection score: ResNet50 `{val_scores['resnet50']:.4f}` vs "
                f"EfficientNet-B0 `{val_scores['efficientnet_b0']:.4f}`."
                if "resnet50" in val_scores and "efficientnet_b0" in val_scores
                else ""
            )
            st.caption(
                f"APTOS vs EyePACS Domain Shift: "
                f"ResNet50 QWK {r50_apt['grade5_qwk']:.4f} / AUROC {r50_apt['binary_auroc']:.4f} "
                f"on APTOS 2019 (n={int(r50_apt['n']):,}) vs QWK {r50_eye['grade5_qwk']:.4f} / "
                f"AUROC {r50_eye['binary_auroc']:.4f} on EyePACS 2015 (n={int(r50_eye['n']):,}).{val_note}"
            )
    else:
        st.warning("Internal held-out comparison metrics are NOT YET EVALUATED or unavailable.")

    # 3. Confusion Matrices
    st.markdown("### 3. Internal Held-Out Confusion Matrices")
    figs = artifacts.figure_paths
    tab_r50, tab_eff = st.tabs(["ResNet50 (Selected Model)", "EfficientNet-B0 (Baseline)"])
    with tab_r50:
        c1, c2 = st.columns(2)
        if "resnet50_aptos_cm" in figs:
            c1.image(str(figs["resnet50_aptos_cm"]), caption="ResNet50 — APTOS Held-Out", use_container_width=True)
        if "resnet50_eyepacs_cm" in figs:
            c2.image(str(figs["resnet50_eyepacs_cm"]), caption="ResNet50 — EyePACS Held-Out", use_container_width=True)
    with tab_eff:
        c1, c2 = st.columns(2)
        if "efficientnet_aptos_cm" in figs:
            c1.image(str(figs["efficientnet_aptos_cm"]), caption="EfficientNet-B0 — APTOS Held-Out", use_container_width=True)
        if "efficientnet_eyepacs_cm" in figs:
            c2.image(str(figs["efficientnet_eyepacs_cm"]), caption="EfficientNet-B0 — EyePACS Held-Out", use_container_width=True)

    # 4. Training & Validation Learning Curves
    st.markdown("### 4. Training History & Validation Selection Score")
    if not artifacts.resnet50_history.empty and not artifacts.efficientnet_history.empty:
        r_hist = artifacts.resnet50_history.copy()
        e_hist = artifacts.efficientnet_history.copy()
        r_hist["step"] = range(1, len(r_hist) + 1)
        e_hist["step"] = range(1, len(e_hist) + 1)

        val_curve = pd.DataFrame(
            {
                "Epoch Step (2 Head + 10 Finetune)": r_hist["step"],
                "ResNet50 val_score": r_hist["val_score"].values,
                "EfficientNet-B0 val_score": e_hist["val_score"].values,
            }
        ).set_index("Epoch Step (2 Head + 10 Finetune)")
        st.line_chart(val_curve, use_container_width=True)

        with st.expander("View Full Per-Epoch Training Logs (CSV)", expanded=False):
            t1, t2 = st.tabs(["ResNet50 History", "EfficientNet-B0 History"])
            t1.dataframe(r_hist, use_container_width=True, hide_index=True)
            t2.dataframe(e_hist, use_container_width=True, hide_index=True)
    else:
        st.info("Training history CSVs are NOT YET EVALUATED / unavailable.")

    # 5. Dataset Provenance, Deduplication & Quarantine Audit
    st.markdown("### 5. Dataset Provenance, Splits & Deduplication Audit")
    audit = artifacts.dataset_audit
    dedup = artifacts.duplicate_audit
    splits = audit.get("split_counts", {})

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Records Before Dedup", _fmt_int(dedup.get("records_before")))
    d2.metric("Records After Dedup", _fmt_int(dedup.get("records_after")))
    q_rec = dedup.get("quarantined_records")
    q_grp = dedup.get("quarantined_groups")
    d3.metric(
        "Quarantined Label Conflicts",
        f"{int(q_rec)} ({int(q_grp)} groups)" if q_rec is not None and q_grp is not None else "NOT YET EVALUATED",
    )
    d4.metric("Cross-Source Overlaps", _fmt_int(dedup.get("cross_source_groups")))

    st.markdown(
        f"""
        - **Cohort Splits:** Train = `{_fmt_int(splits.get('train'))}` | Validation = `{_fmt_int(splits.get('val'))}` | Internal Held-Out Test = `{_fmt_int(splits.get('test'))}` *(Source: `results/training_dataset_audit.json`)*
        - **Deduplication Policy:** {dedup.get('policy', 'NOT YET EVALUATED')}
        - **Patient Independence:** EyePACS = `{audit.get('patient_independence', {}).get('eyepacs', 'NOT YET EVALUATED')}`; APTOS = `{audit.get('patient_independence', {}).get('aptos', 'NOT YET EVALUATED')}`
        - **Training Config (`train_config.json`):** Device = `{artifacts.completion_status.get('device', 'N/A')}`, Seed = `{artifacts.train_config.get('seed', 'N/A')}`, Image Size = `{artifacts.train_config.get('image_size', 'N/A')}`, Head Epochs = `{artifacts.train_config.get('head_epochs', 'N/A')}`, Finetune Epochs = `{artifacts.train_config.get('finetune_epochs', 'N/A')}`
        """
    )

    # 6. Archived Visual Audits
    st.markdown("### 6. Archived Explainability, Preprocessing & IQA Audits")
    audit_tabs = st.tabs(["Validation Grad-CAM Samples", "Preprocessing Visual Audit", "IQA Cohort Profiles"])
    with audit_tabs[0]:
        st.caption(artifacts.gradcam_status.get("note", "Model attention, NOT validated lesion localization."))
        gc1, gc2 = st.columns(2)
        if "gradcam_aptos" in figs:
            gc1.image(str(figs["gradcam_aptos"]), caption="Archived Grad-CAM — APTOS Validation", use_container_width=True)
        if "gradcam_eyepacs" in figs:
            gc2.image(str(figs["gradcam_eyepacs"]), caption="Archived Grad-CAM — EyePACS Validation", use_container_width=True)
    with audit_tabs[1]:
        if "preprocessing_audit" in figs:
            st.image(str(figs["preprocessing_audit"]), caption="Archived Preprocessing Visual Audit (v11 CLAHE Pipeline)", use_container_width=True)
    with audit_tabs[2]:
        iqa_parsed = parse_iqa_cohort_summary(artifacts.iqa_profiles)
        if not iqa_parsed.empty:
            st.caption("Sampled cohort IQA heuristic profiles from `results/iqa_research_profiles.csv` (uncalibrated).")
            st.dataframe(iqa_parsed, use_container_width=True, hide_index=True)

    # 7. Documented Research Limitations
    st.markdown("### 7. Documented Research Limitations")
    st.markdown(
        f"""
        1. **External Validation ({mess.state}):** {mess.explanation}
        2. **Uncalibrated Probabilities & Decision Thresholds:** Neither the 5-grade softmax probabilities nor the binary `0.50` threshold have been clinically calibrated.
        3. **Uncalibrated IQA Heuristics:** Blur, brightness, contrast, and foreground-coverage checks are informational heuristics and are not validated against a clinical gradability benchmark.
        4. **Unvalidated Grad-CAM Attribution:** Grad-CAM maps indicate network feature attention, not clinically verified retinal lesion localization.
        5. **APTOS Subject Independence:** Patient-level identifiers are unavailable in APTOS 2019 (verified on EyePACS).
        6. **Dataset Domain Shift:** Observed metric degradation on EyePACS 2015 compared to APTOS 2019 demonstrates sensitivity to imaging heterogeneity and class imbalance.
        """
    )
