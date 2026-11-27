"""Academic PDF screening report generator for RetiScan-AI.

Produces a professionally formatted research screening report using ReportLab
with retinal imagery, 5-grade & binary predictions, IQA heuristic warnings,
optional Grad-CAM overlay, model provenance, timestamp, and prominent
non-clinical medical disclaimers. No patient PII is required or stored.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Dict, Optional
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from retiscan.config import (
    GRADCAM_DISCLAIMER,
    GRADE_NAMES,
    IQA_DISCLAIMER,
    MEDICAL_DISCLAIMER,
    MESSIDOR_DISCLAIMER,
)
from retiscan.inference import PredictionResult


def _pil_to_flowable(image: Image.Image, max_width: float = 160, max_height: float = 155) -> RLImage:
    rgb = image.convert("RGB")
    rgb.thumbnail((800, 800), Image.Resampling.LANCZOS)
    w, h = rgb.size
    factor = min(max_width / max(w, 1), max_height / max(h, 1))
    buf = BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return RLImage(buf, width=w * factor, height=h * factor)


def create_academic_pdf_report(
    prediction: PredictionResult,
    quality: Dict[str, Any],
    original_image: Image.Image,
    heatmap_image: Optional[Image.Image] = None,
    case_reference: str = "Anonymous FYP Case",
) -> bytes:
    """Generate an academic PDF screening report and return raw PDF bytes."""
    buff = BytesIO()
    doc = SimpleDocTemplate(
        buff,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title="RetiScan-AI Academic Screening Research Report",
        author="RetiScan-AI FYP Prototype",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#102A43"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#486581"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        name="SectionHead",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#102A43"),
        spaceBefore=10,
        spaceAfter=6,
    )
    notice_style = ParagraphStyle(
        name="NoticeBox",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#8B1E1E"),
    )
    body_style = ParagraphStyle(
        name="BodySmall",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#243B53"),
    )
    caption_style = ParagraphStyle(
        name="ImgCaption",
        parent=styles["Normal"],
        fontSize=8,
        leading=10.5,
        alignment=1,
        textColor=colors.HexColor("#486581"),
    )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    safe_ref = escape(str(case_reference).strip() or "Anonymous FYP Case")
    prov = prediction.provenance

    story = [
        Paragraph("RetiScan-AI | Academic Retinal Screening Report", title_style),
        Paragraph(
            "Explainable Diabetic Retinopathy Screening & Severity Classification Research Prototype",
            subtitle_style,
        ),
    ]

    # Prominent red-bordered medical disclaimer box
    disclaimer_table = Table([[Paragraph(escape(MEDICAL_DISCLAIMER), notice_style)]], colWidths=[523])
    disclaimer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF5F5")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#C53030")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([disclaimer_table, Spacer(1, 10)])

    # Case & Model Provenance Metadata
    meta_rows = [
        ["Case Reference (Anonymous)", safe_ref, "Generated (UTC)", generated_utc],
        [
            "Model Backbone",
            f"{prov.backbone} ({prov.checkpoint_name})",
            "Preprocess Version",
            prov.preprocess_version,
        ],
        [
            "Training Sources",
            ", ".join(s.upper() for s in prov.training_sources),
            "External Messidor-1",
            "Excluded from training (Evaluation PENDING)",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[120, 145, 110, 148], hAlign="LEFT")
    meta_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([meta_table, Spacer(1, 10)])

    # Prediction Summary
    story.append(Paragraph("1. Screening & Severity Classification Summary", section_style))
    iqa_warnings = quality.get("heuristic_warnings", [])
    iqa_summary = (
        "; ".join(iqa_warnings)
        if iqa_warnings
        else "No heuristic warning triggered (does NOT certify clinical image quality)"
    )

    summary_rows = [
        ["Predicted DR Grade (0–4)", f"Grade {prediction.grade_0_to_4} — {prediction.grade_name}"],
        ["Top-Class Probability (Uncalibrated)", f"{prediction.grade_confidence_uncalibrated:.2%}"],
        ["Binary DR Screening Score P(DR) (Uncalibrated)", f"{prediction.p_dr_uncalibrated:.2%}"],
        [
            "Binary Research Screening Flag",
            f"{'Positive (DR Flagged)' if prediction.dr_flag else 'Negative (Below Threshold)'} "
            f"[Research threshold >= {prediction.screening_threshold:.2f}]",
        ],
        ["Image Quality Assessment (Uncalibrated)", iqa_summary],
    ]
    summary_table = Table(summary_rows, colWidths=[215, 308], hAlign="LEFT")
    summary_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)

    # Five-Grade Probability Distribution
    story.append(Paragraph("2. Five-Grade Class Probabilities (Uncalibrated Softmax)", section_style))
    prob_rows = [["DR Grade", "Clinical Label (Research Taxonomy)", "Model Probability"]]
    for idx, name in enumerate(GRADE_NAMES):
        prob_val = float(prediction.grade_probabilities.get(str(idx), 0.0))
        marker = "  <-- Predicted" if idx == prediction.grade_0_to_4 else ""
        prob_rows.append([f"Grade {idx}", name, f"{prob_val:.2%}{marker}"])
    prob_table = Table(prob_rows, colWidths=[90, 260, 173], hAlign="LEFT")
    prob_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(prob_table)

    # Visual Evidence Panel (Original, Preprocessed, Optional Grad-CAM)
    story.append(Paragraph("3. Retinal Imagery & Explainability Panel", section_style))
    panels = [
        (_pil_to_flowable(original_image), "Original Uploaded Photograph"),
        (_pil_to_flowable(prediction.preprocessed_image), "Preprocessed Input (256x256 CLAHE)"),
    ]
    if heatmap_image is not None:
        panels.append((_pil_to_flowable(heatmap_image), "Grad-CAM Attention Overlay (Unvalidated)"))

    col_w = 523 / len(panels)
    img_row = [p[0] for p in panels]
    cap_row = [Paragraph(p[1], caption_style) for p in panels]
    img_table = Table([img_row, cap_row], colWidths=[col_w] * len(panels), hAlign="LEFT")
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(KeepTogether([img_table, Spacer(1, 6)]))

    # IQA Heuristic Metrics Table
    story.append(Paragraph("4. Research Image Quality Profiling (Uncalibrated Heuristics)", section_style))
    iqa_rows = [
        ["Metric", "Measured Value", "Heuristic Threshold"],
        ["Median Brightness (Illumination)", f"{quality.get('median_brightness', 0):.2f} / 255", "25 – 215"],
        ["Contrast (Grayscale Std Dev)", f"{quality.get('contrast_std', 0):.2f}", ">= 18"],
        ["Sharpness (Laplacian Variance)", f"{quality.get('laplacian_variance', 0):.2f}", ">= 35"],
        ["Visible Retinal Field Coverage", f"{quality.get('foreground_fraction', 0):.1%}", ">= 6%"],
    ]
    iqa_table = Table(iqa_rows, colWidths=[230, 145, 148], hAlign="LEFT")
    iqa_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F4F8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(iqa_table)
    story.append(Spacer(1, 8))

    # Closing Limitations & Qualifications
    story.append(Paragraph("5. Scientific Qualifications & Limitations", section_style))
    story.append(Paragraph(f"<b>Explainability:</b> {escape(GRADCAM_DISCLAIMER)}", body_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>Image Quality:</b> {escape(IQA_DISCLAIMER)}", body_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>External Validation:</b> {escape(MESSIDOR_DISCLAIMER)}", body_style))

    doc.build(story)
    return buff.getvalue()
