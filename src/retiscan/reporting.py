"""Ophthalmic PDF screening report generator for RetiScan-AI.

Produces a cleanly laid-out, overflow-free ReportLab PDF containing retinal
imagery, 5-grade & binary predictions, IQA metrics, optional Grad-CAM overlay,
model provenance, UTC timestamp, and mandatory scientific/medical disclaimers.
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


def _pil_to_flowable(image: Image.Image, max_width: float = 158, max_height: float = 150) -> RLImage:
    rgb = image.convert("RGB")
    rgb.thumbnail((800, 800), Image.Resampling.LANCZOS)
    w, h = rgb.size
    factor = min(max_width / max(w, 1), max_height / max(h, 1))
    buf = BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return RLImage(buf, width=w * factor, height=h * factor)


def _wrap_token(text: str) -> str:
    """Allow ReportLab to break long underscore-joined tokens cleanly inside table cells."""
    return escape(text).replace("_", "_<wbr/>")


def create_academic_pdf_report(
    prediction: PredictionResult,
    quality: Dict[str, Any],
    original_image: Image.Image,
    heatmap_image: Optional[Image.Image] = None,
    case_reference: str = "CASE-001",
) -> bytes:
    """Generate a professionally formatted PDF screening report and return raw PDF bytes."""
    buff = BytesIO()
    content_w = A4[0] - 72  # 523.27 pt with 36 pt left/right margins
    doc = SimpleDocTemplate(
        buff,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=32,
        bottomMargin=36,
        title="RetiScan-AI Retinal Screening Report",
        author="RetiScan-AI Workstation",
    )

    styles = getSampleStyleSheet()
    header_title = ParagraphStyle(
        name="HeaderTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=15.5,
        leading=19,
        textColor=colors.white,
        alignment=0,
        spaceAfter=2,
    )
    header_sub = ParagraphStyle(
        name="HeaderSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#D9E8F5"),
        alignment=0,
    )
    section_style = ParagraphStyle(
        name="SectionHead",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.8,
        leading=14,
        textColor=colors.HexColor("#0F2942"),
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True,
    )
    cell_label = ParagraphStyle(
        name="CellLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#102A43"),
        splitLongWords=1,
    )
    cell_val = ParagraphStyle(
        name="CellVal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#243B53"),
        splitLongWords=1,
    )
    cell_head = ParagraphStyle(
        name="CellHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.3,
        leading=11,
        textColor=colors.white,
    )
    notice_style = ParagraphStyle(
        name="NoticeBox",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.8,
        textColor=colors.HexColor("#742A2A"),
    )
    body_style = ParagraphStyle(
        name="BodySmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.1,
        leading=11,
        textColor=colors.HexColor("#334E68"),
    )
    caption_style = ParagraphStyle(
        name="ImgCaption",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#486581"),
    )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    safe_ref = escape(str(case_reference).strip() or "CASE-001")
    prov = prediction.provenance

    # 1. Polished Navy Header Banner
    banner = Table(
        [
            [
                [
                    Paragraph("RetiScan-AI | Ophthalmic Retinal Screening Report", header_title),
                    Paragraph(
                        "Explainable Diabetic Retinopathy Severity Classification &amp; Screening Summary",
                        header_sub,
                    ),
                ]
            ]
        ],
        colWidths=[content_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F2942")),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 11),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
            ]
        )
    )

    story = [banner, Spacer(1, 9)]

    # 2. Case & Model Provenance Metadata (all cells wrapped via Paragraph -> zero overflow!)
    meta_rows = [
        [
            Paragraph("Case Reference", cell_label),
            Paragraph(safe_ref, cell_val),
            Paragraph("Generated (UTC)", cell_label),
            Paragraph(escape(generated_utc), cell_val),
        ],
        [
            Paragraph("Model Backbone", cell_label),
            Paragraph(_wrap_token(f"{prov.backbone} ({prov.checkpoint_name})"), cell_val),
            Paragraph("Preprocess Version", cell_label),
            Paragraph(_wrap_token(prov.preprocess_version), cell_val),
        ],
        [
            Paragraph("Training Sources", cell_label),
            Paragraph(escape(", ".join(s.upper() for s in prov.training_sources)), cell_val),
            Paragraph("External Messidor-1", cell_label),
            Paragraph("Excluded from training (Evaluation PENDING)", cell_val),
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[96, 152, 98, content_w - 346], hAlign="LEFT")
    meta_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([meta_table, Spacer(1, 8)])

    # 3. Screening & Severity Classification Summary
    story.append(Paragraph("1. Screening &amp; Severity Classification Summary", section_style))
    iqa_warnings = quality.get("heuristic_warnings", [])
    iqa_summary = (
        "; ".join(iqa_warnings)
        if iqa_warnings
        else "No heuristic warning triggered (does NOT certify clinical image quality)"
    )

    summary_rows = [
        [
            Paragraph("Predicted DR Grade (0–4)", cell_label),
            Paragraph(escape(f"Grade {prediction.grade_0_to_4} — {prediction.grade_name}"), cell_val),
        ],
        [
            Paragraph("Top-Class Confidence (Uncalibrated)", cell_label),
            Paragraph(f"{prediction.grade_confidence_uncalibrated:.2%}", cell_val),
        ],
        [
            Paragraph("Binary DR Probability P(DR) (Uncalibrated)", cell_label),
            Paragraph(f"{prediction.p_dr_uncalibrated:.2%}", cell_val),
        ],
        [
            Paragraph("Binary Screening Flag", cell_label),
            Paragraph(
                escape(
                    f"{'Positive (DR Flagged)' if prediction.dr_flag else 'Negative (Below Threshold)'} "
                    f"[Threshold >= {prediction.screening_threshold:.2f}]"
                ),
                cell_val,
            ),
        ],
        [
            Paragraph("Image Quality Assessment", cell_label),
            Paragraph(escape(iqa_summary), cell_val),
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[205, content_w - 205], hAlign="LEFT")
    summary_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)

    # 4. Five-Grade Probability Distribution
    story.append(Paragraph("2. Five-Grade ICDR Probability Distribution", section_style))
    prob_rows = [
        [
            Paragraph("DR Grade", cell_head),
            Paragraph("ICDR Severity Label", cell_head),
            Paragraph("Model Probability", cell_head),
        ]
    ]
    for idx, name in enumerate(GRADE_NAMES):
        prob_val = float(prediction.grade_probabilities.get(str(idx), 0.0))
        is_pred = idx == prediction.grade_0_to_4
        marker = "  (Predicted)" if is_pred else ""
        st_use = cell_label if is_pred else cell_val
        prob_rows.append(
            [
                Paragraph(f"Grade {idx}", st_use),
                Paragraph(escape(name), st_use),
                Paragraph(f"{prob_val:.2%}{marker}", st_use),
            ]
        )
    prob_table = Table(prob_rows, colWidths=[90, 265, content_w - 355], hAlign="LEFT")
    prob_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153E66")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(prob_table)

    # 5. Visual Evidence Panel (Original, Preprocessed, Optional Grad-CAM)
    story.append(Paragraph("3. Retinal Imagery &amp; Explainability Panel", section_style))
    panels = [
        (_pil_to_flowable(original_image), "Original Retinal Photograph"),
        (_pil_to_flowable(prediction.preprocessed_image), "Preprocessed Input (256x256 CLAHE)"),
    ]
    if heatmap_image is not None:
        panels.append((_pil_to_flowable(heatmap_image), "Grad-CAM Attention Overlay"))

    col_w = content_w / len(panels)
    img_table = Table(
        [[p[0] for p in panels], [Paragraph(p[1], caption_style) for p in panels]],
        colWidths=[col_w] * len(panels),
        hAlign="LEFT",
    )
    img_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFBFD")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(KeepTogether([img_table, Spacer(1, 6)]))

    # 6. Image Quality Profiling Metrics (keep heading + table together so heading never orphans)
    iqa_heading = Paragraph("4. Image Quality Profiling Metrics", section_style)
    iqa_rows = [
        [
            Paragraph("Quality Metric", cell_head),
            Paragraph("Measured Value", cell_head),
            Paragraph("Reference Range", cell_head),
        ],
        [
            Paragraph("Median Brightness (Illumination)", cell_val),
            Paragraph(f"{quality.get('median_brightness', 0):.2f} / 255", cell_val),
            Paragraph("25 – 215", cell_val),
        ],
        [
            Paragraph("Contrast (Grayscale Std Dev)", cell_val),
            Paragraph(f"{quality.get('contrast_std', 0):.2f}", cell_val),
            Paragraph(">= 18", cell_val),
        ],
        [
            Paragraph("Sharpness (Laplacian Variance)", cell_val),
            Paragraph(f"{quality.get('laplacian_variance', 0):.2f}", cell_val),
            Paragraph(">= 35", cell_val),
        ],
        [
            Paragraph("Visible Retinal Field Coverage", cell_val),
            Paragraph(f"{quality.get('foreground_fraction', 0):.1%}", cell_val),
            Paragraph(">= 6%", cell_val),
        ],
    ]
    iqa_table = Table(iqa_rows, colWidths=[235, 140, content_w - 375], hAlign="LEFT")
    iqa_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153E66")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(KeepTogether([iqa_heading, iqa_table, Spacer(1, 8)]))

    # 7. Scientific & Clinical Notice Footer Block
    notice_block = Table(
        [
            [
                [
                    Paragraph(f"<b>Clinical &amp; Regulatory Notice:</b> {escape(MEDICAL_DISCLAIMER)}", notice_style),
                    Spacer(1, 3),
                    Paragraph(f"<b>Explainability:</b> {escape(GRADCAM_DISCLAIMER)}", body_style),
                    Spacer(1, 2),
                    Paragraph(f"<b>Image Quality:</b> {escape(IQA_DISCLAIMER)}", body_style),
                    Spacer(1, 2),
                    Paragraph(f"<b>External Validation:</b> {escape(MESSIDOR_DISCLAIMER)}", body_style),
                ]
            ]
        ],
        colWidths=[content_w],
    )
    notice_block.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8F8")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#E53E3E")),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(KeepTogether([notice_block]))

    def _draw_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(36, 18, f"RetiScan-AI Screening Report | Case: {case_reference} | {generated_utc}")
        canvas.drawRightString(A4[0] - 36, 18, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buff.getvalue()
