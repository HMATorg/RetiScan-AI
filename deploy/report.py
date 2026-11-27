"""Research-only PDF screening report; no patient identity is stored."""
from datetime import datetime, timezone
from io import BytesIO
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether

DISCLAIMER = ('RESEARCH PROTOTYPE ONLY. This screening support result is not a clinical '
              'diagnosis, is not a medical device approval, and must not replace examination '
              'by a qualified eye-care professional. Model probabilities are not calibrated clinical risks.')

def _image_flowable(pil_image, max_width=220, max_height=185):
    image = Image.open(pil_image).convert('RGB') if hasattr(pil_image,'read') else pil_image.convert('RGB')
    w, h = image.size
    factor = min(max_width/w, max_height/h)
    data = BytesIO()
    image.save(data, format='PNG'); data.seek(0)
    return RLImage(data, width=w*factor, height=h*factor)

def create_report(prediction, original, heatmap=None, case_reference='Anonymous case'):
    """Return PDF bytes from an inference result and PIL images."""
    if prediction.get('status') != 'ok':
        raise ValueError('A PDF grading report requires an accepted prediction.')
    buff = BytesIO()
    doc = SimpleDocTemplate(buff, pagesize=A4, rightMargin=39, leftMargin=39,
                            topMargin=40, bottomMargin=45)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Notice', parent=styles['Normal'], fontSize=9,
                              textColor=colors.HexColor('#9D2F2F'), leading=13, spaceAfter=10))
    styles.add(ParagraphStyle(name='SmallGray', parent=styles['Normal'], fontSize=8,
                              textColor=colors.HexColor('#4D5662'), leading=11))
    story = [Paragraph('RetiScan-AI | Retinal Screening Research Report',styles['Title']),
             Spacer(1,12), Paragraph(DISCLAIMER,styles['Notice']),
             Paragraph('Case reference: '+str(case_reference).replace('&','&amp;').replace('<','&lt;'),styles['Normal']),
             Paragraph('Generated (UTC): '+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M'),styles['Normal']),
             Spacer(1,14)]
    rows = [
        ['Predicted DR grade', f"{prediction['grade']} — {prediction['grade_name']}"],
        ['Top-class model probability', f"{prediction['confidence']:.1%}"],
        ['Model-derived P(DR)', f"{prediction['p_dr']:.1%}"],
        ['Binary screening flag', 'Positive' if prediction['screening_flag'] else 'Negative'],
        ['Binary decision threshold', f"{prediction['screening_threshold']:.2f}"],
        ['Image-quality result', prediction['quality']['status']],
    ]
    table=Table(rows,colWidths=[205,295],hAlign='LEFT')
    table.setStyle(TableStyle([
        ('GRID',(0,0),(-1,-1),0.3,colors.HexColor('#D6DBE1')),
        ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#F2F4F7')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),10),
        ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
    story += [table,Spacer(1,14),Paragraph('Original image and explanation',styles['Heading2'])]
    imgs = [_image_flowable(original)]
    if heatmap is not None: imgs.append(_image_flowable(heatmap))
    story.append(KeepTogether([Table([imgs],colWidths=[245]*len(imgs),hAlign='LEFT'),Spacer(1,10)]))
    story += [Paragraph('Per-grade model probabilities',styles['Heading2'])]
    for i,p in prediction['class_probabilities'].items():
        story.append(Paragraph(f'Grade {i}: {float(p):.2%}',styles['SmallGray']))
    story.extend([Spacer(1,9),Paragraph('Grad-CAM is a visualization of model attention, not validated lesion localization. '
                'IQA quality gates require independent calibration and evaluation. '
                'Consult an ophthalmologist for diagnosis or care.', styles['Notice'])])
    doc.build(story)
    return buff.getvalue()
