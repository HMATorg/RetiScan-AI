"""Academic prototype. Launch locally with: streamlit run app.py"""
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageOps
import pandas as pd
import streamlit as st
import torch
from inference import RetiScanPredictor
from quality import quality_profile
from report import create_report

st.set_page_config(page_title='RetiScan-AI FYP',page_icon='👁️',layout='wide')
st.title('RetiScan-AI · Retinal Screening Research Prototype')
st.error('Not a medical device. Not for diagnosis or patient treatment. Predictions, confidence and IQA need clinical validation.')
st.caption('Five-grade model trained using APTOS 2019 and EyePACS 2015; Messidor-1 is reserved for an unseen external test.')
checkpoint=Path(__file__).with_name('best_model.pt')
if not checkpoint.exists():st.warning('Add the best_model.pt file to this application folder.');st.stop()
@st.cache_resource
def get_predictor():return RetiScanPredictor(checkpoint,device='cuda' if torch.cuda.is_available() else 'cpu')
predictor=get_predictor()
f=st.file_uploader('Upload a retinal fundus image',type=['jpg','jpeg','png','tif','tiff'])
if f is None:st.stop()
if f.size>12*1024*1024:st.error('File too large (max 12 MB)');st.stop()
try:
    with Image.open(BytesIO(f.getvalue())) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
    if image.width*image.height>20_000_000:raise ValueError('Image resolution exceeds 20 MP limit')
except Exception as e:st.error(f'Invalid image: {e}');st.stop()
quality=quality_profile(image)
result=predictor.predict(f.getvalue())
if quality['heuristic_warnings']:
    st.warning('Unvalidated image-quality flags: '+', '.join(quality['heuristic_warnings']))
else:st.info('No obvious IQA heuristic warning. This does not establish clinically adequate image quality.')
a,b=st.columns(2)
with a:st.image(image,caption='Uploaded retinal image',use_container_width=True)
with b:
    st.metric('Predicted DR grade',f"{result['grade_0_to_4']} / 4")
    st.metric('Grade confidence (uncalibrated)',f"{result['grade_confidence_uncalibrated']:.1%}")
    st.metric('Binary DR probability (uncalibrated)',f"{result['p_dr_uncalibrated']:.1%}")
    st.write('Binary research flag:', 'Positive' if result['dr_flag'] else 'Negative')
st.bar_chart(pd.DataFrame([{'grade':k,'probability':v} for k,v in result['grade_probabilities'].items()]),x='grade',y='probability')
heatmap=None
if st.button('Generate Grad-CAM heatmap'):
    try:
        heatmap=predictor.gradcam(f.getvalue())
        st.image(heatmap,caption='Model attribution, not verified lesion localization',width=480)
    except Exception as e:st.error(f'Grad-CAM unavailable: {e}')
adapted={'status':'ok','grade':result['grade_0_to_4'],'grade_name':result['grade_name'],
         'confidence':result['grade_confidence_uncalibrated'],'p_dr':result['p_dr_uncalibrated'],
         'screening_flag':result['dr_flag'],'screening_threshold':0.5,
         'quality':quality,'class_probabilities':result['grade_probabilities']}
try:
    pdf=create_report(adapted,image,heatmap=heatmap,case_reference='Anonymous FYP case')
    st.download_button('Download academic screening report (PDF)',pdf,'retiscan_fyp_report.pdf','application/pdf')
except Exception as e:st.error(f'Could not generate research PDF: {e}')
