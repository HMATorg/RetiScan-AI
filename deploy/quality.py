"""Research-only fundus quality profiling. Thresholds are not clinically calibrated."""
import cv2
import numpy as np
from preprocess import open_rgb,crop_retina

def quality_profile(image):
    rgb=open_rgb(image)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    crop=crop_retina(rgb)
    gray_c=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    # Describe possible issues; do NOT hard-reject images without a validated IQA benchmark.
    brightness=float(np.median(gray_c))
    contrast=float(np.std(gray_c))
    lap_var=float(cv2.Laplacian(gray_c,cv2.CV_64F).var())
    foreground=float((gray>12).mean())
    warnings=[]
    if brightness<25:warnings.append('Very dark image (heuristic)')
    if brightness>215:warnings.append('Very bright image (heuristic)')
    if contrast<18:warnings.append('Low contrast (heuristic)')
    if lap_var<35:warnings.append('Low sharpness (heuristic)')
    if foreground<0.06:warnings.append('Low visible image coverage / possible non-retinal upload')
    return {'median_brightness':round(brightness,2),'contrast_std':round(contrast,2),
            'laplacian_variance':round(lap_var,2),'foreground_fraction':round(foreground,3),
            'heuristic_warnings':warnings,'status':'UNVALIDATED: informational only; no automatic rejection'}
