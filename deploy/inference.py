"""RetiScan v8 inference; same preprocessing as training; no clinical calibration."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model_def import RetinaNet,GradeHeadView,GRADE_NAMES
from preprocess import to_tensor,PREPROCESS_VERSION

class RetiScanPredictor:
    def __init__(self,model_path=None,device='cpu'):
        self.device=torch.device(device)
        path=Path(model_path) if model_path else Path(__file__).parent/'best_model.pt'
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        if ckpt.get('preprocess_version')!=PREPROCESS_VERSION:
            raise RuntimeError('Checkpoint/preprocessor mismatch; application must use v9 preprocessing.')
        self.config=ckpt['config']
        self.model=RetinaNet(ckpt['backbone'],False).to(self.device)
        self.model.load_state_dict(ckpt['state_dict'])
        self.model.eval()
    def predict(self,image):
        cfg=self.config
        tensor,_=to_tensor(image,cfg['image_size'],cfg['use_clahe'])
        with torch.inference_mode():o=self.model(tensor.unsqueeze(0).to(self.device))
        prob=o['grade5'].softmax(1)[0].cpu().numpy();pdr=float(o['binary'].sigmoid()[0].item())
        index=int(prob.argmax())
        return {'grade_0_to_4':index,'grade_name':GRADE_NAMES[index],
                'grade_confidence_uncalibrated':float(prob[index]),
                'grade_probabilities':{str(i):float(p) for i,p in enumerate(prob)},
                'p_dr_uncalibrated':pdr,'dr_flag':bool(pdr>=.5),
                'warning':'Research prototype; no clinical validation, calibration or diagnostic authorization.'}
    def gradcam(self,image):
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image
        tensor,prepared=to_tensor(image,self.config['image_size'],self.config['use_clahe'])
        tensor=tensor.unsqueeze(0).to(self.device)
        view=GradeHeadView(self.model)
        with torch.no_grad():g=int(view(tensor).argmax(1).item())
        with GradCAM(model=view,target_layers=[self.model.cam_layer]) as cam:
            heat=cam(input_tensor=tensor,targets=[ClassifierOutputTarget(g)])[0]
        return Image.fromarray(show_cam_on_image(prepared.astype(np.float32)/255,heat,use_rgb=True))
