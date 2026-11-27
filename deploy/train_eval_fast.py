"""Fast, reproducible v10 pilot/full training on a uint8 numpy memory-mapped retinal cache.
Each independent model runs on its own physical GPU via CUDA_VISIBLE_DEVICES.
The locked test is NEVER used to select models or hyperparameters.
"""
import os,json,time,random,contextlib,argparse,shutil
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,roc_auc_score,confusion_matrix,ConfusionMatrixDisplay
from model_def import RetinaNet
from preprocess import MEAN,STD,PREPROCESS_VERSION

class CachedRetinalDataset(Dataset):
    def __init__(self,frame,cache_path):
        self.frame=frame.reset_index(drop=True)
        if 'cache_idx' not in self.frame:raise ValueError('cache_idx missing: run build_cache first')
        self.indices=self.frame.cache_idx.to_numpy(dtype=np.int64)
        self.labels=self.frame.label.to_numpy(dtype=np.int64)
        self.binary=self.frame.binary.to_numpy(dtype=np.float32)
        self.path=str(cache_path);self.mm=None
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        if self.mm is None:self.mm=np.load(self.path,mmap_mode='c')
        rgb=torch.from_numpy(self.mm[int(self.indices[i])])
        return rgb.permute(2,0,1),int(self.labels[i]),float(self.binary[i])
    def __getstate__(self):
        d=self.__dict__.copy();d['mm']=None;return d

def balanced_sampler(df,seed):
    grp=df.groupby(['dataset','label']).size().to_dict()
    per_source=df.dataset.value_counts().to_dict()
    label_cardinality=df.groupby('dataset').label.nunique().to_dict()
    weights=[]
    for r in df.itertuples():
        # Comparable aggregate sampling mass per source, and minority-grade weighting.
        weights.append(1.0 / (grp[(r.dataset,int(r.label))]*max(1,label_cardinality[r.dataset])))
    weights=np.asarray(weights,dtype=float)
    for src in per_source:
        m=df.dataset.eq(src).to_numpy()
        sub=weights[m]
        # cap outliers and normalize each source to 0.5 total probability
        pos=sub[sub>0]
        if len(pos):sub=np.minimum(sub,np.median(pos)*25)
        weights[m]=sub/max(sub.sum(),1e-12)
    return WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),num_samples=len(df),replacement=True,
                                 generator=torch.Generator().manual_seed(seed))

def make_loader(frame,cache_path,cfg,train=False,device=None):
    workers=int(cfg.get('workers_per_model',2))
    kw=dict(batch_size=int(cfg['batch_size']),num_workers=workers,
            pin_memory=(device is not None and device.type=='cuda'),drop_last=False)
    if workers>0:kw.update(persistent_workers=True,prefetch_factor=3)
    return DataLoader(CachedRetinalDataset(frame,cache_path),
                      sampler=balanced_sampler(frame,int(cfg['seed'])) if train else None,
                      shuffle=False,**kw)

MEAN_T=torch.as_tensor(MEAN,dtype=torch.float32).view(1,3,1,1)
STD_T=torch.as_tensor(STD,dtype=torch.float32).view(1,3,1,1)

def gpu_batch(rgb_uint8,device,augment=False,rotation=True):
    x=rgb_uint8.to(device,non_blocking=True).float().mul_(1/255.)
    if augment:
        n=x.shape[0]
        choice=torch.rand(n,1,1,1,device=device)<0.5
        x=torch.where(choice,torch.flip(x,(-1,)),x)
        if rotation:
            angle=(torch.rand(n,device=device)-.5)*(np.pi/7.5) # +/-12 degrees
            cs=angle.cos();sn=angle.sin()
            theta=torch.zeros((n,2,3),device=device,dtype=x.dtype)
            theta[:,0,0]=cs;theta[:,0,1]=-sn
            theta[:,1,0]=sn;theta[:,1,1]=cs
            grid=F.affine_grid(theta,x.size(),align_corners=False)
            x=F.grid_sample(x,grid,align_corners=False,padding_mode='zeros')
        contrast=.90+.20*torch.rand(n,1,1,1,device=device)
        brightness=.92+.16*torch.rand(n,1,1,1,device=device)
        x=((x-x.mean(dim=(2,3),keepdim=True))*contrast+x.mean(dim=(2,3),keepdim=True))*brightness
        x=x.clamp_(0,1)
    x=(x-MEAN_T.to(device))/STD_T.to(device)
    if device.type=='cuda':x=x.contiguous(memory_format=torch.channels_last)
    return x

def loss_fn(out,grade,binary,consistency=.1):
    ce=F.cross_entropy(out['grade5'],grade)
    bce=F.binary_cross_entropy_with_logits(out['binary'],binary)
    p_sev=1-out['grade5'].softmax(1)[:,0]
    cons=F.mse_loss(out['binary'].sigmoid(),p_sev)
    return .7*ce+.3*bce+consistency*cons

def predict_table(model,frame,cache_path,device,cfg,loader=None):
    if loader is None:loader=make_loader(frame,cache_path,cfg,train=False,device=device)
    p5_list=[];dr_list=[]
    model.eval()
    with torch.inference_mode():
        for rgb,_,__ in loader:
            x=gpu_batch(rgb,device,augment=False)
            with torch.autocast('cuda',enabled=device.type=='cuda',dtype=(torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16)):
                result=model(x)
            p5_list.append(result['grade5'].softmax(1).float().cpu().numpy())
            dr_list.append(result['binary'].sigmoid().float().cpu().numpy())
    p5=np.concatenate(p5_list) if p5_list else np.empty((0,5))
    pdr=np.concatenate(dr_list) if dr_list else np.empty((0,))
    if len(p5)!=len(frame):raise RuntimeError('Prediction length mismatch')
    df=frame[['dataset','image_id','label','binary']].reset_index(drop=True).copy()
    df['grade_pred']=p5.argmax(axis=1)
    df['grade_confidence']=p5.max(axis=1)
    df['p_dr']=pdr
    return df

def binary_metrics(df):
    y=df.binary.to_numpy().astype(int);p=(df.p_dr.to_numpy()>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    auroc=float(roc_auc_score(y,df.p_dr)) if len(np.unique(y))==2 else None
    return dict(n=len(df),binary_accuracy=float(accuracy_score(y,p)),
                binary_f1=float(f1_score(y,p,zero_division=0)),binary_auroc=auroc,
                sensitivity=(float(tp/(tp+fn)) if tp+fn else None),
                specificity=(float(tn/(tn+fp)) if tn+fp else None),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
                decision_rule='sigmoid(binary head) >= 0.5; NOT clinically calibrated')

def grade_metrics(df):
    y=df.label.to_numpy().astype(int);p=df.grade_pred.to_numpy().astype(int)
    qwk=cohen_kappa_score(y,p,weights='quadratic') if len(np.unique(y))>1 else float('nan')
    return dict(grade5_accuracy=float(accuracy_score(y,p)),
                grade5_macro_f1=float(f1_score(y,p,average='macro',labels=list(range(5)),zero_division=0)),
                grade5_qwk=(float(qwk) if np.isfinite(qwk) else None),**binary_metrics(df))

def per_source_metrics(df):
    return {src:grade_metrics(df[df.dataset.eq(src)]) for src in sorted(df.dataset.unique())}

def selection_score(metrics):
    if not metrics:raise ValueError('No validation cohorts')
    return float(np.mean([.5*(m.get('grade5_qwk') or 0)+.5*m['grade5_macro_f1'] for m in metrics.values()]))

def set_encoder_trainable(net,head_only):
    for p in net.encoder.parameters():p.requires_grad=not head_only
    for p in list(net.grade5.parameters())+list(net.binary.parameters()):p.requires_grad=True
    return [p for p in net.parameters() if p.requires_grad]

def atomic_torch_save(payload,destination):
    """Don't leave a half-written .pt if a Kaggle session is interrupted during saving."""
    destination=Path(destination)
    tmp=destination.with_name(destination.name+'.partial')
    torch.save(payload,tmp)
    os.replace(tmp,destination)

def _backup_checkpoint(src,cfg):
    folder=cfg.get('backup_model_dir')
    if not folder:return
    try:
        dest=Path(folder);dest.mkdir(parents=True,exist_ok=True)
        tmp=dest/(src.name+'.copying')
        shutil.copy2(src,tmp)
        os.replace(tmp,dest/src.name)
    except Exception as exc:
        print(f'WARNING: Drive backup failed for {src.name}: {exc}',flush=True)

def train_model(backbone,train_df,val_df,cache_path,device,cfg,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    done_path=out/f'{backbone}_done.json'
    best_path=out/f'{backbone}_best.pt'
    last_path=out/f'{backbone}_latest.pt'
    if done_path.is_file() and best_path.is_file():
        prior=torch.load(best_path,map_location='cpu',weights_only=True)
        if prior.get('config',{}).get('cache_signature')!=cfg['cache_signature']:
            raise RuntimeError('Previously finished model was trained on a DIFFERENT cached dataset; move old output before rerun.')
        print(f'SKIP: {backbone} already completed: {best_path}',flush=True)
        return json.loads(done_path.read_text())
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if device.type=='cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cudnn.benchmark=True   # faster static 256x256 shapes; documented non-bitwise deterministic
        torch.backends.cuda.matmul.allow_tf32=True
    net=RetinaNet(backbone,pretrained=cfg['pretrained']).to(device)
    if device.type=='cuda':net=net.to(memory_format=torch.channels_last)
    tr=make_loader(train_df,cache_path,cfg,train=True,device=device)
    va=make_loader(val_df,cache_path,cfg,train=False,device=device)
    history=[];best_score=-1e9;stall=0;resume={}
    if last_path.is_file():
        resume=torch.load(last_path,map_location='cpu',weights_only=True)
        if resume.get('backbone')!=backbone or resume.get('cache_signature')!=cfg['cache_signature']:
            raise RuntimeError('Prior training checkpoint does not match this cache or architecture. Move old checkpoint before rerunning.')
        net.load_state_dict(resume['state_dict'])
        best_score=float(resume['best_score']);stall=int(resume['stall'])
        history=list(resume['history']);print(f'RESUME {backbone}: {resume["phase"]} epoch {resume["epoch"]}',flush=True)
    for phase,epochs,lr in [('head',cfg['head_epochs'],cfg['head_lr']),('finetune',cfg['finetune_epochs'],cfg['finetune_lr'])]:
        if resume and (phase=='head' and resume['phase']=='finetune'):
            continue
        if phase=='finetune' and not (resume and resume['phase']=='finetune') and best_path.exists():
            net.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)['state_dict'])
            stall=0
        params=set_encoder_trainable(net,head_only=(phase=='head'))
        optim=torch.optim.AdamW(params,lr=lr,weight_decay=cfg['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
        start=1
        if resume and phase==resume['phase']:
            start=int(resume['epoch'])+1
            optim.load_state_dict(resume['optimizer'])
            scaler.load_state_dict(resume['scaler'])
        for ep in range(start,int(epochs)+1):
            tic=time.monotonic();net.train()
            if phase=='head':net.encoder.eval()
            count=0;total=0.0
            for rgb,grade,binary in tr:
                x=gpu_batch(rgb,device,augment=True,rotation=cfg.get('gpu_rotation',True))
                grade=grade.to(device,non_blocking=True)
                binary=binary.to(device,non_blocking=True).float()
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',enabled=device.type=='cuda',dtype=(torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16)):
                    outp=net(x)
                    loss=loss_fn(outp,grade,binary,cfg['consistency_weight'])
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                nn.utils.clip_grad_norm_(params,1.0)
                scaler.step(optim);scaler.update()
                count+=len(rgb);total+=float(loss.detach())*len(rgb)
            pred=predict_table(net,val_df,cache_path,device,cfg,loader=va)
            metrics=per_source_metrics(pred);score=selection_score(metrics)
            r=dict(model=backbone,phase=phase,epoch=ep,train_loss=total/max(1,count),
                   val_score=score,seconds=round(time.monotonic()-tic,2),
                   **{f'{s}_{k}':v.get(k) for s,v in metrics.items() for k in ('grade5_macro_f1','grade5_qwk','binary_auroc')})
            history.append(r)
            pd.DataFrame(history).to_csv(out/f'{backbone}_history.csv',index=False)
            print(f'{backbone} {phase} {ep}/{epochs} loss {r["train_loss"]:.4f} val_score {score:.4f} minutes {r["seconds"]/60:.2f}',flush=True)
            if score>best_score+1e-6:
                best_score=score;stall=0
                atomic_torch_save(dict(backbone=backbone,state_dict=net.state_dict(),config=dict(cfg),
                                val_score=score,val_metrics=metrics,
                                training_sources=['aptos','eyepacs'],external_messidor_in_training=False,
                                schema='retiscan_fyp_v10_pilot_or_full_external_locked',
                                preprocess_version=PREPROCESS_VERSION),best_path)
                _backup_checkpoint(best_path,cfg)
            else:stall+=1
            atomic_torch_save(dict(backbone=backbone,state_dict=net.state_dict(),optimizer=optim.state_dict(),
                            scaler=scaler.state_dict(),phase=phase,epoch=ep,stall=stall,
                            best_score=best_score,history=history,
                            cache_signature=cfg['cache_signature']),last_path)
            _backup_checkpoint(last_path,cfg)
            # Fail-closed checkpoint barrier: the parent notebook must upload
            # and VERIFY the epoch weights on Drive before the next epoch.
            if cfg.get('require_remote_ack',False):
                event_id=f'{backbone}:{phase}:{ep}'
                event_path=out/f'{backbone}_awaiting_backup.json'
                ack_path=out/f'{backbone}_backup_ack.json'
                tmp_event=event_path.with_suffix('.writing')
                tmp_event.write_text(json.dumps(dict(event_id=event_id,backbone=backbone,
                    phase=phase,epoch=ep,val_score=score,latest_path=str(last_path),
                    best_path=str(best_path),history_path=str(out/f'{backbone}_history.csv'))))
                os.replace(tmp_event,event_path)
                print('WAITING FOR VERIFIED GOOGLE DRIVE BACKUP:',event_id,flush=True)
                deadline=time.monotonic()+int(cfg.get('remote_ack_timeout_seconds',1800))
                while True:
                    if ack_path.is_file():
                        try:
                            ack=json.loads(ack_path.read_text())
                            if ack.get('event_id')==event_id and ack.get('verified') is True:
                                print('REMOTE BACKUP VERIFIED:',event_id,flush=True)
                                break
                        except (json.JSONDecodeError,OSError):
                            pass
                    if time.monotonic()>deadline:
                        raise RuntimeError('Drive checkpoint verification timeout: '+event_id)
                    time.sleep(2)
            if phase=='finetune' and stall>=int(cfg['patience']):
                print('Early stopping',backbone,flush=True)
                break
        resume={}
    final=dict(model=backbone,checkpoint=str(best_path),val_score=best_score)
    done_path.write_text(json.dumps(final,indent=2))
    print('DONE:',final,flush=True)
    return final

def load_checkpoint(path,device):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    if ckpt.get('preprocess_version')!=PREPROCESS_VERSION:
        raise RuntimeError('Preprocessing version mismatch: checkpoint cannot use a different transform')
    net=RetinaNet(ckpt['backbone'],False).to(device)
    net.load_state_dict(ckpt['state_dict']);net.eval()
    if device.type=='cuda':net=net.to(memory_format=torch.channels_last)
    return net,ckpt

def evaluate_checkpoint(path,frame,cache_path,device,results_dir,prefix,external=False):
    out=Path(results_dir);out.mkdir(parents=True,exist_ok=True)
    net,ckpt=load_checkpoint(path,device)
    if external:
        # Only original Messidor-1; calculate binary only, never 5-grade metrics.
        from PIL import Image
        from preprocess import open_rgb,preprocess_rgb
        from torchvision.transforms import functional as TF
        model=net;rows=[]
        with torch.inference_mode():
            for r in frame.itertuples():
                prepared=preprocess_rgb(open_rgb(r.path),ckpt['config']['image_size'],ckpt['config']['use_clahe'])
                inp=torch.from_numpy(prepared.copy()).permute(2,0,1).unsqueeze(0)
                inp=gpu_batch(inp,device,False)
                with torch.autocast('cuda',enabled=device.type=='cuda',dtype=(torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16)):
                    o=model(inp)
                rows.append(dict(dataset=r.dataset,image_id=r.image_id,label=r.label,binary=r.binary,
                                 grade_pred=int(o['grade5'].argmax(1).item()),
                                 grade_confidence=float(o['grade5'].softmax(1).max().item()),
                                 p_dr=float(o['binary'].sigmoid().item())))
        pred=pd.DataFrame(rows);metrics={'messidor1_external':binary_metrics(pred)}
        metrics['messidor1_external']['severity_grading_evaluated']=False
        metrics['messidor1_external']['note']='Original Messidor-1 grade 0..3 not equivalent to APTOS/EyePACS ICDR 0..4.'
    else:
        pred=predict_table(net,frame,cache_path,device,ckpt['config'])
        metrics=per_source_metrics(pred)
        import matplotlib.pyplot as plt
        for src in sorted(pred.dataset.unique()):
            x=pred[pred.dataset.eq(src)]
            fig,ax=plt.subplots(figsize=(5,5))
            ConfusionMatrixDisplay.from_predictions(x.label,x.grade_pred,labels=list(range(5)),cmap='Blues',colorbar=False,ax=ax)
            ax.set_title(f'{src} held-out grade-0..4');fig.tight_layout()
            fig.savefig(out/f'{prefix}_{src}_confusion.png',dpi=160);plt.close(fig)
    pred.to_csv(out/f'{prefix}_predictions.csv',index=False)
    (out/f'{prefix}_metrics.json').write_text(json.dumps(metrics,indent=2,default=float))
    return metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--backbone',required=True)
    parser.add_argument('--train-csv',required=True)
    parser.add_argument('--val-csv',required=True)
    parser.add_argument('--cache',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--models-dir',required=True)
    args=parser.parse_args()
    nthreads=int(os.environ.get('RETISCAN_CPU_THREADS','2'))
    torch.set_num_threads(max(1,nthreads))
    cfg=json.loads(Path(args.config).read_text())
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'WORKER: {args.backbone}, GPU={torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"}, CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}',flush=True)
    if device.type!='cuda' and not cfg.get('allow_cpu_debug',False):
        raise RuntimeError('GPU not available in worker process')
    tr=pd.read_csv(args.train_csv);va=pd.read_csv(args.val_csv)
    train_model(args.backbone,tr,va,args.cache,device,cfg,args.models_dir)
