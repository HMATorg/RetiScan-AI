"""Safe, resumable image cache for RetiScan-AI v11.1.

Uses bounded threads (no fork of a CUDA-initialized notebook), emits progress
from out-of-order completed jobs, and records diagnostic status and partial work.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json, hashlib, os, shutil, time
import numpy as np
import pandas as pd
from preprocess import PREPROCESS_VERSION


def _preprocess_one(job):
    """Decode one image independently. Only the main thread writes the memmap."""
    from preprocess import open_rgb, preprocess_rgb
    idx, path, size, clahe = job
    try:
        rgb = preprocess_rgb(open_rgb(path), size=size, use_clahe=clahe)
        if rgb.shape != (size, size, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Unexpected output {rgb.shape} {rgb.dtype}")
        return int(idx), rgb, None
    except Exception as ex:
        return int(idx), None, f"{type(ex).__name__}: {str(ex)[:250]}"


def _attach_indices(splits):
    frames=[]
    for split in ('train','val','test'):
        x=splits[split].copy().reset_index(drop=True)
        x['split']=split
        frames.append(x)
    all_frames=pd.concat(frames,ignore_index=True)
    if all_frames.path.duplicated().any():
        raise RuntimeError('A path appears more than once in audited splits')
    all_frames['cache_idx']=np.arange(len(all_frames),dtype=np.int64)
    return all_frames


def build_cache(splits,out_dir,size=256,clahe=True,workers=4,progress_every=100,
                stall_timeout_seconds=180):
    import cv2
    cv2.setNumThreads(1)
    workers=max(1,min(int(workers),4))
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    all_frames=_attach_indices(splits)
    keycols=['split','path','dataset','label','patient_group']
    digest=hashlib.sha256()
    digest.update(f'{PREPROCESS_VERSION}|{size}|{clahe}|'.encode())
    for row in all_frames[keycols].itertuples(index=False,name=None):
        digest.update(('|'.join(map(str,row))+'\n').encode())
    signature=digest.hexdigest()
    n=len(all_frames)
    cache=out/f'retina_{size}_{"clahe" if clahe else "raw"}.npy'
    flag=out/f'cache_finished_{size}.npy'
    meta=out/'cache_metadata.json'
    manifest=out/'cache_manifest.csv'
    progress_file=out/'cache_progress.json'
    error_file=out/'cache_decode_errors.csv'
    bytes_needed=n*size*size*3

    if cache.exists() or flag.exists():
        previous=json.loads(meta.read_text()) if meta.exists() else None
        if not previous or previous.get('signature')!=signature:
            print('Cache manifest changed; invalid old cache discarded.',flush=True)
            cache.unlink(missing_ok=True);flag.unlink(missing_ok=True)
    extra=bytes_needed if not cache.exists() else 0
    free=shutil.disk_usage(out).free
    if free < extra+700_000_000:
        raise RuntimeError(f'Not enough disk space: need {(extra+700e6)/2**30:.1f} GiB, have {free/2**30:.1f} GiB')
    if not cache.exists():
        m=np.lib.format.open_memmap(cache,mode='w+',dtype=np.uint8,shape=(n,size,size,3))
        m.flush();del m
    arr=np.load(cache,mmap_mode='r+')
    if arr.shape!=(n,size,size,3):
        raise RuntimeError('Cache shape mismatch')
    if flag.exists():
        state=np.load(flag,mmap_mode='r+')
        if state.shape!=(n,):raise RuntimeError('Cache progress shape mismatch')
    else:
        state=np.lib.format.open_memmap(flag,mode='w+',dtype=np.uint8,shape=(n,))
        state[:]=0;state.flush()
    meta.write_text(json.dumps({'signature':signature,'preprocess_version':PREPROCESS_VERSION,
                                'image_size':size,'clahe':clahe,'count':n,
                                'bytes':bytes_needed,'cache_mode':'bounded_threadpool_v11_1'},indent=2))
    all_frames.to_csv(manifest,index=False)

    pending_jobs=[(int(idx),str(p),size,clahe)
                  for idx,p in zip(all_frames.cache_idx,all_frames.path)
                  if not bool(state[int(idx)])]
    already=n-len(pending_jobs)
    print(f'CACHE v11.1: {n:,} total | {already:,} previously saved | '
          f'{len(pending_jobs):,} remaining | {bytes_needed/2**30:.2f} GiB | '
          f'{workers} threads (no multiprocessing fork)',flush=True)
    t0=time.monotonic()
    done=0;errors=[]
    jobs=iter(pending_jobs)
    active={}
    success=False
    executor=None
    try:
        if pending_jobs:
            executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='retiscan_decode')
            def submit_one():
                try:job=next(jobs)
                except StopIteration:return False
                future=executor.submit(_preprocess_one,job)
                active[future]=job[0]
                return True
            for _ in range(min(len(pending_jobs),max(8,workers*4))):
                submit_one()
            last_result=time.monotonic()
            last_print=t0
            while active:
                finished,_=wait(tuple(active),timeout=20,return_when=FIRST_COMPLETED)
                now=time.monotonic()
                if not finished:
                    print(f'CACHE heartbeat: {already+done:,}/{n:,} complete; '
                          f'no result for {now-last_result:.0f}s; {len(active)} jobs in flight',flush=True)
                    if now-last_result>stall_timeout_seconds:
                        raise TimeoutError('Cache workers returned no images for '
                            f'{stall_timeout_seconds}s. Partial cache is safe; check source image mounts and runtime health.')
                    continue
                for future in finished:
                    expected_idx=active.pop(future)
                    try:
                        idx,rgb,error=future.result()
                    except Exception as ex:
                        idx,rgb,error=expected_idx,None,f'{type(ex).__name__}: {str(ex)[:250]}'
                    if error:
                        errors.append({'cache_idx':idx,'path':str(all_frames.iloc[idx].path),'error':error})
                    else:
                        arr[idx]=rgb
                        state[idx]=1
                    done+=1
                    last_result=time.monotonic()
                    submit_one()
                    if done%max(1,progress_every)==0 or done==len(pending_jobs):
                        arr.flush();state.flush()
                        current=int(state.sum())
                        elapsed=max(0.001,last_result-t0)
                        rate=done/elapsed
                        progress_file.write_text(json.dumps({
                            'total':n,'complete':current,'remaining':n-current,
                            'processed_this_run':done,'elapsed_seconds':round(elapsed,1),
                            'rate_images_per_second':round(rate,2),
                            'failures':len(errors),'signature':signature},indent=2))
                        print(f'CACHE progress: {current:,}/{n:,}; '
                              f'{rate:.1f} images/s; failed={len(errors)}',flush=True)
            success=True
    finally:
        if executor is not None:
            executor.shutdown(wait=success,cancel_futures=not success)
        arr.flush();state.flush()
        if errors:pd.DataFrame(errors).to_csv(error_file,index=False)
    if errors:
        raise RuntimeError(f'{len(errors)} images failed; inspect {error_file}. '
                           'Completed items are saved and can be resumed.')
    if int(state.sum())!=n:
        raise RuntimeError(f'Cache incomplete: {int(state.sum())}/{n}. Re-run this cell to resume.')
    del arr,state
    elapsed=time.monotonic()-t0
    print(f'CACHE READY: {n:,} images; this run {elapsed:.1f}s; file={cache}',flush=True)
    bysplit={s:all_frames[all_frames.split.eq(s)].drop(columns=['split']).reset_index(drop=True)
             for s in ('train','val','test')}
    for s,frame in bysplit.items():frame.to_csv(out/f'{s}_cached.csv',index=False)
    return bysplit,cache,dict(n=n,seconds=elapsed,signature=signature,
                              preprocessing=PREPROCESS_VERSION)
