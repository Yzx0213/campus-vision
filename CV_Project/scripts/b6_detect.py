"""Cache predictions for the SCOUT sequence_2 detector ablation. No annotation access."""
import os, sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["CAMPUS_MTMCT_ROOT"]=str(ROOT)
from src.utils.env_setup import configure_f_drive_env
configure_f_drive_env(ROOT)
from src.detection.yolo_detector import YOLODetector
import torch
from concurrent.futures import ThreadPoolExecutor
from b6_paths import E as B6
DAT=ROOT/'Datasets/SCOUT/scout'
CAMS=(12,15,23,24)
def ids(split,c):
    first=(7200 if c<20 else 8400) if split=='test' else (1200 if c<20 else 3000)
    if split=='screen':
        return [first+k+i for k in (0,384,768,1152) for i in range(48)]
    if split in ('test','val'):return list(range(first,first+1200))
    raise ValueError(split)
def read(c,f):
    fn=DAT/f'images/sequence_2/cam_{c}/image_{f}.jpg'
    im=cv2.imdecode(np.fromfile(fn,dtype=np.uint8),cv2.IMREAD_COLOR)
    assert im.shape==(1080,1920,3),fn
    return im
def predictions(c,split,det,batch):
    which=ids(split,c)
    rows=[]
    tick=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        waiting={}
        for i in range(0,len(which),batch):
            for k in range(i,min(i+max(8,2*batch),len(which))):
                if k not in waiting:waiting[k]=pool.submit(read,c,which[k])
            frames=[waiting.pop(k).result() for k in range(i,min(len(which),i+batch))]
            batchp=det.detect_batch(frames,conf=0.001)
            assert len(batchp)==len(frames)
            for j,bs in enumerate(batchp):
                rows.extend((i+j,*d.bbox_xyxy,d.conf) for d in bs)
    return np.array(rows,np.float64).reshape((-1,6)),time.monotonic()-tick
def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['screen','val','test'])
    p.add_argument('runs',nargs='+')
    a=p.parse_args()
    out=B6/'cache'/a.split
    out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    for tag in a.runs:
        mod=tag[0]; size=int(tag[1:])
        assert mod in 'sml' and size in (640,960,1280)
        path=ROOT/f'weights/yolov8{mod}.pt'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        batch=(4 if mod=='s' or size==640 else 2) if a.split!='test' else 1
        if a.split=='test':
            lock=json.loads((B6/'frozen.json').read_bytes())
            assert tag==lock['tag'] and sha==lock['sha256'] and batch==1
        det=YOLODetector(path,imgsz=size,conf=0.05)
        try:
            det.detect_batch([read(12,ids(a.split,12)[0])]*batch,conf=.001)
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            batch=1
            torch.cuda.empty_cache()
            det.detect_batch([read(12,ids(a.split,12)[0])],conf=.001)
        for c in CAMS:
            target=out/f'{tag}_{c}.npz'
            if target.exists():
                with np.load(target) as z:
                    assert z['sha'].item()==sha and list(z['ids'])==ids(a.split,c) and z['batch'].item() in {batch,1}
                print('resume',target.name); continue
            torch.cuda.reset_peak_memory_stats()
            try: rows,dt=predictions(c,a.split,det,batch)
            except torch.cuda.OutOfMemoryError:
                if batch==1:raise
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                batch=1; rows,dt=predictions(c,a.split,det,batch)
            peak=torch.cuda.max_memory_allocated()/1048576
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids(a.split,c),boxes=rows,sha=sha,seconds=dt,peak=peak,batch=batch)
            tmp.replace(target)
            print(tag,c,'rows',len(rows),'seconds',round(dt,2),'FPS',round(len(ids(a.split,c))/dt,2),'peakMiB',round(peak),'batch',batch,flush=True)
        del det
        torch.cuda.empty_cache()
if __name__=='__main__':main()
