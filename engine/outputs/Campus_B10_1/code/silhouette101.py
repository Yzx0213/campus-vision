"""Generate a pool of measured silhouette windows from predicted tracks only."""
from common101 import *
from quality101 import propose_windows,crowd_map,mask_quality
import argparse,cv2,math,ctypes
from collections import defaultdict,Counter
from windows10 import select as original_window
from geometry10 import track_reference
from sil10 import select_mask,reference_box,YOLO,CONF
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from types import SimpleNamespace
import torch
CODE=Path(__file__)
def cache_path(s,c,size):return CACHE/f'mask{size}/{s}_{c}.npz'
def source(tags):
    base=[CODE,D/'code/quality101.py',TEN/'code/geometry10.py',TEN/'code/sil10.py',TEN/'code/windows10.py']
    return hashlib.sha256('|'.join([sha(x) for x in base]+tags).encode()).hexdigest()
def create():
    path=LIB/'models/yolo11s-seg.pt';must(path,load(TEN/'protocol.json')['model']['seg_sha256'])
    return YOLO(str(path),task='segment')
def prior(c):
    rec=load(TEN/'results/projected_box_dev.json')
    p={r['camera']:np.array([r[k][1] for k in ('width','height','dx','dy')],float) for r in rec}
    return p[c] if c in p else np.median(list(p.values()),axis=0)
def pool_inputs(items,include_original=True):
    occ=crowd_map(items)
    windows=defaultdict(list);tasks=defaultdict(dict)
    for k,t in items.items():
        options=[]
        if include_original:
            first=original_window(t)
            if first:
                options.append(('initial',first))
                f=first[0]['source_frame']
                later=original_window({'observations':[x for x in t['observations'] if not f<=x['source_frame']<f+30]})
                if later:options.append(('retry',later))
        easy=propose_windows(t['observations'],10,(1920,1080),3,occ[k])
        options.extend((f'auto{i}',window) for i,window in enumerate(easy))
        for label,window in options:
            ids=tuple(t['source_frame'] for t in window)
            if any(t.get('interpolated',False) for t in window):raise ValueError('interpolation')
            windows[k].append((label,ids))
            for x in window:tasks[x['source_frame']][k]=x['bbox_xyxy']
    return windows,occ,tasks
def collect(tasks,fetch):
    with ThreadPoolExecutor(max_workers=3) as pool:
        q=deque()
        def stream():
            for ix in sorted(tasks):
                q.append((ix,pool.submit(fetch,ix)))
                if len(q)>5:
                    i,j=q.popleft();yield i,j.result()
            while q:
                i,j=q.popleft();yield i,j.result()
        for f,img in stream():
            for k,(l,t,r,b) in tasks[f].items():
                w,h=r-l,b-t
                x0,y0=max(0,round(l-.15*w)),max(0,round(t-.15*h))
                x1,y1=min(1920,round(r+.15*w)),min(1080,round(b+.15*h))
                if x0>=x1 or y0>=y1:raise ValueError('empty chip')
                box=np.array([max(0,l-x0),max(0,t-y0),min(x1,r)-x0,min(y1,b)-y0],float)
                yield img[y0:y1,x0:x1].copy(),(k,f,box)
def process(model,items,c,fetch,size=320,old=True):
    start=time.monotonic()
    windows,occ,tasks=pool_inputs(items,old)
    batch=24 if size<=320 else 12
    q=[];store={};scales=prior(c);estimates=[]
    def flush():
        if not q:return
        ims=[a for a,b in q]
        out=model.predict(ims,device=0,imgsz=size,rect=False,retina_masks=True,classes=[0],conf=CONF,
                       iou=.65,max_det=8,batch=batch,verbose=False,save=False,quantize=16)
        assert len(out)==len(q)
        for (chip,(k,f,b)),det in zip(q,out):
            boxes=det.boxes.xyxy.cpu();conf=det.boxes.conf.cpu().numpy()
            obj=SimpleNamespace(boxes=None,masks=None,orig_shape=det.orig_shape)
            obj.boxes=det.boxes.cpu()
            if det.masks is not None:obj.masks=SimpleNamespace(data=det.masks.data.cpu().to(torch.uint8))
            small=cv2.resize(chip,(44,80),interpolation=cv2.INTER_AREA)
            sharp=float(np.clip(np.log1p(cv2.Laplacian(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var())/5.8,.05,1))
            store[k,f]=(b,obj,sharp,conf)
            if len(boxes):
                a=boxes.numpy();wh=b[2:]-b[:2]
                delta=((a[:,:2]+a[:,2:])-(b[:2]+b[2:]))*.5/wh
                ratio=(a[:,2:]-a[:,:2])/wh
                ok=(np.abs(delta[:,0])<.22)&(np.abs(delta[:,1])<.18)&(ratio[:,1]>=.70)&(ratio[:,1]<=1.23)&(ratio[:,0]>=.24)&(ratio[:,0]<=1.20)
                if ok.sum()==1 and occ[k].get(f,0)<.1:estimates.append(np.r_[ratio[ok][0],delta[ok][0]])
        q.clear()
    for entry in collect(tasks,fetch):
        q.append(entry)
        if len(q)>=batch:flush()
    flush()
    dynamic=scales
    if len(estimates)>=25:
        dynamic=.85*np.median(np.stack(estimates),axis=0)+.15*scales
    names=[];tags=[];markers=[];images=[];diagnostics=[];quality=[];reasons=Counter()
    for k,opts in windows.items():
        for tag,frames in opts:
            data=[(f,*store[k,f][:2]) for f in frames]
            cal=scales if old and tag in ('initial','retry') and c in (12,15,23,24) else dynamic
            local=track_reference(data,cal)
            buf=[];fr=[];stats=[]
            for f,b,obj in data:
                reason,a=select_mask(obj,b,local);reasons[reason]+=1
                if a is None:continue
                fr.append(f);buf.append(a)
                boxes=obj.boxes.xyxy.numpy()
                target=reference_box(b,local)
                area=np.prod(np.maximum(0,np.minimum(target[2:],boxes[:,2:])-np.maximum(target[:2],boxes[:,:2])),axis=1)
                iou=area/np.maximum(1.,np.prod(target[2:]-target[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-area)
                sharp,conf=store[k,f][2:]
                stats.append([iou.max(),conf[np.argmax(iou)],b[3]-b[1],1.-min(1.,occ[k].get(f,0)*2),sharp])
            if len(fr)<24 or max(np.diff(fr))>2:continue
            sil=np.stack(buf);qv,row=mask_quality(sil,fr,stats)
            names.append(k);tags.append(tag);markers.append(np.pad(fr,(0,30-len(fr)),constant_values=-1))
            images.append(np.pad(sil,((0,30-len(fr)),(0,0),(0,0))));diagnostics.append(row);quality.append(qv)
    rec=dict(size=size,tracks=len(items),crops=len(store),tried=sum(map(len,windows.values())),passed=len(names),unique=len(set(names)),
             single=len(set(n for n,t in zip(names,tags) if t=='initial')),
             retry=len(set(n for n,t in zip(names,tags) if t in ('initial','retry'))),
             adaptive=len(set(n for n,t in zip(names,tags) if t.startswith('auto'))),
             scale=dynamic.tolist(),seconds=round(time.monotonic()-start,2))
    blobs=dict(keys=np.asarray(names,dtype='U64'),tags=np.asarray(tags,dtype='U8'),q=np.asarray(quality),
            frames=np.array(markers,dtype=np.int32).reshape(-1,30),features=np.asarray(diagnostics).reshape(-1,8),
            sil=np.array(images,dtype=np.uint8).reshape(-1,30,64,44))
    return rec,blobs
def run(stages,size,wait=False,subset=None):
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    model=None;allrows=[]
    remaining=[(s,c) for stage in stages for s,scene,cc in clips(stage) for c in cc if subset is None or c in subset]
    start=time.monotonic()
    while remaining:
        progress=False
        for s,c in tuple(remaining):
            if s in SLICES and not (CACHE/f'receipts/{s}_{c}.json').exists():continue
            dst=cache_path(s,c,size)
            hashval=source([sha(tracks_path(s,c)),sha(desc_path(s,c)),str(size)])
            if dst.exists():
                with np.load(dst,allow_pickle=False) as data:rec=json.loads(str(data['metadata']))
                if rec['fingerprint']!=hashval:raise ValueError(f'stale mask cache {dst}')
            else:
                if model is None:model=create()
                rec,blobs=process(model,selected(s,c),c,lambda f:frame(s,c,f),size,True)
                rec.update(clip=s,cam=c,fingerprint=hashval)
                npz(dst,**blobs,metadata=json.dumps(rec))
            print('MASK',size,s,c,rec['crops'],rec['single'],rec['retry'],rec['unique'],rec['seconds'],flush=True)
            allrows.append(rec);remaining.remove((s,c));progress=True
        if not progress:
            if not wait or time.monotonic()-start>16000:raise RuntimeError(remaining)
            time.sleep(6)
    emit(W/f'mask_{size}_{"_".join(stages)}.csv',allrows)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('parts',nargs='+')
    parser.add_argument('--size',type=int,choices=(320,512),default=320)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--cams',nargs='+',type=int)
    a=parser.parse_args();run(a.parts,a.size,a.wait,a.cams)
