"""Secondary short-track rescue: 16-30 distinct masks. Existing qualified windows remain frozen."""
from common101 import *
from quality101 import crowd_map
from collections import defaultdict
from types import SimpleNamespace
import argparse,ctypes,cv2
def propose(items,covered,occ):
    windows=defaultdict(list);tasks=defaultdict(dict)
    for k,tr in items.items():
        if k in covered:continue
        a=[o for o in tr['observations'] if not o.get('interpolated',False)]
        if len(a)<16:continue
        f=np.array([r['source_frame'] for r in a]);b=np.array([r['bbox_xyxy'] for r in a],float)
        l,t,r,y=b.T;h=y-t;w=r-l
        conf=np.array([o['conf'] for o in a]);visible=np.minimum.reduce([l,t,1920-r,1080-y])>1
        valid=(h>=54)&(w>=14)&(conf>=.10)
        isolation=np.array([max(0,1-2*occ[k].get(int(j),0)) for j in f])
        xy=np.c_[(l+r)/2.,.45*t+.55*y];options=[]
        for i,j in enumerate(np.searchsorted(f,f+30)):
            if j-i<16:continue
            sl=slice(i,j);mh=np.median(h[sl])
            if valid[sl].sum()<16 or mh<64 or visible[sl].sum()<14:continue
            if np.diff(f[sl]).max()>3:continue
            displacement=np.linalg.norm(np.median(xy[i:i+3],0)-np.median(xy[j-3:j],0))/max(mh,1.)
            if displacement<.16 or isolation[sl].mean()<.34:continue
            q=.26*(j-i)/30.+.21*isolation[sl].mean()+.15*conf[sl].mean()+.18*visible[sl].mean()+.1*min(1,mh/170)+.1*min(1,displacement)
            options.append((q,j-i,-i,j))
        chosen=[]
        for score,n,neg,j in sorted(options,reverse=True):
            i=-neg
            if any(not (j<=u or i>=v) for u,v in chosen):continue
            chosen.append((i,j));windows[k].append([int(x) for x in f[i:j]])
            for o in a[i:j]:tasks[o['source_frame']][k]=o['bbox_xyxy']
            if len(chosen)>=2:break
    return windows,tasks
def runs(fr):
    if len(fr)<16:return []
    allframes=np.asarray(fr)
    if not (np.diff(allframes)>0).all():raise ValueError('duplicate frames')
    intervals=np.split(np.arange(len(fr)),np.flatnonzero(np.diff(allframes)>2)+1)
    return [ind for ind in intervals if len(ind)>=16 and allframes[ind[-1]]-allframes[ind[0]]<30]
def confidence(masks,scores):
    a=masks>127;area=a.mean(axis=(1,2))
    jump=np.mean(np.clip((np.mean(a[1:]!=a[:-1],axis=(1,2))-.16)/.18,0,1))
    cont=np.exp(-3*np.abs(np.diff(area)).mean()/max(.02,area.mean())-3*jump)
    legs=a[:,43:60].sum(2);body=a[:,13:38].sum(2)
    limbs=np.mean((legs>1)&(legs<31))*np.mean((body>4)&(body<39))
    iou,conf,h,iso=np.mean(scores,axis=0)
    feat=[len(a)/30,np.clip((iou-.48)/.32,0,1),np.clip((conf-.25)/.65,0,1),min(1,h/165),
          iso,limbs,cont,0.]
    q=float(np.dot(feat,[.20,.15,.10,.10,.18,.10,.17,0.]))
    if cont<.29 or limbs<.30 or iso<.40:return 0.,feat
    return q*(.76+.24*min(1,len(a)/24.)),feat
def process(model,items,c,fetch,covered,prior):
    from silhouette101 import collect,CONF,select_mask,reference_box,track_reference
    occ=crowd_map(items);windows,tasks=propose(items,covered,occ)
    store={};batch=[];start=time.monotonic()
    def flush():
        if not batch:return
        out=model.predict([u[0] for u in batch],device=0,imgsz=320,rect=False,retina_masks=True,
                           classes=[0],conf=CONF,iou=.65,max_det=8,batch=24,verbose=False,save=False)
        if len(out)!=len(batch):raise RuntimeError('short segmentation batch')
        for (chip,(k,f,b)),det in zip(batch,out):
            tmp=SimpleNamespace(orig_shape=det.orig_shape,masks=None,boxes=det.boxes.cpu())
            if det.masks is not None:tmp.masks=SimpleNamespace(data=det.masks.data.cpu().byte())
            store[k,f]=(b,tmp)
        batch.clear()
    for row in collect(tasks,fetch):
        batch.append(row)
        if len(batch)>=24:flush()
    flush()
    entries=[]
    for k,parts in windows.items():
        best=None
        for ids in parts:
            raw=[(f,*store[k,f]) for f in ids]
            cal=track_reference(raw,prior)
            masks=[];frames=[];qualities=[]
            for f,b,seg in raw:
                reason,mask=select_mask(seg,b,cal)
                if mask is None:continue
                boxes=seg.boxes.xyxy.numpy();target=reference_box(b,cal)
                overlap=np.maximum(0,np.minimum(target[2:],boxes[:,2:])-np.maximum(target[:2],boxes[:,:2]))
                area=overlap.prod(1)
                iou=area/np.maximum(1,np.prod(target[2:]-target[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-area)
                score=seg.boxes.conf.numpy()[int(iou.argmax())]
                qualities.append([iou.max(),score,b[3]-b[1],max(0,1-2*occ[k].get(f,0))])
                frames.append(f);masks.append(mask)
            for sel in runs(frames):
                a=np.stack(masks)[sel];sec=np.array(frames)[sel];q,feats=confidence(a,np.array(qualities)[sel])
                if q<.58:continue
                if best is None or q>best[1]:
                    best=(k,q,feats,np.pad(sec,(0,30-len(sec)),constant_values=-1),np.pad(a,((0,30-len(a)),(0,0),(0,0))))
        if best:entries.append(best)
    stats=dict(tracks=len(items),covered=len(covered),tried=len(windows),picked=len(entries),crops=len(store),seconds=round(time.monotonic()-start,2))
    if entries:names,q,vec,ids,sil=zip(*entries)
    else:names=q=vec=ids=sil=[]
    return stats,dict(keys=np.array(names,dtype='U64'),tags=np.full(len(names),'short',dtype='U8'),
       frames=np.asarray(ids,np.int32).reshape(-1,30),sil=np.asarray(sil,np.uint8).reshape(-1,30,64,44),
       q=np.array(q,float),features=np.asarray(vec,float).reshape(-1,8))
def encode(model,blobs,controls=True):
    from features10 import controls as operations
    from network10 import embed
    nctrl=7 if controls else 1
    out=np.zeros((len(blobs['keys']),nctrl,256,16),'float32')
    for i,(fr,a) in enumerate(zip(blobs['frames'],blobs['sil'])):
        ids=fr[fr>=0];num=len(ids)
        if not (16<=num<=30 and np.diff(ids).min()>0 and np.diff(ids).max()<=2 and np.ptp(ids)<30):raise ValueError('bad short window')
        x=a[:num];token=hashlib.sha256(x.tobytes()).hexdigest()
        out[i]=embed(model,operations(x,token) if controls else x[None])
    return dict(z=out,**{k:blobs[k] for k in ('keys','tags','frames','q','features')})
def filepath(s,c,stage):return CACHE/f'partial_{stage}/{s}_{c}.npz'
def run(parts,stage):
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    model=None
    for part in parts:
        for s,scene,cams in clips(part):
            for c in cams:
                src=(CACHE/f'mask320/{s}_{c}.npz') if stage=='mask' else filepath(s,c,'mask')
                token=sha(src)+sha(Path(__file__))
                dest=filepath(s,c,stage)
                if dest.is_file():
                    with np.load(dest,allow_pickle=False) as h:assert str(h['token'])==token
                    continue
                with np.load(src,allow_pickle=False) as h:
                    stats=json.loads(str(h['metadata']))
                    if stage=='mask':seen={str(k) for k in h['keys']}
                    else:data={key:h[key] for key in ['keys','tags','frames','sil','q','features']}
                if stage=='mask':
                    from silhouette101 import create
                    if model is None:model=create()
                    stats,rows=process(model,selected(s,c),c,lambda f:frame(s,c,f),seen,np.asarray(stats['scale']))
                else:
                    from gait101 import create
                    if model is None:model=create()
                    rows=encode(model,data)
                npz(dest,token=token,metadata=json.dumps(stats),**rows)
                print('SHORT',stage,s,c,stats['tried'],stats['picked'],stats['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['mask','gait']);p.add_argument('sets',nargs='+')
    a=p.parse_args();run(a.sets,a.stage)
