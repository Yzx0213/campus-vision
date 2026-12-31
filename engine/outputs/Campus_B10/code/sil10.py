"""Infer anonymous binary silhouette sequences, without storing frames or RGB crops."""
from common10 import *
from windows10 import cv2,plan,chips
from collections import Counter
import argparse
import torch
from ultralytics import YOLO
from geometry10 import track_reference,fill_upper_holes

SIZE=320
BS=24
CONF=.18
def normalized(mask):
    rows=np.where(np.any(mask,axis=1))[0]
    if not len(rows):return None
    a=mask[rows[0]:rows[-1]+1].astype(np.uint8)*255
    a=cv2.resize(a,(max(1,int(64*a.shape[1]/a.shape[0])),64),interpolation=cv2.INTER_CUBIC)
    cum=a.sum(0).cumsum()
    if not cum[-1]:return None
    x=int(np.searchsorted(cum,float(cum[-1])/2,side='right'))
    a=np.pad(a,((0,0),(32,32)))
    return a[:,x+10:x+54].copy()
def reference_box(original,cal):
    # SCOUT boxes are projections of fixed 3D cuboids. Match a tight silhouette to
    # a tight proxy; the original track, crop and downstream score do not change.
    wh=original[2:]-original[:2]
    ctr=.5*(original[:2]+original[2:])+wh*cal[2:]
    half=.5*wh*cal[:2]
    return np.r_[ctr-half,ctr+half]
def select_mask(result,original,cal):
    if result.masks is None or not len(result.boxes):return 'none',None
    boxes=result.boxes.xyxy.cpu().numpy()
    box=reference_box(original,cal)
    area=np.prod(np.maximum(0,np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2])),axis=1)
    iou=area/np.maximum(1.,np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-area)
    order=np.argsort(-iou,kind='stable')
    if iou[order[0]]<.50:return 'low_iou',None
    if len(order)>1 and iou[order[0]]-iou[order[1]]<.10:return 'ambiguous',None
    mask=result.masks.data[int(order[0])].cpu().numpy()>0
    if mask.shape!=result.orig_shape:raise RuntimeError('mask coordinates')
    yy=np.where(mask.any(axis=1))[0]
    if not len(yy) or (yy[-1]-yy[0]+1)<.75*(original[3]-original[1]):return 'short',None
    l,t,r,b=np.rint(original).astype(int)
    interior=mask[t:b,l:r]
    if not interior.size or not (.15<=interior.mean()<=.85):return 'fill',None
    m=normalized(fill_upper_holes(mask))
    return ('valid',m) if m is not None else ('short',None)
def run_camera(model,v,s,c):
    tag=slot(v,s,c);dst=mask_path(v,s,c);start=time.perf_counter()
    if dst.exists():
        with np.load(dst,allow_pickle=False) as zz:
            stat=json.loads(str(zz['meta']))
            if stat['code']!=sha(Path(__file__)) or stat['tracks_sha256']!=sha(tracks_path(v,s,c)):raise ValueError('old cache')
            print('Resume',tag,flush=True)
            return stat
    d=plan(v,s,c)
    record=next(x for x in read(RESULT/'projected_box_dev.json') if x['camera']==c)
    cal=np.array([record[k][1] for k in ('width','height','dx','dy')])
    valid={k:[] for k,g in d.items() if g};count=Counter()
    imgs=[];infos=[];proposals={k:[] for k in valid}
    def flush():
        if not imgs:return
        out=model.predict(imgs,device=0,imgsz=SIZE,rect=False,retina_masks=True,classes=[0],conf=CONF,
                          iou=.65,max_det=8,batch=BS,verbose=False,save=False,quantize=16)
        if len(out)!=len(imgs):raise RuntimeError('batch')
        for obj,(k,f,b) in zip(out,infos):
            proposals[k].append((f,b,obj.cpu()))
        imgs.clear();infos.clear()
    for img,info in chips(c,d):
        imgs.append(img);infos.append(info)
        if len(imgs)>=BS:flush()
    flush()
    for k,window in proposals.items():
        local=track_reference(window,cal)
        for f,b,obj in window:
            reason,a=select_mask(obj,b,local)
            count[reason]+=1
            if a is not None:valid[k].append((f,a))
    proposals.clear()
    keys=list(valid)
    data=np.zeros((len(keys),30,64,44),dtype='uint8')
    frames=np.full((len(keys),30),-1,dtype=np.int32)
    gate=np.zeros(len(keys),dtype=bool)
    metrics=Counter()
    for i,k in enumerate(keys):
        seq=valid[k];n=len(seq)
        if n:
            ids,a=zip(*seq);frames[i,:n]=ids;data[i,:n]=np.stack(a)
        if n<24:metrics['too_few']+=1
        elif np.diff(frames[i,:n]).max()>2:metrics['gap']+=1
        else:
            gate[i]=True;metrics['usable']+=1
            if n==30:metrics['continuous']+=1
    if sum(count.values())!=sum(map(len,d.values())):raise ValueError(tag)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    stat=dict(version=v,part=s,camera=c,tracks=len(d),windows=len(valid),crops=sum(count.values()),
              **{r:count[r] for r in ['valid','none','low_iou','ambiguous','short','fill']},
              **{r:metrics[r] for r in ['too_few','gap','usable','continuous']},
              seconds=round(seconds,3),peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/1048576,2),
              code=sha(Path(__file__)),tracks_sha256=sha(tracks_path(v,s,c)))
    save_npz(dst,keys=np.array(keys,dtype='U80'),frames=frames,sil=data,gate=gate,meta=json.dumps(stat))
    print('SIL',tag,'accepted',metrics['usable'],'/',len(keys),'frames',count['valid'],'/',sum(count.values()),
          'in',round(seconds,1),'s',round(sum(count.values())/max(.01,seconds),1),'crops/s',flush=True)
    return stat
def run(dev):
    verify_base()
    if not dev:check_lock()
    p=WORK/'models/yolo11s-seg.pt';require(p,PROTOCOL['model']['seg_sha256'])
    model=YOLO(str(p),task='segment')
    if model.names[0]!='person':raise RuntimeError('segmentation classes')
    data=[];dest=RESULT/('masks_dev.csv' if dev else 'masks_eval.csv')
    for u in units(dev):
        data.append(run_camera(model,*u));savecsv(dest,data)
    print('Complete',sum(r['usable'] for r in data),sum(r['windows'] for r in data),round(sum(r['seconds'] for r in data),1),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('split',choices=['dev','eval'])
    run(arg.parse_args().split=='dev')
