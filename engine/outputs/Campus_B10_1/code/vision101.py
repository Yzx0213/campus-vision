"""Frozen detector, tracker and appearance extraction. This file does not load evaluation labels."""
from common101 import *
import cv2, argparse,ctypes
import b8_tracker as tracker
import b9_descriptors as appearance
from b8_calibrate import calibrate
from b7_common import candidate_detector
from concurrent.futures import ThreadPoolExecutor
from collections import deque
CFG=load(B8/'tracking_lock.json')['config']
DET=load(PRE/'experiments/b7/lock.json')
def stream(ids,fetch):
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending=deque()
        for i in ids:
            pending.append((i,pool.submit(fetch,i)))
            if len(pending)>8:
                f,p=pending.popleft();yield f,p.result()
        while pending:
            f,p=pending.popleft();yield f,p.result()
def create_detector():
    model=candidate_detector(DET['tag'])
    if model.weights_sha256!=DET['sha']['weights/'+DET['model']]:raise ValueError('unexpected detector')
    return model
def infer(model,ids,fetch):
    batch=[];rows=[]
    def flush():
        if not batch:return
        outputs=model.detect_batch([a for i,a in batch],conf=.001)
        assert len(outputs)==len(batch)
        for (i,_),ds in zip(batch,outputs):
            rows.extend((i,*d.bbox_xyxy,d.conf) for d in ds if d.conf>=.05)
        batch.clear()
    for i,im in stream(range(len(ids)),fetch):
        if im.shape!=(1080,1920,3):raise ValueError('normalize before detector')
        batch.append((i,im))
        if len(batch)>=6:flush()
    flush()
    a=np.asarray(rows,dtype='float64').reshape(-1,6)
    assert np.isfinite(a).all()
    return a[(a[:,3]-a[:,1]>=2)&(a[:,4]-a[:,2]>=2)]
def track(a,ids,c):
    if not len(a):return []
    tracker.TEMP=CACHE/'byte_tmp'
    p,z=calibrate(a,len(ids),c,load(B8/'cal2.json'))
    return tracker.predict((a,p,z),ids,c,CFG,None)
def embeddings(model,items,ids,c,fetch):
    tr=appearance.convert(c,items,ids)
    return appearance.extract(model,tr,fetch)
def cache_one(models,s,c):
    assert s in SLICES
    start=time.monotonic()
    pp=tracks_path(s,c);vv=desc_path(s,c);cache=CACHE/f'det/{s}_{c}.npz'
    ids=sample(s,c);fetch=lambda i:frame(s,c,ids[i])
    src=source_hash(s,c)
    if cache.exists():
        with np.load(cache,allow_pickle=False) as a:
            assert str(a['src'])==src and str(a['tag'])==DET['tag']
            pred=a['boxes']
    else:
        if 'det' not in models:models['det']=create_detector()
        pred=infer(models['det'],ids,fetch)
        npz(cache,boxes=pred,src=src,ids=ids,tag=DET['tag'])
    det=time.monotonic()
    if pp.exists():
        shared=load(pp);assert shared['source']==src and shared['tracking']==sha(B8/'tracking_lock.json')
        items=shared['tracklets']
    else:
        items=track(pred,ids,c)
        save(pp,dict(source=src,tracking=sha(B8/'tracking_lock.json'),tracklets=items))
    trk=time.monotonic()
    if not vv.exists():
        if 'net' not in models:models['net']=appearance.setup_net()
        z=embeddings(models['net'],items,ids,c,fetch)
        vectors=np.stack(list(z.values())) if z else np.empty((0,2824),dtype='float32')
        npz(vv,sha=sha(pp),code=sha(PRE/'scripts/b9_descriptors.py'),keys=np.array(list(z),dtype='U64'),features=vectors)
    z=selected(s,c)
    receipt=dict(**record(s,c),detections=len(pred),tracks=len(items),described=len(z),
          det_s=round(det-start,2),track_s=round(trk-det,2),appearance_s=round(time.monotonic()-trk,2),
          det_file=sha(cache),trk_file=sha(pp),look_file=sha(vv))
    save(CACHE/f'receipts/{s}_{c}.json',receipt)
    print('complete',s,c,len(ids),len(pred),len(items),len(z),round(time.monotonic()-start,1),flush=True)
def run(stages,wait=False):
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    remaining=[(s,c) for s,scene,cams in clips(stages) for c in cams]
    models={};start=time.monotonic()
    while remaining:
        progress=False
        for s,c in tuple(remaining):
            if not (FRAMES/f'{s}_{c}.json').exists():continue
            receipt=CACHE/f'receipts/{s}_{c}.json'
            if not receipt.exists():cache_one(models,s,c)
            else:
                status=load(receipt);must(desc_path(s,c),status['look_file']);must(tracks_path(s,c),status['trk_file'])
            remaining.remove((s,c));progress=True
        if not progress:
            if not wait or time.monotonic()-start>3*3600:raise RuntimeError(('Missing frames',remaining))
            time.sleep(5.)
    print('VISION DONE',stages,flush=True)
def test():
    from b8_common import detections
    for c in (23,12):
        s='fit';ids=sample(s,c);a=detections(c,s)
        out=track(a,ids,c)
        original=load(tracks_path(s,c))['tracklets']
        assert out==original,(c,len(out),len(original))
        print('Tracker reproduction',c,len(original),flush=True)
    s='fit';c=23;ids=sample(s,c)
    det=create_detector();a=infer(det,ids[:12],lambda i:frame(s,c,ids[i]))
    old=detections(c,s);match=old[old[:,0]<12]
    print('detector smoke',len(a),len(match),flush=True)
    alltracks=load(tracks_path(s,c))['tracklets']
    z=embeddings(appearance.setup_net(),alltracks,ids,c,lambda i:frame(s,c,ids[i]))
    cached=desc(s,c)
    assert z.keys()==cached.keys()
    print('appearance',len(z),max(float(np.max(np.abs(z[k]-cached[k]))) for k in z),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['test','boot','new','allnew']);p.add_argument('--wait',action='store_true')
    opt=p.parse_args()
    if opt.stage=='test':test()
    else:run(opt.stage,opt.wait)
