"""Frozen detector inputs for B8. Scoring and the inference path access different functions."""
from __future__ import annotations
from b7_common import *
import b7_common as prev
from datetime import datetime
import argparse
B=ROOT/'experiments/b8'
TEMP=ROOT/'.cache/b8'
M=load(E/'lock.json')
TAG=M['tag']
def ids_for(cam,part):
    if part in ('val','test','fresh'):return frame_list(cam,part)
    if part=='dev':return list(range(1200,1800) if cam<20 else range(3000,3600))
    if part=='fit':return list(range(5000,6000))
    if part=='hold':return list(range(2400,3000))
    if part=='transfer':return list(range(8400,9600) if cam<20 else range(7200,8400))
    raise KeyError(part)
def source_ids(part,c):
    return ids_for(c,part)
def detfile(cam,part):
    if part in ('val','test','fresh'):return E/f'pred/{part}/{TAG}_{cam}.npz'
    return B/f'detections/{part}_{cam}.npz'
def detections(cam,part):
    with np.load(detfile(cam,part),allow_pickle=False) as d:
        assert d['ids'].tolist()==ids_for(cam,part)
        assert str(d['sha'])==M['sha']['weights/'+M['model']]
        a=d['boxes']
    return a[(a[:,5]>=.05)&((a[:,3]-a[:,1])>=2)&((a[:,4]-a[:,2])>=2)].copy()
def now():return datetime.now().astimezone().isoformat()
def load_data(c,part):
    return gt(c,ids_for(c,part))
def track_reference(c,part):
    if part in ('test','fresh'):return E/f'{part}/B7_cam_{c}.json'
    if part=='val':return E/f'val_tracks/{M["tracker"]}_{c}.json'
    return B/f'base/{part}_{c}.json'
def ok(split,c):return detfile(c,split).is_file()
def matrix_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def prepare(source,parts=('fit','hold','transfer','dev')):
    plan=load(B/'design.json')
    check_lock()
    dest=B/'detections';dest.mkdir(exist_ok=True)
    for c in CAMS:
        used=set(ids_for(c,'fit')+frame_ids(c,'train')+frame_ids(c,'val')+ids_for(c,'val')+ids_for(c,'test')+ids_for(c,'fresh'))
        for part in ('hold','transfer'):
            ids=ids_for(c,part);assert len(ids)==len(set(ids)) and not set(ids)&used
            used.update(ids)
        rel=f'annotations/mot_format/sequence_2/cam_{c}.txt'
        assert sha(source/rel)==sha(D/rel)
    net=candidate_detector(TAG)
    assert net.weights_sha256==M['sha']['weights/'+M['model']]
    for part in parts:
        for c in CAMS:
            p=detfile(c,part)
            if p.is_file():
                detections(c,part);continue
            begin=time.monotonic()
            ids=ids_for(c,part)
            result=[]
            batch=6
            with ThreadPoolExecutor(max_workers=2) as pool:
                waiting={}
                for i in range(0,len(ids),batch):
                    for j in range(i,min(i+batch*2,len(ids))):
                        if j not in waiting:waiting[j]=pool.submit(read_frame,source,c,ids[j])
                    frames=[waiting.pop(j).result() for j in range(i,min(i+batch,len(ids)))]
                    pred=net.detect_batch(frames,conf=.001)
                    assert len(pred)==len(frames)
                    for j,dets in enumerate(pred):
                        result.extend((i+j,*d.bbox_xyxy,d.conf) for d in dets if d.conf>=.05)
            arr=np.asarray(result,dtype='float64').reshape(-1,6)
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,boxes=arr,ids=ids,sha=net.weights_sha256,batch=batch,elapsed=time.monotonic()-begin)
            tmp.replace(p)
            print('READY',part,c,len(ids),len(arr),round(time.monotonic()-begin,1),flush=True)
    print('ALL READY',flush=True)
if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('--source',type=Path,required=True)
    prepare(pp.parse_args().source)
