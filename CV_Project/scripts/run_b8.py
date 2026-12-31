"""Offline B8 for an arbitrary contiguous, synchronized interval from the fixed SCOUT sequence 2 cameras.
Requires the original weights. No GT, no external calls. Refuse to overwrite existing exported runs.
"""
from b8_replay import *
from b8_apply import verify_tracking
from b8_features import frame_stream
import re

def detect_frames(net,source,ids,c):
    detections=[]
    items=[];indices=[]
    def flush():
        if not items:return
        groups=net.detect_batch(items,conf=.001)
        if len(groups)!=len(items):raise RuntimeError('Output count mismatch')
        for idx,det in zip(indices,groups):
            detections.extend([idx,*d.bbox_xyxy,d.conf] for d in det if d.conf>=.05)
        items.clear();indices.clear()
    for i,frame in frame_stream(range(len(ids)),lambda i:read_frame(source,c,ids[i])):
        indices.append(i);items.append(frame)
        if len(items)==6:flush()
    flush()
    a=np.asarray(detections,dtype=float).reshape(-1,6)
    return a[((a[:,3]-a[:,1])>=2)&((a[:,4]-a[:,2])>=2)]

def predict_interval(scene,source,start,count,name,*,destination=None):
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,55}',name):raise ValueError('Choose an ASCII run name')
    if start<0 or count<1:raise ValueError('Invalid time interval')
    out=(ROOT/'outputs' if destination is None else Path(destination))/name
    if out.exists():raise FileExistsError(out)
    lock=verify_tracking()
    verify_routes()
    ids=list(range(start,start+count))
    model=load(B/'cal2.json')
    detectors=candidate_detector(TAG)
    if detectors.weights_sha256!=M['sha']['weights/'+M['model']]:raise ValueError('Detector differs')
    raw={};a={};tr={};emb={}
    for c in PAIRS[scene]:
        a[c]=detect_frames(detectors,source,ids,c)
        raw[c]=apply_boxes(a[c],ids,c,lock,model)
        tr[f'cam_{c}']=convert(c,raw[c],ids)
        print('B8',c,len(ids),'frames',len(raw[c]),'tracks',flush=True)
    del detectors
    osnet=setup_net()
    for c in PAIRS[scene]:
        emb.update(extract(osnet,tr[f'cam_{c}'],lambda i:read_frame(source,c,ids[i])))
    del osnet
    if not any(tr.values()):raise ValueError('No stable trajectories in either camera')
    out.mkdir()
    export(scene,out,source,ids,a,raw,tr,emb,test=False)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=PAIRS,required=True)
    p.add_argument('--source',type=Path,default=D)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--count',type=int,default=300)
    p.add_argument('--name',required=True)
    a=p.parse_args()
    predict_interval(a.scene,a.source,a.start,a.count,a.name)