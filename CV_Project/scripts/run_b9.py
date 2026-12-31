"""Offline B9 for an arbitrary contiguous, synchronized interval from the fixed SCOUT sequence 2 cameras.
Requires the original weights. No GT, no external calls. Refuse to overwrite existing exported runs.
"""
from b9_replay import *
from b9_inference import infer_from_dets
from run_b8 import detect_frames
import re

def predict_interval(scene,source,start,count,name,*,destination=None,conservative=False):
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,55}',name):raise ValueError('Choose an ASCII run name')
    if start<0 or count<1:raise ValueError('Invalid time interval')
    out=(ROOT/'outputs' if destination is None else Path(destination))/name
    if out.exists():raise FileExistsError(out)
    if conservative:stable_search.st.verify_policy()
    else:check_mot()
    verify_search()
    ids=list(range(start,start+count))
    detectors=candidate_detector(TAG)
    if detectors.weights_sha256!=M['sha']['weights/'+M['model']]:raise ValueError('Detector differs')
    raw={};a={};tr={};emb={}
    for c in PAIRS[scene]:
        a[c]=detect_frames(detectors,source,ids,c)
        raw[c]=stable_search.st.infer_stable(c,ids,a[c]) if conservative else infer_from_dets(c,ids,a[c])
        tr[f'cam_{c}']=convert(c,raw[c],ids)
        print('B9-S' if conservative else 'B9',c,len(ids),'frames',len(raw[c]),'tracks',flush=True)
    del detectors
    osnet=setup_net()
    for c in PAIRS[scene]:
        emb.update(extract(osnet,tr[f'cam_{c}'],lambda i:read_frame(source,c,ids[i])))
    del osnet
    if not any(tr.values()):raise ValueError('No stable trajectories in either camera')
    out.mkdir()
    export(scene,out,source,ids,a,raw,tr,emb,test=False,conservative=conservative)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=PAIRS,required=True)
    p.add_argument('--source',type=Path,default=D)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--count',type=int,default=300)
    p.add_argument('--stable',action='store_true')
    p.add_argument('--name',required=True)
    a=p.parse_args()
    predict_interval(a.scene,a.source,a.start,a.count,a.name,conservative=a.stable)