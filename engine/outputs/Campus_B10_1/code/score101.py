"""Post-prediction scoring. Identity labels are never a ranking or window-selection input."""
from common101 import *
from collections import Counter,defaultdict
from functools import lru_cache
from src.evaluation.scout_gt import load_scout_mot_gt,compute_iou_xyxy
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from types import SimpleNamespace
import math
def allowed(s):
    if s in FRESH:
        rec=load(R/'seal.json');must(D/'design/frozen.json',rec['policy'])
        assert rec['n_banks']==len(FRESH)*len(PAIR)
@lru_cache(maxsize=10)
def ground(s,c):
    allowed(s)
    path=DS/f'annotations/mot_format/sequence_{seq(s)}/cam_{c}.txt'
    return load_scout_mot_gt(path,source_frame_ids=sample(s,c))
def support_for(t,gt,frames,person):
    count=0;seen=0
    for o in t['observations']:
        if o['source_frame'] not in frames:continue
        seen+=1;ov=0.;chosen=None
        for a in gt.get(o['frame_idx'],[]):
            val=compute_iou_xyxy(o['bbox_xyxy'],a['bbox_xyxy'])
            if val>ov:ov=val;chosen=a['gt_id']
        count+=int(ov>=.5 and chosen==person)
    if seen!=len(frames):raise ValueError('frame mismatch')
    return count
@lru_cache(maxsize=64)
def labels(s,scene,threshold=.30):
    allowed(s)
    group={};gt={};keys=[]
    for c in PAIR[scene]:
        items=selected(s,c);keys.append(list(items));cid='cam_'+str(c)
        gt[cid]=ground(s,c);grp=[]
        for k,t in items.items():
            grp.append(dict(**{**t,'tracklet_key':k}))
        group[cid]=grp
    mp=map_tracklets_to_gt(group,gt,iou_thresh=.50,min_match_ratio=threshold)
    sides=[np.array([mp[k] if mp.get(k) is not None else -1 for k in g],dtype=int) for g in keys]
    return keys,sides
def case_id(s,scene,side,i):
    return hashlib.sha256(f'B8/{s}/{scene}/{side}/{i}/B10'.encode()).hexdigest()[:12]
def find_rank(y,order):
    y_=y[order];n=int(y_.sum())
    if not n:return 0,0.
    rank=1+int(np.argmax(y_))
    return rank,float((y_.cumsum()*y_/np.arange(1,len(y_)+1)).sum()/n)
def quick(sides,orders):
    seen=correct=rank5=0;ap_sum=0.
    for side,order in enumerate(orders):
        x=sides[side];y=sides[1-side]
        if not len(y):continue
        hit=(y[order]==x[:,None])&(x[:,None]>=0)
        nonempty=hit.any(axis=1)
        if not nonempty.any():continue
        h=hit[nonempty]
        seen+=len(h);correct+=int(h[:,0].sum());rank5+=int(h[:,:5].any(axis=1).sum())
        ap_sum+=float(((h.cumsum(axis=1)*h/np.arange(1,len(y)+1)).sum(axis=1)/h.sum(axis=1)).sum())
    return np.array([seen,correct,rank5,ap_sum],float)
def ordering(score):
    return tuple(np.argsort(-q,axis=1,kind='stable') for q in [score,score.T])
def packed(a):
    n,r1,r5,ap=a
    return dict(n=int(n),correct=int(r1),correct5=int(r5),rank1=round(r1/n,7) if n else None,rank5=round(r5/n,7) if n else None,mAP=round(ap/n,7) if n else None)
def summarize(banklist):
    return packed(np.sum(np.stack(banklist),axis=0))
