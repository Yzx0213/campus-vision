"""Auditable loss accounting for common people without exporting identities.
Detection opportunity is an upper bound, not a one-to-one true positive count.
The same GT identity may contribute to multiple periods.
"""
from common101 import *
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from src.tracking.offline_refine import iou
from collections import Counter
def attributes(truth,raw):
    n=Counter();h50=Counter();hit=Counter();heights=Counter()
    a=raw[raw[:,5]>=.05];f=np.searchsorted(a[:,0],range(int(max(truth,default=0))+2))
    for i,people in truth.items():
        if not people:continue
        b=a[f[i]:f[i+1],1:5]
        match=iou(b,[r['bbox_xyxy'] for r in people]).max(0) if len(b) else np.zeros(len(people))
        for j,x in enumerate(people):
            p=x['gt_id'];height=x['bbox_xyxy'][3]-x['bbox_xyxy'][1]
            n[p]+=1;heights[p]=max(heights[p],height)
            if height>=50:h50[p]+=1
            if match[j]>=.50:hit[p]+=1
    return n,h50,hit,heights
def assign(c,truth,group,cut):
    tag=f'cam_{c}';rows=[{**t,'tracklet_key':k} for k,t in group.items()]
    return map_tracklets_to_gt({tag:rows},{tag:truth},iou_thresh=.50,min_match_ratio=cut)
def observe(cams,truths,support,alltracks,eligible,cut):
    y=[];states=[]
    for i,c in enumerate(cams):
        z=assign(c,truths[i],alltracks[i],cut)
        y.append(np.array([z[k] if z.get(k) is not None else -1 for k in eligible[i]],int))
        n,h,hit,height=support[i]
        states.append(dict(present=set(n),ten={p for p in n if n[p]>=10},peak50={p for p in n if height[p]>=50},
                    tall={p for p in n if h[p]>=10},box={p for p in n if hit[p]>=1},
                    boxes10={p for p in n if hit[p]>=10},track=set(z.values())-{None},mapped=set(y[-1])-{-1}))
    a,b=states;common=a['present']&b['present']
    out={f'{k}_{name}':len(common&candidate) for k in a for name,candidate in [('a',a[k]),('b',b[k]),('joint',a[k]&b[k])]}
    return y,common,a['tall']&b['tall'],out
def aggregate(folder,rows):
    emit(folder/'funnel_periods.csv',rows)
    result=[];dims=('scene','arm','cutoff')
    for item in sorted({tuple(r[k] for k in dims) for r in rows}):
        group=[r for r in rows if tuple(r[k] for k in dims)==item]
        result.append(dict(zip(dims,item),periods=len(group),**{k:sum(r[k] for r in group) for k in group[0] if k not in (*dims,'clip')}))
    emit(folder/'funnel.csv',result)
    for r in result:
        if r['cutoff']==.3:print(r,flush=True)
def extension():
    import score_transfer101 as ex
    ex.enable();z=ex.verified();sign=sha(ex.XSEAL);out=[]
    pipeline=table(ex.XDIR/'person_blocks.csv')
    for rec in z['reports']:
        s,sc=rec['clip'],rec['scene'];cams=ex.XPAIR[sc]
        truths=[ex.ground_ext(s,c,sign) for c in cams]
        alltracks=[tracks(s,c) for c in cams];eligible=[selected(s,c) for c in cams]
        evidence=[]
        for c,g in zip(cams,truths):
            with np.load(CACHE/f'det/{s}_{c}.npz',allow_pickle=False) as t:evidence.append(attributes(g,t['boxes']))
        for cut in (.3,.5):
            _,joint,_,facts=observe(cams,truths,evidence,alltracks,eligible,cut)
            row=next(r for r in pipeline if r['clip']==s and r['scene']==sc and r['method']=='routed' and float(r['cutoff'])==cut)
            assert int(row['mapped'])==facts['mapped_joint'] and int(row['gt_common'])==len(joint)
            out.append(dict(clip=s,scene=sc,arm='old',cutoff=cut,**facts))
        print('verified',s,sc,flush=True)
    aggregate(ex.XDIR,out)
if __name__=='__main__':extension()
