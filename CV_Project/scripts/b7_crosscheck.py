"""Independent vectorized AP cross-check. The project evaluator remains the source of reported metrics."""
from b7_common import *

def overlaps(boxes,ann):
    if not ann:return np.empty((len(boxes),0),dtype=float)
    gt_boxes=np.asarray([t['bbox_xyxy'] for t in ann],float)
    xy=np.maximum(0,np.minimum(boxes[:,None,2:],gt_boxes[:,2:])-np.maximum(boxes[:,None,:2],gt_boxes[:,:2]))
    intersection=xy[:,:,0]*xy[:,:,1]
    def area(b):return np.prod(np.maximum(0,b[:,2:]-b[:,:2]),axis=1)
    union=area(boxes)[:,None]+area(gt_boxes)-intersection
    return intersection/np.maximum(union,1.e-12)

def verify_ap(a,g,ign):
    count=sum(map(len,g.values()))
    assert count and np.all(a[1:,0]>=a[:-1,0])
    limits=np.round(np.arange(10)*.05+.5,2)
    status=np.zeros((10,len(a)),dtype='int8')
    # Match by descending score inside each frame. GT indexes are independent across frames.
    for idx in np.flatnonzero(np.r_[True,a[1:,0]!=a[:-1,0]]):
        f=int(a[idx,0])
        end=int(np.searchsorted(a[:,0],f,side='right'))
        ix=np.argsort(-a[idx:end,5],kind='stable')+idx
        box=a[ix,1:5]
        score=overlaps(box,g.get(f,[]))
        ignore=overlaps(box,ign.get(f,[]))
        if ignore.size:
            status[:,ix]=-1*(ignore.max(axis=1)[None,:]>=limits[:,None])
        if not score.size:continue
        # An unmatched detection in an ignore zone stays -1. A regular match takes precedence.
        matched=np.zeros((len(limits),score.shape[1]),dtype=bool)
        for j in np.flatnonzero(score.max(axis=1)>=.50):
            cand=np.where(matched,-1,score[j])
            best=cand.argmax(axis=1)
            good=np.flatnonzero(cand[np.arange(10),best]>=limits)
            matched[good,best[good]]=True
            status[good,ix[j]]=1
    order=np.argsort(-a[:,5],kind='stable')
    curve=[]
    for ranks in status:
        y=ranks[order];y=y[y>=0]
        precision=np.cumsum(y)/np.arange(1,len(y)+1)
        envelope=np.maximum.accumulate(precision[::-1])[::-1]
        curve.append(round(float(envelope[y==1].sum()/count),5))
    point=status[0,a[:,5]>=.05]
    tp=int((point==1).sum());fp=int((point==0).sum())
    return dict(AP50=round(curve[0],4),AP50_95=round(float(np.mean(curve)),4),precision=round(tp/max(1,tp+fp),4),recall=round(tp/count,4))
def check(split):
    from b7_display import b6_array
    tag=load(E/'detector.json')['tag']
    for c in CAMS:
        ids=frame_list(c,split)
        g,ig=gt(c,ids,'h50')
        for v in (['B7'] if split=='val' else ['B6','B7']):
            a=b6_array(c,split) if v=='B6' else get_prediction(split,tag,c)
            values=verify_ap(a,g,ig)
            if split=='val':
                r=next(r for r in rows(E/'detector_val.csv') if r['camera']==str(c))
                ref=dict(zip(values,[float(r[k]) for k in ['mAP@0.5','mAP@0.5:0.95','precision@0.5','recall@0.5']]))
            else:
                r=next(r for r in rows(E/f'{split}_camera.csv') if r['cam']==f'cam_{c}' and r['version']==v)
                ref={k:float(r[k]) for k in values}
            print(split,v,c,values,flush=True)
            assert values==ref,(split,c,values,ref)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['val','all'],default='all')
    parts=['val'] if p.parse_args().part=='val' else ['val','test','fresh']
    for split in parts:check(split)
    print('MATCH',parts)
