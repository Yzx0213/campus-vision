"""Efficient matching and window diagnostics for development. Final MOT uses motmetrics."""
from b9_common import *
from src.tracking.offline_refine import iou
from scipy.optimize import linear_sum_assignment

def match_stats(gtdata,tracks,size=50,details=False):
    pred=defaultdict(list);filled=set();n_obs=0
    for index,t in enumerate(tracks):
        for ob in t['observations']:
            f=ob['frame_idx'];pred[f].append((index,ob['bbox_xyxy']));n_obs+=1
            if ob.get('interpolated'):filled.add((f,index))
    gid={p['gt_id']:0 for pp in gtdata.values() for p in pp};gid={k:i for i,k in enumerate(gid)}
    possible=np.zeros((len(gid),len(tracks)),int)
    last={};matched={};switches=[];visible=defaultdict(list)
    for f in sorted(gtdata):
        truth=gtdata[f];p=pred[f];keys=[g['gt_id'] for g in truth]
        for k in keys:visible[k].append(f)
        if not p or not truth:continue
        box=iou([g['bbox_xyxy'] for g in truth],[b for j,b in p])
        for i,j in zip(*np.where(box>=.50)):possible[gid[keys[i]],p[j][0]]+=1
        index={k:j for j,(k,_) in enumerate(p)}
        for i,k in enumerate(keys):
            j=index.get(last.get(k))
            if j is not None and box[i,j]>=.50:
                matched[k,f]=p[j][0]
                box[i,:]=box[:,j]=0.
        if box.max()<.5:continue
        r,col=linear_sum_assignment(np.where(box>=.5,1.-box,1.e5))
        for i,j in zip(r,col):
            if box[i,j]<.5:continue
            k=keys[i];idx=p[j][0]
            if k in last and last[k]!=idx:switches.append((f,last[k],idx))
            matched[k,f]=idx
            last[k]=idx
    ng=sum(len(p) for p in gtdata.values());tp=len(matched)
    fn=ng-tp;fp=n_obs-tp
    r,c=linear_sum_assignment(-possible)
    itp=possible[r,c].sum()
    fm=total=clean=measured=missed=changed=0
    for k,frames in visible.items():
        was_hit=had=False;bucket=[];prev=-2
        for f in frames:
            ok=(k,f) in matched
            if not was_hit and ok and had:fm+=1
            was_hit=ok;had|=ok
            if f!=prev+1:bucket=[]
            prev=f
            bucket.append((f,matched.get((k,f))))
            if len(bucket)==size:
                total+=1
                vals={idx for _,idx in bucket}
                perfect=len(vals)==1 and None not in vals
                clean+=int(perfect);measured+=int(perfect and not any(row in filled for row in bucket))
                missed+=int(vals=={None});changed+=int(len(vals-{None})>1)
                bucket=[]
    result=dict(IDF1=round(2*float(itp)/max(1,ng+n_obs),4),MOTA=round(1-(fn+fp+len(switches))/max(1,ng),4),recall=round(tp/max(1,ng),4),precision=round(tp/max(1,n_obs),4),IDSW=len(switches),FM=fm,FN=fn,FP=fp,GT=ng,id_rate=round(1000*len(switches)/max(1,tp),5),windows=total,clean=clean,measured=measured,missed=missed,changed=changed,filled=len(filled),tracks=len(tracks))
    return (result,switches) if details else result
