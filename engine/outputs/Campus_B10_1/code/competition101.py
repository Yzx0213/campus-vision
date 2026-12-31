"""Optional time-aware suppression of conflicting claims, no annotated data.

If A1 and A2 are both observed at the same instant, they normally cannot
both represent the same person seen in B. Fragments not seen together
do not compete. Assignment stays soft because track switches exist.
"""
import numpy as np

def co_presence(group,min_frames=5):
    live=[{int(r['source_frame']) for r in row['observations'] if not r.get('interpolated',False)} for row in group.values()]
    n=len(live);co=np.zeros((n,n),bool)
    for i,x in enumerate(live):
        for j in range(i):
            if len(x&live[j])>=min_frames:
                co[i,j]=co[j,i]=True
    return co

def pressure(x,conflicts):
    """A more confident rival for a target can reduce its priority."""
    out=np.zeros_like(x,dtype=np.float64)
    if not x.size or x.shape[1]<2:return out
    choice=np.argmax(x,axis=1)
    top=x[np.arange(len(x)),choice]
    alternate=np.partition(x,-2,axis=1)[:,-2]
    preference=np.clip((top-alternate)/.10,0.,1.)
    for i,c in enumerate(choice):
        rivals=conflicts[i]
        if rivals.any():
            losses=np.clip(top[i]-x[rivals,c]+.035,0.,.24)*preference[i]
            out[rivals,c]=np.maximum(out[rivals,c],losses)
    return out

def penalty(score,items,all_times=False):
    score=np.asarray(score,float)
    if score.shape!=tuple(len(g) for g in items) or not np.isfinite(score).all():raise ValueError('Invalid pairwise score')
    co=[~np.eye(len(g),dtype=bool) if all_times else co_presence(g) for g in items]
    return pressure(score,co[0])+pressure(score.T,co[1]).T

def resolve(score,items,strength,all_times=False):
    if not strength:return score
    return score-float(strength)*penalty(score,items,all_times)

def shift_stream(group,delta):
    if not delta:return group
    return {key:{**row,'observations':[{**p,'source_frame':int(p['source_frame'])+int(delta)} for p in row['observations']]} for key,row in group.items()}
