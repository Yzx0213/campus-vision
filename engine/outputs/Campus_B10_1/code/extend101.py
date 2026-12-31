"""Recover short, low-confidence ends anchored in fixed B8 trajectories.
The adjustment uses true detection frames only. A frame without a detection is never added.
All original observations and their interpolation flags remain unchanged.
"""
from temporal101 import *
from follow101 import audit_tracks
from copy import deepcopy
def choices():
    return {'strict':(.40,.51,10),'local':(.28,.44,14),'long':(.22,.42,24),
            'raw_end':(.28,.44,14),'support':(.19,.38,22),'conservative':(.34,.48,18)}
def proposals(a,p,tracks,n,reverse,limit):
    """Extend both tails independently, rejecting positions used by a base observation."""
    occupied=[[] for _ in range(n)];starts=[[] for _ in range(n)]
    for i,e in enumerate(tracks):
        obs=e['observations'];obs=obs[::-1] if reverse else obs
        for o in obs:occupied[o['frame_idx']].append(o['bbox_xyxy'])
        tail=obs[-8:]
        if len(tail)<4:continue
        ref=tail[-1]
        state=np.array([[r['frame_idx'],*r['bbox_xyxy']] for r in tail],float)
        starts[ref['frame_idx']].append((i,state))
    cuts=np.searchsorted(a[:,0],range(n+1));active=[];output=defaultdict_list()
    for f in (range(n-1,-1,-1) if reverse else range(n)):
        slab=a[cuts[f]:cuts[f+1]]
        if active and len(slab):
            idx=np.arange(cuts[f],cuts[f+1]);ix=idx[(iou(slab[:,1:5],occupied[f]).max(axis=1,initial=0)<.42)]
            if len(ix):
                boxes=a[ix,1:5];conf=p[ix]
                forecast=[];before=[]
                for i,m,step in active:
                    dt=f-m[-1,0]
                    b=m[-1,1:];w=np.maximum(2.,b[2:]-b[:2])
                    v=np.clip((b-m[0,1:])/(m[-1,0]-m[0,0]),-.23*np.tile(w,2),.23*np.tile(w,2))
                    forecast.append(b+.82*dt*v);before.append(b)
                m1=iou(forecast,boxes);m0=iou(before,boxes)
                strength=.72*m1+.28*m0
                value=strength+.12*conf[None,:]
                row,col=linear_sum_assignment(-np.where(strength>=.32,value,0))
                for v,j in zip(row,col):
                    if strength[v,j]<.32:continue
                    i,m,step=active[v];q=ix[j]
                    output[i].append((int(q),float(strength[v,j]),float(p[q]),f))
                    pred=.77*boxes[j]+.23*np.asarray(forecast[v])
                    active[v]=(i,np.vstack([m[1:],np.r_[f,pred]]),step)
        # Stop after a missing frame. No extrapolation or synthetic support for the next step.
        active=[(i,m,step+1) for i,m,step in active if step<limit and m[-1,0]==f]
        active.extend((i,m,1) for i,m in starts[f])
    return dict(output)
def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)
def gather(a,p,items,ids):
    return [proposals(a,p,items,len(ids),k,24) for k in (False,True)]
def anchored(a,p,items,ids,probes,method):
    threshold,minimum,length=choices()[method];result=deepcopy(items)
    all_runs=[]
    for side,run in enumerate(probes):
        for i,candidates in run.items():
            block=[]
            for q,ov,conf,f in candidates[:length]:
                val=conf if method!='raw_end' else min(1,max(0,(a[q,5]-.055)*1.76))
                if val<.50*threshold or ov<minimum:break
                block.append((q,ov,val,f))
            if not block:continue
            span=np.arange(1,len(block)+1)
            av=np.cumsum([w[2] for w in block])/span
            best=span[av>=threshold]
            if not len(best):continue
            seq=block[:int(best[-1])]
            if len(seq)<2 and seq[0][2]<.53:continue
            priority=np.mean([w[1]+.13*w[2] for w in seq[:4]])
            all_runs.append((-priority,i,side,seq))
    added={}
    for _,i,side,run in sorted(all_runs):
        obs=result[i]['observations'];extra=[]
        for q,ov,confidence,f in run:
            box=a[q,1:5]
            if iou([box],added.get(f,[])).max(initial=0)>.53:break
            added.setdefault(f,[]).append(box)
            extra.append(dict(frame_idx=f,source_frame=ids[f],bbox_xyxy=box.round(2).tolist(),conf=round(float(a[q,5]),4),recovered=True))
        result[i]['observations']=(extra[::-1]+obs) if side else (obs+extra)
    audit_tracks(result,ids)
    return result
