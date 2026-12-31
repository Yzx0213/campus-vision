"""Offline, non-causal single-camera tracking refinements for the fixed SCOUT views."""
from __future__ import annotations
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

def iou(first,second):
    a,b=np.asarray(first,float).reshape(-1,4),np.asarray(second,float).reshape(-1,4)
    extent=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    cross=extent[:,:,0]*extent[:,:,1]
    area=lambda t:np.maximum(t[:,2]-t[:,0],0)*np.maximum(t[:,3]-t[:,1],0)
    return cross/np.maximum(area(a)[:,None]+area(b)[None,:]-cross,1.e-9)

def temporal_features(a,frames,camera,annotations=None):
    """Use only detections within a six-frame radius. GT affects target labels exclusively."""
    if not len(a) or not (np.all(np.diff(a[:,0])>=0) and a[0,0]>=0 and a[-1,0]<frames):raise ValueError('Empty or unsorted detections')
    if not np.isfinite(a).all():raise ValueError('Nonfinite detections')
    indices=np.searchsorted(a[:,0],np.arange(frames+1))
    y=np.zeros(len(a),dtype=int) if annotations is not None else None
    parts=[]
    for i in range(frames):
        start,end=indices[i:i+2]
        if start==end:continue
        boxes=a[start:end,1:5]
        score=a[start:end,5]
        w,h=np.maximum(1,boxes[:,2:]-boxes[:,:2]).T
        x1,y1,x2,y2=boxes.T
        feat=[score,w,h,w/h,(x1+x2)/3840.,y2/1080.,np.minimum(x1,1920-x2)/w,np.minimum(y1,1080-y2)/h]
        feat.extend(np.full(end-start,float(camera==k)) for k in (12,15,23,24))
        inside=iou(boxes,boxes)
        np.fill_diagonal(inside,0)
        feat.extend([inside.max(axis=1),(inside*score[None,:]).max(axis=1),((inside>.15)&(score[None,:]>score[:,None])).sum(axis=1)])
        support=[]
        for gap in (1,3,6):
            evidence=[]
            for t in (i-gap,i+gap):
                best=np.zeros((end-start,2))
                if 0<=t<frames:
                    alt=a[indices[t]:indices[t+1]]
                    if len(alt):
                        overlap=iou(boxes,alt[:,1:5])
                        j=(overlap*(.5+alt[:,5][None,:])).argmax(axis=1)
                        val=overlap[np.arange(len(j)),j]
                        best[:,0]=val
                        best[:,1]=np.where(val>.05,alt[j,5],0)
                evidence.append(best)
            f,b=evidence
            support.extend([f[:,0]*f[:,1],b[:,0]*b[:,1]])
            feat.extend([np.minimum(f[:,0],b[:,0]),np.maximum(f[:,0],b[:,0]),(f[:,1]+b[:,1])/2,np.maximum(f[:,1],b[:,1])])
        feat.extend([np.max(support,axis=0),np.mean(support,axis=0)])
        parts.append(np.column_stack(feat))
        if annotations is not None:
            truth=[r['bbox_xyxy'] for r in annotations.get(i,[])]
            if truth:
                ov=iou(boxes,truth)
                # Maximize the number of valid matches, then their IoU.
                u,v=linear_sum_assignment(-np.where(ov>=.5,100.+ov,0.))
                y[start+u[ov[u,v]>=.5]]=1
    return np.concatenate(parts).astype(np.float32),y

def train_calibration(x,y):
    """Export just numeric split parameters. Scoring never unpickles a training object."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=15,learning_rate=.085,
        min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1229)
    m.fit(x,y)
    trees=[]
    for step in m._predictors:
        nodes=step[0].nodes
        trees.append([[float(n['value']),int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),bool(n['is_leaf'])] for n in nodes])
    model=dict(features=x.shape[1],samples=len(y),positives=int(y.sum()),bias=float(m._baseline_prediction.item()),trees=trees)
    np.testing.assert_allclose(score_features(x,model),m.predict_proba(x)[:,1],atol=1.e-7)
    return model

def score_features(x,model):
    from scipy.special import expit
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or x.shape[1]!=model['features']:raise ValueError('Invalid feature table')
    total=np.full(len(x),model['bias'],dtype=float)
    rows=np.arange(len(x))
    for tree in model['trees']:
        value,feat,cut,left,right,leaf=np.asarray(tree).T
        feat,left,right=[v.astype(np.intp) for v in (feat,left,right)]
        node=np.zeros(len(x),dtype=np.intp)
        for _ in range(len(tree)+1):
            done=leaf[node].astype(bool)
            if done.all():break
            child=np.where(x[rows,feat[node]]<=cut[node],left[node],right[node])
            node=np.where(done,node,child)
        else:raise ValueError('Nonterminating tree')
        total+=value[node]
    return expit(total)

def _velocity(observations,tail):
    group=observations[-6:] if tail else observations[:6]
    a,b=group[0],group[-1]
    dt=max(1,b['frame_idx']-a['frame_idx'])
    shift=np.asarray(b['bbox_xyxy'])-a['bbox_xyxy']
    dx,dy=(shift[:2]+shift[2:])/(2*dt)
    return np.array([dx,dy,dx,dy])

def refine(tracks,*,max_link_gap=12,fill_gap=7):
    """Link compatible starts and ends, then fill brief gaps unless another track occupies them."""
    tracks=[t for t in tracks if t['observations']]
    n=len(tracks)
    if not n:return [],dict(links=0,insertions=0)
    events=[t['observations'] for t in tracks]
    starts=np.array([o[0]['frame_idx'] for o in events])
    ends=np.array([o[-1]['frame_idx'] for o in events])
    if np.any(starts>ends):raise ValueError('Invalid tracklet')
    begin=np.asarray([o[0]['bbox_xyxy'] for o in events])
    final=np.asarray([o[-1]['bbox_xyxy'] for o in events])
    matrix=np.zeros((n,2*n))
    dt=starts[None,:]-ends[:,None]
    for i,j in zip(*np.where((dt>0)&(dt<=max_link_gap))):
        gap=dt[i,j]
        # Compare both endpoints at the midpoint, with linear motion damped across gaps.
        t=min(4.,gap/2.)
        forecast=final[i]+_velocity(events[i],True)*t
        back=begin[j]-_velocity(events[j],False)*t
        align=float(iou([forecast],[back])[0,0])
        static=float(iou([final[i]],[begin[j]])[0,0])
        sim=max(align,.78*static)-.014*gap
        if sim>.27:matrix[i,j]=sim-.27
    row,col=linear_sum_assignment(-matrix)
    nxt={int(i):int(j) for i,j in zip(row,col) if j<n and matrix[i,j]>0}
    incoming=set(nxt.values())
    occupied=defaultdict(list)
    for obs in events:
        for o in obs:occupied[o['frame_idx']].append(o['bbox_xyxy'])
    kept=[]
    inserted=0
    for i,track in enumerate(tracks):
        if i in incoming:continue
        obs=list(events[i]);last=i
        while last in nxt:
            last=nxt[last]
            obs.extend(events[last])
        result=[obs[0]]
        for u,v in zip(obs,obs[1:]):
            gap=v['frame_idx']-u['frame_idx']
            if gap<1:raise ValueError('Non-increasing frame indices')
            a,b=np.asarray(u['bbox_xyxy']),np.asarray(v['bbox_xyxy'])
            sizes=np.minimum((a[2:]-a[:2]),(b[2:]-b[:2]))
            speed=np.max(np.abs(a[:2]+a[2:]-b[:2]-b[2:])/(2*gap*np.maximum(1,sizes)))
            if 1<gap<=fill_gap+1 and speed<.45:
                for j in range(1,gap):
                    f=u['frame_idx']+j
                    box=np.round(a+(b-a)*j/gap,2).tolist()
                    if occupied[f] and iou([box],occupied[f]).max()>=.55:continue
                    occupied[f].append(box)
                    result.append(dict(frame_idx=f,source_frame=u['source_frame']+j,bbox_xyxy=box,
                        conf=round(min(u['conf'],v['conf']),4),interpolated=True))
                    inserted+=1
            result.append(v)
        kept.append(dict(local_track_id=track['local_track_id'],observations=result))
    assert len(kept)==n-len(nxt)
    return kept,dict(links=len(nxt),insertions=inserted)
