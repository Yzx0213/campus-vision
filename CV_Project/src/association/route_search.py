"""Offline two-view retrieval for the calibrated SCOUT cameras at 10 Hz.
All similarities are computed on the full gallery. This module never reads identity labels.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from src.reid.temporal_retrieval import time_scores

def _table(track):
    rows=[]
    for o in track.observations:
        l,t,r,b=o.bbox_xyxy
        rows.append([o.source_frame,(l+r)/3840.,b/1080.,max(b-t,1)/1080.])
    a=np.array(rows,float)
    if not rows or not np.isfinite(a).all() or (np.diff(a[:,0])<=0).any():
        raise ValueError('Track needs unique, ascending frames and finite boxes')
    return a

def _end(a,tail):
    v=a[-18:] if tail else a[:18]
    dt=(v[:,0]-v[:,0].mean())/10
    vel=dt@v[:,1:3]/max(.5,np.dot(dt,dt))
    return np.r_[a[-1 if tail else 0,:3],vel]

def _corridor(first,second,portal):
    # Predict travel time from the last/first visible positions. A missed endpoint
    # increases both travel time and uncertainty. Reverse motion weakens support.
    a0,a1=[np.array([_end(t,tail) for t in first]).reshape(-1,1,5) for tail in (False,True)]
    b0,b1=[np.array([_end(t,tail) for t in second]).reshape(1,-1,5) for tail in (False,True)]
    forward=(b0[:,:,0]-a1[:,:,0])>=(a0[:,:,0]-b1[:,:,0])
    a=np.where(forward[:,:,None],a1,a0)
    b=np.where(forward[:,:,None],b0,b1)
    gap=np.where(forward,b[:,:,0]-a[:,:,0],a[:,:,0]-b[:,:,0])/10.
    ref=np.where(forward[:,:,None],portal['out12']['median'],portal['out15']['median'])
    sec,x0,y0,u0,v0=ref.transpose(2,0,1)
    x,y,vy=a[:,:,1],a[:,:,2],a[:,:,4]
    u,v,vu=b[:,:,1],b[:,:,2],b[:,:,3]
    lost_a=np.clip((y-y0)/.0125,0,8)
    lost_b=np.clip((u0-u)/.026,0,8)
    extra=lost_a+lost_b
    expected=sec+.78*extra
    delta=(gap-expected)/(1.85+.32*extra)
    spatial=((x-x0)/(.048+.003*lost_a))**2+((v-v0)/(.031+.002*lost_b))**2
    depth=(np.maximum(0,y-y0)/.115)**2+(np.maximum(0,u0-u)/.21)**2
    sign=np.where(forward,-1,1)
    bad_motion=np.maximum(0,-sign*vy/.012)+np.maximum(0,-sign*vu/.025)
    direction=np.clip(sign*vy/.011,-1,1)+np.clip(sign*vu/.023,-1,1)
    loss=.62*np.log1p(delta**2)+.44*np.log1p(spatial)+.46*np.log1p(depth)
    loss+=.29*np.minimum(4,bad_motion)-.14*direction+np.maximum(0,1-gap)
    quality=np.exp(-np.maximum(loss,0))
    return quality, np.where(gap>=0,1,0)

def _project(points,H):
    hom=np.c_[points,np.ones(len(points))]@H.T
    ok=np.abs(hom[:,2])>1.e-7
    return hom[:,:2]/np.where(ok,hom[:,2],1.e-7)[:,None]

def _plaza(first,second,prior):
    # Robust ground-plane alignment. Normalize by observed person height to
    # represent localization error at different depths in each view.
    H=np.asarray(prior['forward'],float);R=np.linalg.inv(H)
    proj_a=[_project(t[:,1:3],H) for t in first]
    proj_b=[_project(t[:,1:3],R) for t in second]
    scores=np.zeros((len(first),len(second)));counts=np.zeros(scores.shape,int)
    for i,a in enumerate(first):
        for j,b in enumerate(second):
            if a[0,0]>b[-1,0] or b[0,0]>a[-1,0]:continue
            frames,ia,ib=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
            n=len(frames)
            if not n:continue
            ra=np.linalg.norm(proj_b[j][ib]-a[ia,1:3],axis=1)/(.008+.09*a[ia,3])
            rb=np.linalg.norm(proj_a[i][ia]-b[ib,1:3],axis=1)/(.008+.09*b[ib,3])
            dist=(ra+rb)*.5
            consistency=float(np.mean(1/(1+dist**2)))
            scores[i,j]=consistency*(.55+.45*min(1.,n/8))
            counts[i,j]=n
    return scores,counts

def _unit(a):
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=1,keepdims=True))

def _density(a):
    k=min(5,a.shape[1])
    return np.partition(a,-k,axis=1)[:,-k:].mean(axis=1,keepdims=True)

@dataclass
class Evidence:
    scene:str
    tracks:list
    raw:np.ndarray
    centered:np.ndarray
    timing:np.ndarray
    spatial:np.ndarray
    support:np.ndarray

    def score(self,*,weight=0.,time=0.,center=0.,local=0.,reciprocal=0.):
        sim=self.raw*(1.-center)+self.centered*center
        if not sim.size:return sim.copy()
        if local:sim=sim-local*(_density(sim)+_density(sim.T).T)
        sim=sim+time*self.timing+weight*self.spatial
        if reciprocal:
            sim=sim-reciprocal*(sim.max(axis=0,keepdims=True)+sim.max(axis=1,keepdims=True))
        if not np.isfinite(sim).all():raise ValueError('Invalid scores')
        return sim

def build(scene,tracks,embeddings,prior):
    keys={'corridor':['cam_12','cam_15'],'plaza':['cam_23','cam_24']}[scene]
    groups=[[t for t in tracks[k] if t.tracklet_key in embeddings] for k in keys]
    arrays=[[_table(t) for t in group] for group in groups]
    rows,cols=map(len,groups)
    if not rows or not cols:
        m=np.empty((rows,cols))
        return Evidence(scene,groups,m,m,m,m,m.astype(int))
    a,b=[_unit(np.stack([embeddings[t.tracklet_key] for t in g])) for g in groups]
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid embedding')
    raw=a@b.T
    centered=_unit(a-.65*a.mean(axis=0))@_unit(b-.65*b.mean(axis=0)).T
    intervals=[[[t[0,0]/10.,t[-1,0]/10.] for t in g] for g in arrays]
    timing=time_scores(*intervals,**prior['time'][scene])
    if scene=='corridor':spatial,n=_corridor(*arrays,prior['portal'])
    else:spatial,n=_plaza(*arrays,prior['plaza'])
    return Evidence(scene,groups,raw,centered,timing,spatial,n)

def links(e,score,*,min_affinity,min_margin,min_geometry,min_support):
    """One-to-one links only. Unknown identities remain separate."""
    if not score.size:return []
    def best(a):
        first=np.argmax(a,axis=1)
        margins=a.max(axis=1)-np.partition(a,-2,axis=1)[:,-2] if a.shape[1]>1 else np.ones(len(a))
        return first,margins
    p,dp=best(score);q,dq=best(score.T)
    decisions=[]
    for i,j in enumerate(p):
        if q[j]!=i:continue
        margin=min(dp[i],dq[j])
        ok=(margin>=min_margin and e.raw[i,j]>=min_affinity and e.spatial[i,j]>=min_geometry and e.support[i,j]>=min_support)
        decisions.append(dict(a=e.tracks[0][i].tracklet_key,b=e.tracks[1][j].tracklet_key,accept=bool(ok),
            appearance=round(float(e.raw[i,j]),6),route=round(float(e.spatial[i,j]),6),support=int(e.support[i,j]),
            margin=round(float(margin),6),score=round(float(score[i,j]),6)))
    return decisions