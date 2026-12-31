"""Global, conservative B9-S policy. Preserve the B8 trajectories rather than switching trackers per camera."""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.ndimage import gaussian_filter1d,uniform_filter1d
from scipy.optimize import linear_sum_assignment
from .bidirectional import geometry,overlaps,merge

def _ends(tracks,aux):
    matched=overlaps(tracks,aux)
    evidence={}
    for k,t in enumerate(tracks):
        for tail in (0,1):
            rows=t['observations'][-10:] if tail else t['observations'][:10]
            keys=[matched.get((k,r['frame_idx'])) for r in rows]
            votes=Counter(a[0] for a in keys if a and a[2]>=.55)
            if votes:
                j,n=votes.most_common(1)[0]
                if n>=.60*len(rows):evidence[k,tail]=j
    return evidence

def endpoints(tracks,aux):
    # Compute both directions at each boundary. Missing slots include a dummy no-link option.
    count=len(tracks)
    hints=_ends(tracks,aux)
    g=[[geometry(t,bool(tail),width=15) for t in tracks] for tail in [0,1]]
    head=np.array([t['observations'][0]['frame_idx'] for t in tracks])
    tail=np.array([t['observations'][-1]['frame_idx'] for t in tracks])
    dt=head[None,:]-tail[:,None]
    mat=np.zeros((count,count))
    for i,j in np.argwhere((dt>0)&(dt<=52)):
        gap=dt[i,j]
        a,va,w=g[1][i];b,vb,h=g[0][j]
        s=(w+h)/2
        if np.linalg.norm((a-b)/s)>1.2+.16*gap:continue
        shape=np.linalg.norm(np.log(w/h))
        velocity=np.linalg.norm((vb-va)/s)
        if shape>.67 or velocity>.21:continue
        verified=(i,1) in hints and hints[i,1]==hints.get((j,0))
        delta=b-a
        drift=np.linalg.norm((delta-gap*(va+vb)*.5)/s)
        cost=min(drift,.1+.85*np.linalg.norm(delta/s)) if gap<=17 else drift
        if cost>1.0+.065*gap:continue
        confidence=np.exp(-.47*(cost/(.24+.039*gap))**2-1.32*shape-3.7*velocity-.011*gap)
        mat[i,j]=confidence+(.3 if verified else 0.)
    return mat

def constrained_links(mat,gate):
    n=len(mat)
    if not n or not gate:return []
    a=np.sort(np.c_[mat,np.zeros(n)],axis=1)[:,-2]
    b=np.sort(np.c_[mat.T,np.zeros(n)],axis=1)[:,-2]
    gain=mat-np.maximum(gate,.080+np.maximum(a[:,None],b[None,:]))
    i,j=linear_sum_assignment(-np.c_[gain,np.zeros((n,n))])
    return [(int(k),int(l),float(mat[k,l])) for k,l in zip(i,j) if l<n and gain[k,l]>0]

def refine_track(t,q,*,beta,sigma,expand,trim,keep):
    rows=t['observations']
    p=q[:,0];z=uniform_filter1d(p,size=min(7,len(rows)),mode='nearest')
    ok=np.flatnonzero(z>=trim)
    if not ok.size:return None
    first,last=int(ok[0]),int(ok[-1])+1
    if last-first<min(9,len(rows)) or p[first:last].mean()<keep:return None
    b=np.array([r['bbox_xyxy'] for r in rows],dtype=float)
    ts=np.array([r['frame_idx'] for r in rows])
    wh=np.maximum(2.,b[:,2:]-b[:,:2])
    # Use slowly varying residuals without moving high-confidence boundaries too far.
    if beta:
        drift=gaussian_filter1d(q[:,1:],2.7,axis=0,mode='nearest')
        b+=np.clip(drift,-.19,.19)*np.tile(wh,2)*beta
    if sigma:
        for part in np.split(np.arange(len(b)),np.where(np.diff(ts)>1)[0]+1):
            if len(part)<5:continue
            a=b[part];x=np.arange(len(part),dtype=float)
            wt=(.18+.82*p[part])**2
            def smooth(y):return gaussian_filter1d(y,sigma,axis=0,mode='constant',truncate=2.6)
            d=smooth(np.c_[wt,x*wt,x*x*wt,wt[:,None]*a,(x*wt)[:,None]*a])
            sw,sx,ss=d[:,:3].T
            line=(d[:,3:7]*(ss-sx*x)[:,None]+d[:,7:]*(sw*x-sx)[:,None])/np.maximum((sw*ss-sx**2)[:,None],1e-8)
            residual=np.clip(line-a,-.105*np.tile(wh[part],2),.105*np.tile(wh[part],2))
            b[part]+=(.92-.28*p[part,None])*residual
    if expand:
        size=np.tile(wh,2)*np.array([-1.,-1.,1.,1.])
        b+=expand*size*(1.22-.66*z[:,None])
    b[:,:2]=np.clip(b[:,:2],0,[1919.,1079.])
    b[:,2:]=np.clip(b[:,2:],b[:,:2]+1.,[1920.,1080.])
    bb=b.round(2).tolist()
    return dict(local_track_id=t['local_track_id'],observations=[
        dict(rows[i],bbox_xyxy=bb[i],support=round(float(p[i]),4)) for i in range(first,last)])
def stable(base,aux,quality,policy,cache=None):
    if not policy:return base
    if cache is None:cache={}
    key=tuple(policy[x] for x in ['beta','sigma','expand','trim','keep'])
    if key not in cache:
        conf=dict(zip(['beta','sigma','expand','trim','keep'],key))
        kept=[];n=0
        for t in base:
            ln=len(t['observations'])
            entry=refine_track(t,quality[n:n+ln],**conf)
            if entry:kept.append(entry)
            n+=ln
        assert n==len(quality)
        cache[key]=kept,endpoints(kept,aux)
    kept,sim=cache[key]
    edges=constrained_links(sim,policy['gate'])
    if edges:return merge(kept,edges,policy['fill'])[0]
    return kept
