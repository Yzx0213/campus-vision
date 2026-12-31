"""Single-camera association with velocity, gap penalties and observation-aware offline box smoothing."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .offline_refine import iou

def _distance(p,q):
    # p,q matrices of xyxy boxes
    wp=np.maximum(2.,p[:,2:]-p[:,:2]); wq=np.maximum(2.,q[:,2:]-q[:,:2])
    dp=(p[:,:2]+p[:,2:])*.5
    dq=(q[:,:2]+q[:,2:])*.5
    scale=.5*(wp[:,None,:]+wq[None,:,:])
    drift=np.sqrt(np.square((dp[:,None,:]-dq[None,:,:])/scale).sum(2))
    delta=np.abs(np.log(wp[:,None,:]/wq[None,:,:])).sum(2)
    return drift,delta

def _evidence(history,frame):
    obs=history[-1]
    last=obs[1:5]
    dt=frame-int(obs[0])
    if len(history)==1:return last
    ref=history[max(0,len(history)-5)]
    speed=(last-ref[1:5])/max(1,obs[0]-ref[0])
    shift=(speed[:2]+speed[2:])*.5
    return last+np.tile(shift,2)*min(dt,9)*(.9 if dt<=4 else .8)

def motion_chains(a,n,*,birth=.55,high=.42,low=.17,lost=14,gate=.28):
    """A detection can belong to at most one active track. Assignment has explicit no-match columns."""
    keep=a[a[:,5]>=low]
    ind=np.searchsorted(keep[:,0],np.arange(n+1))
    chains=[];active=[]
    for i in range(n):
        raw=keep[ind[i]:ind[i+1]]
        active=[k for k in active if i-chains[k][-1][0]<=lost and (len(chains[k])>=3 or i-chains[k][-1][0]<=2)]
        if not len(raw):continue
        det=raw[:,1:5];pr=raw[:,5]
        used=set()
        if active:
            dt=np.array([i-chains[k][-1][0] for k in active])[:,None]
            obs=np.stack([chains[k][-1][1:5] for k in active])
            forecast=np.stack([_evidence(chains[k],i) for k in active])
            geom=iou(forecast,det)
            still=iou(obs,det)
            err,shape=_distance(forecast,det)
            kernel=np.exp(-.5*(err/(.32+.055*dt))**2-.86*shape)
            value=.55*geom+.30*kernel+.15*still+.16*(pr[None,:]-.5)
            maturity=np.array([min(5,len(chains[k])) for k in active])[:,None]
            value+=.04*(maturity-3)/2.
            value-=.035*np.minimum(6.,dt-1)+.006*np.maximum(0.,dt-7)
            value-=np.where((dt>1)&(pr[None,:]<high),.11,0.)
            allowed=(shape<1.2)&(err<.7+.08*dt)&((pr[None,:]>=high)|(dt<=3))&((geom>.05)|(still>.1))
            score=np.where(allowed,value-gate,-1.)
            row,col=linear_sum_assignment(np.concatenate((-score,np.zeros((len(active),len(active)))),axis=1))
            for r,j in zip(row,col):
                if j<len(raw) and score[r,j]>0:
                    chains[active[r]].append(raw[j]);used.add(j)
        for j in np.argsort(-pr):
            if pr[j]<birth:break
            if j in used:continue
            if used and iou(det[[j]],det[list(used)]).max()>.7:continue
            active.append(len(chains));chains.append([raw[j]])
            used.add(j)
    return [np.array(t) for t in chains if len(t)>=3]

def _smooth(a,radius=2,strength=.65):
    """Fit local lines to the four edges. Never smooth a point across a long interruption."""
    frames=a[:,0]
    vals=a[:,1:5]
    strength=float(strength)
    if len(a)<3 or not strength:return vals.copy()
    total=np.zeros((len(a),3))
    axes=np.zeros((len(a),2,4))
    for offset in range(-radius,radius+1):
        idx=np.arange(len(a))+offset
        exist=(idx>=0)&(idx<len(a))
        idx=np.clip(idx,0,len(a)-1)
        dt=frames[idx]-frames
        mass=exist*np.clip(a[idx,5],.08,1)*np.exp(-.5*(dt/(radius*.72))**2)
        total[:,0]+=mass;total[:,1]+=mass*dt;total[:,2]+=mass*dt**2
        axes[:,0,:]+=mass[:,None]*vals[idx]
        axes[:,1,:]+=(mass*dt)[:,None]*vals[idx]
    s0,s1,s2=total.T
    den=s0*s2-s1*s1
    out=vals.copy()
    valid=den>1.e-8
    forecast=(s2[:,None]*axes[:,0,:]-s1[:,None]*axes[:,1,:])[valid]/den[valid,None]
    out[valid]=(1-strength)*vals[valid]+strength*forecast
    return out

def records(chains,ids,*,minimum=5,quality=.0,strength=.55,span=3,fill=4,repair=0):
    from .offline_refine import refine
    result=[]
    for k,t in enumerate(chains):
        if len(t)<minimum or t[:,5].mean()<quality:continue
        boxes=_smooth(t,radius=span,strength=strength)
        boxes[:,:2]=np.clip(boxes[:,:2],[0,0],[1919,1079])
        boxes[:,2:]=np.clip(boxes[:,2:],boxes[:,:2]+1,[1920,1080])
        obs=[dict(frame_idx=int(row[0]),source_frame=ids[int(row[0])],bbox_xyxy=b,conf=round(float(row[5]),4)) for row,b in zip(t,boxes.round(2).tolist())]
        result.append(dict(local_track_id=k+1,observations=obs))
    if fill or repair:result,_=refine(result,max_link_gap=repair,fill_gap=fill)
    return result

def to_arrays(tracklets):
    return [np.array([[o['frame_idx'],*o['bbox_xyxy'],o['conf']] for o in t['observations']],float) for t in tracklets]
