"""Track-conditioned box adjustment. Numeric trees only. Feature computation sees no identity labels."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.special import expit
from scipy.ndimage import uniform_filter1d,maximum_filter1d,minimum_filter1d
from .offline_refine import iou
from .bidirectional import frame_index
from .continuous import _smooth

def context(tracks,c,det,reverse):
    raw=frame_index(tracks)
    back=frame_index(reverse)
    bounds=np.searchsorted(det[:,0],np.arange(2+int(max(det[:,0],default=0))))
    if not tracks:return np.empty((0,0))
    off=np.cumsum([0]+[len(t['observations']) for t in tracks])
    cur=off[:-1].copy()
    local=np.zeros((off[-1],10))
    for f,events in sorted(raw.items()):
        ii=[j for j,o in events];a=np.array([o['bbox_xyxy'] for k,o in events])
        conf=np.array([o['conf'] for k,o in events])
        cross=iou(a,a)
        np.fill_diagonal(cross,0.)
        values=[cross.max(axis=1),(cross>.22).sum(axis=1),np.max(cross*conf[None,:],axis=1),
            np.max(cross*(conf[None,:]>conf[:,None]),axis=1)]
        for side in (back.get(f,[]),None):
            if side is None:
                sub=det[bounds[f]:bounds[f+1]] if f+1<len(bounds) else det[:0]
                boxes=sub[:,1:5];pr=sub[:,5]
            else:
                boxes=[o['bbox_xyxy'] for _,o in side];pr=np.array([o['conf'] for _,o in side])
            if not len(pr):values.extend([np.zeros(len(ii))]*3);continue
            sim=iou(a,boxes)
            j=sim.argmax(axis=1);top=sim[np.arange(len(ii)),j];sim[np.arange(len(ii)),j]=0.
            values.extend([top,pr[j]*top,sim.max(axis=1)])
        local[cur[ii]]=np.column_stack(values)
        cur[ii]+=1
    parts=[]
    for i,t in enumerate(tracks):
        obs=t['observations'];n=len(obs)
        z=np.array([[o['frame_idx'],*o['bbox_xyxy'],o['conf']] for o in obs],float)
        l=local[off[i]:off[i+1]]
        b=z[:,1:5];pr=z[:,5];wh=np.maximum(2.,b[:,2:]-b[:,:2])
        pos=(b[:,:2]+b[:,2:])*.5
        dt=np.maximum(1,np.gradient(z[:,0])) if n>1 else np.ones(1)
        vel=np.gradient(pos,axis=0)/wh/dt[:,None] if n>1 else np.zeros((n,2))
        shape=np.gradient(wh,axis=0)/wh if n>1 else np.zeros((n,2))
        length=np.arange(n)
        arr=[b/[1920,1080,1920,1080],wh,wh[:,1]/wh[:,0],pr,l,vel,shape,
            abs(vel).sum(axis=1),dt,np.minimum(length,length[::-1]),np.maximum(length,length[::-1]),
            np.full(n,n),np.full(n,n/(z[-1,0]-z[0,0]+1)),np.full(n,np.mean(pr)),np.full(n,np.std(pr)),
            np.full(n,np.mean(l[:,4]>.55)),np.full(n,np.mean(l[:,0]>.40)),np.full(n,np.mean(l[:,7])),
            np.array([o.get('interpolated',False) for o in obs])]
        arr.extend(np.full(n,c==cam) for cam in (12,15,23,24))
        for r in (5,17):
            arr.extend([uniform_filter1d(pr,r,mode='nearest'),maximum_filter1d(pr,r),minimum_filter1d(pr,r),
                     uniform_filter1d(l[:,[0,4,7,8]],r,axis=0,mode='nearest'),uniform_filter1d(vel,r,axis=0,mode='nearest')])
        ref=_smooth(z,radius=8,strength=1.)
        arr.append((ref-b)/np.tile(wh,2))
        parts.append(np.column_stack(arr))
    x=np.concatenate(parts).astype(np.float32)
    if not np.isfinite(x).all():raise ValueError('Invalid features')
    return x

def run_model(x,model):
    if x.shape[1]!=model['features']:raise ValueError('Feature mismatch')
    total=np.full(len(x),model['bias'],float)
    rr=np.arange(len(x))
    for tree in model['trees']:
        value,attr,threshold,left,right,leaf=np.array(tree).T
        node=np.zeros(len(x),int)
        attr=attr.astype(int);leaf=leaf.astype(bool)
        for _ in range(len(tree)):
            work=~leaf[node]
            if not work.any():break
            idx=rr[work];j=node[work]
            node[work]=np.where(x[idx,attr[j]]<=threshold[j],left[j],right[j])
        total+=value[node]
    return total

def estimate(x,model):
    if not len(x):return np.empty((0,5))
    return np.column_stack([expit(run_model(x,model['prob'])),*[run_model(x,m) for m in model['offsets']]])

def adjust(tracks,quality,*,beta=.5,trim=.30,min_score=.4,min_frames=7):
    """Drop unsupported tails, with no global suppression of an occluded track interior."""
    cur=0;out=[]
    for t in tracks:
        obs=t['observations'];p=quality[cur:cur+len(obs)];cur+=len(obs)
        if not len(obs):continue
        local=uniform_filter1d(p[:,0],min(5,len(obs)),mode='nearest')
        good=np.flatnonzero(local>=trim)
        if not len(good):continue
        begin,end=int(good[0]),int(good[-1])+1
        if end-begin<min_frames or np.mean(p[begin:end,0])<min_score:continue
        b=np.array([o['bbox_xyxy'] for o in obs])
        delta=np.clip(uniform_filter1d(p[:,1:],5,axis=0,mode='nearest'),-.23,.23)
        b+=beta*delta*np.tile(b[:,2:]-b[:,:2],2)
        b[:,:2]=np.clip(b[:,:2],0,[1919,1079])
        b[:,2:]=np.clip(b[:,2:],b[:,:2]+1,[1920,1080])
        bb=b.round(2).tolist()
        frames=[dict(obs[k],bbox_xyxy=bb[k],support=round(float(p[k,0]),4)) for k in range(begin,end)]
        out.append(dict(local_track_id=len(out)+1,observations=frames))
    if cur!=len(quality):raise ValueError('Invalid observation count')
    return out