"""Unlabeled time-normalized window proposal and collision-safe late fusion. Pure NumPy."""
import numpy as np
def crowd_map(tracks):
    by_frame={};out={k:{} for k in tracks}
    for k,tr in tracks.items():
        for o in tr['observations']:
            if o.get('interpolated'):continue
            by_frame.setdefault(o['source_frame'],[]).append((k,o['bbox_xyxy']))
    for f,obs in by_frame.items():
        if len(obs)<2:continue
        a=np.array([x[1] for x in obs],float)
        # Central body overlap suppresses ambiguous silhouettes in crowds.
        w=a[:,2]-a[:,0]
        a[:,0]+=.14*w;a[:,2]-=.14*w
        delta=np.minimum(a[:,None,2:],a[None,:,2:])-np.maximum(a[:,None,:2],a[None,:,:2])
        inter=np.prod(np.maximum(0,delta),axis=2);np.fill_diagonal(inter,0)
        occ=inter.max(axis=1)/np.maximum(1.,np.prod(a[:,2:]-a[:,:2],axis=1))
        for i,(k,_) in enumerate(obs):out[k][int(f)]=float(occ[i])
    return out
def propose_windows(observations,fps,wh,limit=3,overlap=None):
    if not np.isfinite(fps) or fps<=0 or min(wh)<=0:raise ValueError('positive frame rate and dimensions required')
    if limit<=0:return []
    occ={} if overlap is None else overlap
    width,height=wh
    src=[o for o in observations if not o.get('interpolated',False)]
    minimum=int(np.ceil(2.4*fps-1.e-7));span=int(round(3.*fps))
    if len(src)<max(4,minimum):return []
    f=np.array([o['source_frame'] for o in src],int)
    if (np.diff(f)<=0).any():raise ValueError('expected strictly increasing frame indices')
    b=np.array([o['bbox_xyxy'] for o in src],float)
    if not np.isfinite(b).all():return []
    good=(b[:,0]>=0)&(b[:,1]>=0)&(b[:,2]<=width)&(b[:,3]<=height)
    good&=((b[:,2:]-b[:,:2])>1.).all(axis=1)
    src=[o for ok,o in zip(good,src) if ok];f=f[good];b=b[good]
    if len(src)<minimum:return []
    edges=((b[:,0]>width*.002)&(b[:,1]>height*.002)&(b[:,2]<width*.998)&(b[:,3]<height*.998))
    h=b[:,3]-b[:,1];w=b[:,2]-b[:,0];xy=np.c_[(b[:,0]+b[:,2])/2,b[:,3]]
    conf=np.array([o.get('conf',.5) for o in src],float)
    isolation=np.array([1.-np.clip(occ.get(int(i),0)*2,0,1) for i in f])
    hints=[]
    for i,j in enumerate(np.searchsorted(f,f+span)):
        if j-i<minimum:continue
        if edges[i:j].mean()<.80 or np.diff(f[i:j]).max()>max(2,int(round(.2*fps))):continue
        # Keep the same minimum effective pixel detail across supported frame shapes.
        medh=float(np.median(h[i:j]))
        if medh<max(56,80.*min(1.,height/1080)) or np.median(w[i:j])<max(16,24.*min(1.,width/1920)):continue
        start=np.median(xy[i:i+3],axis=0);end=np.median(xy[j-3:j],axis=0)
        movement=np.linalg.norm(end-start)/medh
        if movement<.25:continue
        vel=np.diff(xy[i:j],axis=0)/medh
        jitter=np.abs(np.diff(vel,axis=0)).mean()
        change=np.mean(np.abs(np.diff(np.log(h[i:j]))))
        score=(.22*min(1,(j-i)/span)+.28*isolation[i:j].mean()+.12*edges[i:j].mean()+
               .12*min(1,medh/200.)+.10*min(1,movement/1.2)+.10*conf[i:j].mean()+
               .06*np.exp(-6*(jitter+change)))
        hints.append((round(float(score),7),j-i,-i,j))
    chosen=[]
    for value,n,ni,j in sorted(hints,reverse=True):
        i=-ni
        if any(not (j<=x or i>=y) for x,y in chosen):continue
        chosen.append((i,j))
        if len(chosen)==limit:break
    return [src[i:j] for i,j in chosen]
def mask_quality(sil,frames,stats):
    """One scalar from actual mask observations. No label or candidate score."""
    n=len(sil)
    if n<24 or np.max(np.diff(frames))>2:return 0.,[0.]*8
    masks=sil>127
    area=masks.mean(axis=(1,2))
    continuity=np.mean(np.abs(np.diff(area)))/max(.02,np.mean(area))
    step=np.mean(masks[1:]!=masks[:-1],axis=(1,2))
    jump=np.mean(np.clip((step-.16)/.18,0,1))
    torso=masks[:,13:38].sum(axis=2)
    low=masks[:,43:60].sum(axis=2)
    # Neither a fixed pose nor a distractor-rich full-frame mask should dominate.
    legok=np.mean((low>1)&(low<31))
    bodyok=np.mean((torso>4)&(torso<39))
    align,certainty,height,isolation,sharpness=np.asarray(stats,float).mean(axis=0)
    row=[n/30,float(np.clip((align-.48)/.32,0,1)),float(np.clip((certainty-.25)/.65,0,1)),
       float(np.clip(height/165.,0,1)),float(isolation),float(legok*bodyok),
       float(np.exp(-3*continuity-3*jump)),float(sharpness)]
    out=float(np.dot(row,[.17,.14,.1,.09,.18,.10,.16,.06]))
    return max(0.,min(1.,out)),row
def fuse(base,gait,quality,scale_base,scale_gait,weight=.30,k=5):
    b,g,q=[np.asarray(v,dtype=float) for v in (base,gait,quality)]
    if b.ndim!=1 or g.shape!=b.shape or q.shape!=b.shape:raise ValueError('shape')
    if not np.isfinite(b).all():raise ValueError('nonfinite base')
    r=np.argsort(-b,kind='stable')
    if len(r)<2 or k<2 or any(x is None or not np.isfinite(x) or x<1.e-7 for x in (scale_base,scale_gait,weight)):return r
    ok=np.isfinite(g)&np.isfinite(q)&(q>0)
    if not ok[r[0]]:return r
    pos=np.flatnonzero(ok[r[:k]])
    if len(pos)<2:return r
    idx=r[pos]
    adj=np.clip((g[idx]-np.median(g[idx]))/scale_gait,-2,2)*np.clip(q[idx],0.,1.)
    fused=(b[idx]-np.max(b[idx]))/scale_base+weight*adj
    r[pos]=idx[np.argsort(-fused,kind='stable')]
    return r
