"""Optional alignment for new, synchronized overlapping videos with no camera file.
Only observed, simultaneous trajectory coordinates and appearance similarities are used.
The compared pair cannot supply coordinates to its own transform.
"""
from context101 import bridge
from predict101 import overlap_hint,auto_no_calibration,make_route
import numpy as np
import cv2
def footprints(items):
    tracks=[]
    for record in items.values():
        rows=[(r['source_frame'],*r['bbox_xyxy']) for r in record['observations'] if not r.get('interpolated')]
        buf=np.asarray(rows,dtype=float).reshape(-1,5)
        frame,l,t,r,b=buf.T;h=b-t
        keep=(l>2.)&(r<1918.)&(t>2.)&(b<1078.)&(h>=37)&(r-l>=10)
        # A middle slice is less sensitive than the bottom of the projected box to camera tilt.
        arr=np.c_[frame,(l+r)/3840.,(.39*t+.61*b)/1920.,h/1920.][keep]
        if len(arr)>4:
            x=arr[:,1:3].copy()
            for i in [1,2]:
                arr[i:-i,1:3]+=.12*(x[2*i:]+x[:-2*i]-2*x[i:-i])
        tracks.append(arr)
    return tracks
def simultaneous(left,right):
    co={}
    for i,a in enumerate(left):
        if not len(a):continue
        for j,b in enumerate(right):
            if not len(b) or a[0,0]>b[-1,0] or a[-1,0]<b[0,0]:continue
            common,ix,iy=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
            if len(common)>=6:co[i,j]=(a[ix],b[iy],len(a),len(b))
    return co
def project(pts,H):
    raw=pts@H[:,:2].T+H[:,2]
    raw[np.abs(raw[:,-1])<1.e-8,-1]=1.e-8
    return raw[:,:2]/raw[:,2:]
def fit(source,excluded,loosen=False):
    key=[k for k in source if k[0]!=excluded[0] and k[1]!=excluded[1]]
    if len(key)<4:return None
    x,y=np.vstack([source[k][0] for k in key]),np.vstack([source[k][1] for k in key])
    if len(x)<18 or np.min(np.ptp(x,axis=0))<.024 or np.min(np.ptp(y,axis=0))<.024:return None
    cv2.setRNGSeed(101)
    H,mask=cv2.findHomography(x,y,cv2.RANSAC,.024,maxIters=550,confidence=.988)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H)>1.e4:return None
    inv=np.linalg.inv(H)
    e=np.maximum(np.linalg.norm(project(x,H)-y,axis=1),np.linalg.norm(project(y,inv)-x,axis=1))
    good=e<.031
    count=np.array([good[j:j+9].sum() for j in range(0,len(good),9)])
    support=int((count>=5).sum())
    if support<3 or good.mean()<.42 or min(np.linalg.svd(np.cov(q[good].T),compute_uv=False)[-1] for q in (x,y))<.00008:return None
    quality=min(1.,support/5.)*min(1.,good.mean()/.75)
    return H,inv,quality
def align(z,items,base):
    ss=simultaneous(*[footprints(q) for q in items])
    a=np.zeros_like(base);b=np.zeros_like(base)
    for edge,(x,y,n1,n2) in ss.items():
        ct=len(x)
        ov=ct/max(1,min(n1,n2))
        weight=min(1.,ct/20.)
        a[edge]=weight*(.2+.42*ov+.38*np.sqrt(ct**2/(n1*n2)))
    weights=base+.115*a
    source={}
    if weights.size:
        ranks=weights.argmax(1);back=weights.argmax(0)
        for (i,j),(x,y,n1,n2) in ss.items():
            if len(x)<10 or z['raw'][i,j]<.54 or ranks[i]!=j or back[j]!=i:continue
            ix=np.round(np.linspace(0,len(x)-1,9)).astype(int)
            source[i,j]=(x[ix,1:3],y[ix,1:3])
    support=0;cache={}
    who={i for i,j in source};whom={j for i,j in source}
    for (i,j),(x,y,n1,n2) in ss.items():
        excl=(i if i in who else -1,j if j in whom else -1)
        if excl not in cache:cache[excl]=fit(source,excl)
        model=cache[excl]
        if model is None:continue
        H,inv,quality=model
        err1=np.linalg.norm(project(x[:,1:3],H)-y[:,1:3],axis=1)/(.014+.17*y[:,3])
        err2=np.linalg.norm(project(y[:,1:3],inv)-x[:,1:3],axis=1)/(.014+.17*x[:,3])
        d=np.maximum(err1,err2)
        score=1./(1.+d*d)
        support+=1
        b[i,j]=(.52*np.mean(score)+.48*np.median(score))*min(1.,len(x)/18.)*quality
    return a,b,dict(coobserved=len(ss),anchors_for_map=len(source),scored=support,
        high_support=int((b>=.28).sum()),eligible=int((a>=.55).sum()))
def infer(z,items,config):
    visual=make_route(z,'unseen',dict(method='visual',dino=.4))
    auto,hint=auto_no_calibration(z,visual,config)
    detail=dict(**hint,coobserved=0,anchors_for_map=0,scored=0,high_support=0,eligible=0)
    timing=1./(1.+(np.maximum(z['gap'],0)/2.)**2)
    if not hint['enabled']:return dict(auto=auto,timed=auto,selfmap=auto,selfmap_light=auto,strict_time=auto),detail
    same,map_,aux=align(z,items,visual);detail.update(aux)
    def compose(tm,overlap,position):
        return bridge(visual+tm*timing+overlap*same+position*map_,z,config['bridge'])
    return dict(auto=auto,timed=compose(.10,.085,0.),selfmap=compose(.10,.085,.30),
                selfmap_light=compose(.065,.00,.24),strict_time=compose(.14,.15,0.)),detail
