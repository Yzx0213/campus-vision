"""Secondary single-camera experiment. All features come from detector output only.
Training targets are used solely by learn_temporal101 on sequence_2 development spans.
"""
from common101 import *
from src.tracking.offline_refine import iou,score_features,temporal_features
from src.tracking.continuous import records,motion_chains
from scipy.optimize import linear_sum_assignment
TROOT=CACHE/'temporal'
TMODEL=D/'design/temporal_model.json'
TCFG=D/'design/temporal_choice.json'
TSEAL=R/'temporal_seal.json'
def detpath(s,c):
    if s in SLICES:return CACHE/f'det/{s}_{c}.npz'
    if s in ('val','test','fresh'):return PRE/f'experiments/b7/pred/{s}/m_960_65_{c}.npz'
    return B8/f'detections/{s}_{c}.npz'
def getdet(s,c):
    with np.load(detpath(s,c),allow_pickle=False) as f:
        a=f['boxes'];assert f['ids'].tolist()==sample(s,c)
    return a[(a[:,5]>=.05)&((a[:,3]-a[:,1])>=2)&((a[:,4]-a[:,2])>=2)].copy()
def adjacent(a,n):
    """Compute exclusive consecutive-frame neighbors and local competition."""
    bounds=np.searchsorted(a[:,0],range(n+1))
    ix=np.arange(len(a));prev=ix.copy();nxt=ix.copy()
    boxes=a[:,1:5];v=a[:,5];tip=np.clip(v**.55,0.,1.)
    votes=np.zeros((len(a),9),np.float32)
    for i in range(n):
        l,m=bounds[i:i+2]
        if m==l:continue
        x=boxes[l:m]
        local=iou(x,x);np.fill_diagonal(local,0.)
        stronger=v[None,l:m]>=v[l:m,None]
        votes[l:m,:3]=np.c_[np.max(local*stronger,axis=1),np.sum(local**2*stronger,axis=1),np.sum(local**2,axis=1)]
        if i==n-1:break
        e=bounds[i+2]
        if e==m:continue
        raw=iou(x,boxes[m:e]); sim=raw*(.62+.55*(tip[l:m,None]+tip[None,m:e]))
        r,c=linear_sum_assignment(-np.maximum(0.,sim-.19))
        ok=sim[r,c]>.19
        u,w=r[ok]+l,c[ok]+m
        prev[w]=u;nxt[u]=w
        valid=raw[r[ok],c[ok]]
        votes[u,3]=valid;votes[w,4]=valid
        votes[l:m,5]=np.max(sim,axis=1);votes[m:e,6]=np.max(sim,axis=0)
        sim[r[ok],c[ok]]=0.
        votes[l:m,7]=np.max(sim,axis=1);votes[m:e,8]=np.max(sim,axis=0)
    return prev,nxt,votes
def encode(a,n,c):
    if not len(a):raise ValueError('No detections to encode')
    base,_=temporal_features(a,n,c)
    # No camera IDs in the additional calibration model.
    base=np.delete(base,[8,9,10,11],axis=1)
    prev,nxt,links=adjacent(a,n)
    ix=np.arange(len(a));l=ix.copy();r=ix.copy()
    b=a[:,1:5];sz=np.maximum(1,b[:,2:]-b[:,:2]);center=.5*(b[:,:2]+b[:,2:])
    values=np.c_[a[:,5],links[:,:5],(links[:,3:5]>.62).mean(axis=1)]
    total=values.copy();weights=np.ones(len(a));peak=a[:,5].copy()
    out=[base,links]
    for hop in range(1,15):
        l=prev[l];r=nxt[r]
        duration=a[r,0]-a[l,0]
        for idx in (l,r):
            live=np.abs(a[:,0]-a[idx,0])==hop
            total+=values[idx]*live[:,None]
            weights+=live
            peak=np.maximum(peak,a[idx,5])
        if hop not in (2,6,14):continue
        ahead=(center[r]-center)/sz
        behind=(center-center[l])/sz
        ra=np.maximum(1.,a[r,0]-a[:,0]);la=np.maximum(1.,a[:,0]-a[l,0])
        drift=np.linalg.norm(ahead+behind,axis=1)/np.maximum(1,duration)
        err=np.linalg.norm(ahead/ra[:,None]-behind/la[:,None],axis=1)
        shape=np.abs(np.log(sz[r]/sz[l])).sum(axis=1)
        out.append(np.c_[duration,np.minimum(ra,la),peak,total/weights[:,None],drift,err,shape].astype('float32'))
    return np.concatenate(out,axis=1).astype('float32')
def feature(s,c):
    f=TROOT/f'features/{s}_{c}.npz';key=sha(detpath(s,c))+sha(Path(__file__))
    if f.exists():
        with np.load(f,allow_pickle=False) as h:
            if str(h['key'])==key:return h['x']
    x=encode(getdet(s,c),len(sample(s,c)),c)
    npz(f,key=key,x=x);return x
def confidence(a,n,c,model=None,x=None):
    if not len(a):return np.zeros(0)
    if x is None:x=encode(a,n,c)
    return score_features(x,model or load(TMODEL)['model'])
def votes(s,c):
    f=TROOT/f'votes/{s}_{c}.npz'
    key=sha(detpath(s,c))+sha(TMODEL)+sha(Path(__file__))
    if f.exists():
        with np.load(f,allow_pickle=False) as h:
            if str(h['key'])==key:return h['p']
    a=getdet(s,c);p=confidence(a,len(sample(s,c)),c,x=feature(s,c) if len(a) else None)
    npz(f,p=p,key=key);return p
def temporal_path(s,c):
    return TROOT/f'predictions/{s}_{c}.json'
