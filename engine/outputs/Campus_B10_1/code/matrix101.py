"""Ground-truth-free bank construction. Train/dev, old replay and evaluation share the same functions."""
from common101 import *
import cv2
from types import SimpleNamespace
from functools import lru_cache
from src.association.route_search import build as old_build
from src.reid.temporal_retrieval import interval_gap
from rank10 import distances as gait_distance
from quality101 import fuse
def unit(x):
    return x/np.maximum(1.e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def density(x,k=4):
    k=min(k,x.shape[1])
    return np.partition(x,-k,axis=1)[:,-k:].mean(axis=1,keepdims=True)
def contrast(x,local=.24,reciprocal=.12):
    if not x.size:return x
    a=x-local*(density(x)+density(x.T).T)
    return a-reciprocal*(a.max(axis=0,keepdims=True)+a.max(axis=1,keepdims=True))
def track_object(k,row):
    obs=[SimpleNamespace(source_frame=o['source_frame'],bbox_xyxy=tuple(o['bbox_xyxy']),frame_idx=o['frame_idx']) for o in row['observations']]
    return SimpleNamespace(tracklet_key=k,observations=obs)
def times_for(s,c):
    return None if s not in SLICES else timestamp_cache()[timestamp_key(s,c)]
@lru_cache(maxsize=1)
def timestamp_cache():
    t=load(DS/'timestamps/timestamps_sequence_1.json')
    return {k:np.array([t[str(i)].get(k,np.nan) for i in range(len(t))],float) for k in t['0']}
def geometry_input(items,calib,clock):
    result=[];flat=[];counts=[]
    for k,t in items.items():
        a=[o for o in t['observations'] if not o.get('interpolated',False)]
        if not a:a=t['observations']
        counts.append(len(a))
        for o in a:flat.append([o['source_frame'],*o['bbox_xyxy']])
    if not flat:return []
    frames,b=np.split(np.array(flat,float),[1],axis=1)
    times=frames[:,0]/10.
    if clock is not None:
        ts=clock[frames[:,0].astype(int)]
        # SCOUT rows are already synchronized. A common frame has priority over clock jitter.
        if not np.all(np.isfinite(ts)):raise ValueError('missing device timestamps')
    if calib is not None:
        K,R,T,dist=[np.array(calib[k],float) for k in ('K','R','T','dist')]
        h=np.maximum(1.,b[:,3]-b[:,1]);x=(b[:,0]+b[:,2])/2
        # The detector predicts projected body cuboids. Account for the outer base and perspective.
        foot=np.c_[x-.095*h*(x-K[0,2])/K[0,0],b[:,3]-.063*h]
        undist=cv2.undistortPoints(foot[:,None,:],K,dist).reshape(-1,2)
        rays=np.c_[undist,np.ones(len(b))]@R
        center=-R.T@T.ravel()
        dz=rays[:,2];valid=(dz<-.025)&(b[:,0]>1)&(b[:,2]<1919)&(b[:,3]<1079)
        xy=center[:2]+rays[:,:2]*((.16-center[2])/np.minimum(-.025,dz))[:,None]
        xy[~valid]=np.nan
    else:
        xy=np.full((len(b),2),np.nan);h=b[:,3]-b[:,1]
    arr=np.c_[frames,times,xy,h]
    return np.split(arr,np.cumsum(counts)[:-1])
def world_distance(left,right):
    scores=np.zeros((len(left),len(right)));counts=np.zeros(scores.shape,int)
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            if a[0,0]>b[-1,0] or b[0,0]>a[-1,0]:continue
            _,ia,ib=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
            v=a[ia];w=b[ib];h=np.minimum(v[:,4],w[:,4])
            valid=np.isfinite(v[:,2:4]).all(1)&np.isfinite(w[:,2:4]).all(1)&(h>=38)
            v,w,h=v[valid],w[valid],h[valid]
            if not len(h):continue
            dist=np.linalg.norm(v[:,2:4]-w[:,2:4],axis=1)
            scale=.58+np.minimum(2.4,64./np.maximum(h,1))
            agreement=1/(1+(dist/scale)**2)
            scores[i,j]=(.54*agreement.mean()+.46*np.median(agreement))*min(1.,.42+len(v)/15)
            counts[i,j]=len(v)
    return scores,counts
def virtual_time(items):
    return [[t['observations'][0]['source_frame']/10.,t['observations'][-1]['source_frame']/10.] for t in items.values()]
def generic_score(a,b,method='overlap'):
    gap=interval_gap(virtual_time(a),virtual_time(b))
    if method=='transit':return 1./(1.+((gap-5.)/4.)**2),gap
    if method=='unspecified':return np.zeros_like(gap),gap
    return 1./(1.+(np.maximum(gap,0)/2.0)**2),gap
def image_scores(items,appearance,visual):
    sizes=tuple(len(r) for r in items)
    if not all(sizes):
        empty=np.zeros(sizes);return dict(raw=empty,os=empty,dino=empty,palette=empty,dino_raw=empty)
    a,b=[np.array([v[k] for k in t],float) for t,v in zip(items,appearance)]
    def pair(x,y,center):
        if center:x=x-center*x.mean(axis=0,keepdims=True);y=y-center*y.mean(axis=0,keepdims=True)
        return unit(x)@unit(y).T
    raw=pair(a[:,:512],b[:,:512],0)
    os=pair(a[:,:512],b[:,:512],.68)
    palette=pair(a[:,2560:],b[:,2560:],.70)
    if visual is None:return dict(raw=raw,os=os,dino=os,palette=palette,dino_raw=raw)
    z=[np.stack([part.get(k,np.zeros((5,384))) for k in t]) for part,t in zip(visual,items)]
    valid=[np.linalg.norm(x[:,0],axis=1)>.1 for x in z]
    z1,z2=z
    ok=valid[0][:,None]&valid[1][None,:]
    combined=[]
    for amount in (0.,.85):
        out=np.zeros(sizes)
        for j,wt in enumerate([.35,.18,.22,.18,.07]):
            xx,yy=z1[:,j].copy(),z2[:,j].copy()
            if amount and min(valid[0].sum(),valid[1].sum())>1:
                xx-=amount*xx[valid[0]].mean(axis=0);yy-=amount*yy[valid[1]].mean(axis=0)
            out+=wt*pair(xx,yy,0)
        combined.append(np.where(ok,out,raw if not amount else os))
    return dict(raw=raw,os=os,dino=combined[1],palette=palette,dino_raw=combined[0])
def evidence(scene,cams,items,appearance,visual,calibs=None,clocks=None,mode='overlap'):
    keys=[list(t) for t in items]
    z=image_scores(items,appearance,visual)
    dt,gap=generic_score(*items,method=mode)
    z.update(time=dt,gap=gap,base=z['raw'],spatial=np.zeros_like(gap),support=np.zeros_like(gap,dtype=int))
    if scene in KNOWN:
        assert list(cams)==PAIR[scene]
        tr={f'cam_{c}':[track_object(k,row) for k,row in its.items()] for c,its in zip(cams,items)}
        embeddings={k:r[:512] for a in appearance for k,r in a.items()}
        evidence=old_build(scene,tr,embeddings,load(B8/'priors.json'))
        assert [list(q.tracklet_key for q in tracks) for tracks in evidence.tracks]==keys
        score=evidence.score(**load(B8/'route_lock.json')['choices'][scene]['config'])
        z.update(base=score,spatial=evidence.spatial,support=evidence.support,time=evidence.timing)
    if calibs is not None and all(x is not None for x in calibs):
        paths=[geometry_input(ts,cal,t) for ts,cal,t in zip(items,calibs,clocks or [None,None])]
        z['world'],z['count']=world_distance(*paths)
    else:
        z['world']=np.zeros_like(gap);z['count']=np.zeros_like(gap,dtype=int)
    if any(not np.isfinite(v).all() for v in z.values()):raise ValueError('nonfinite matrix')
    return z
def read_visual(s,c):
    p=CACHE/f'dino/{s}_{c}.npz'
    with np.load(p,allow_pickle=False) as r:
        assert str(r['code'])==sha(D/'code/appearance101.py') and str(r['tracks'])==sha(tracks_path(s,c))
        return dict(zip(r['keys'].tolist(),r['z']))
def load_gait(s,c,size=320):
    p=CACHE/f'gait{size}/{s}_{c}.npz'
    with np.load(p,allow_pickle=False) as r:
        assert str(r['code'])==sha(D/'code/gait101.py')
        return {x:r[x] for x in ('frames','z','tags','keys','q','features')}
def gait_vectors(keys,v,policy):
    groups={k:[] for k in keys}
    for i,k in enumerate(v['keys']):groups[k].append(i)
    keep=[];quality=[];features=[];refs=[]
    for j,k in enumerate(keys):
        inds=groups[k]
        if policy=='single':inds=[i for i in inds if v['tags'][i]=='initial'][:1]
        elif policy=='retry':inds=[i for i in inds if v['tags'][i] in ('initial','retry')][:1]
        elif policy=='auto':inds=[i for i in inds if v['tags'][i].startswith('auto')]
        elif policy not in ('best','multi'):raise ValueError(policy)
        if not inds:continue
        by_quality=sorted(inds,key=lambda i:-v['q'][i])
        independent=[]
        for i in by_quality:
            ff=set(int(k) for k in v['frames'][i] if k>=0)
            if all(len(ff&f)<.4*len(ff) for _,f in independent):independent.append((i,ff))
        top=by_quality[0]
        qual=float(v['q'][top])
        feat=v['z'][top]
        selected=[top]
        if policy=='multi' and len(independent)>1:
            ids=[x for x,_ in independent]
            choices=v['z'][ids]
            q=v['q'][ids]
            # Consistency uses no identity labels. Each temporal control is pooled with its own distances.
            normed=unit(choices.reshape(len(ids),len(feat),-1))
            agree=np.einsum('ivc,jvc->ijv',normed,normed).mean(axis=1)
            logits=8*q[:,None]+5*agree
            w=np.exp(logits-logits.max(axis=0,keepdims=True))
            w/=w.sum(axis=0,keepdims=True)
            feat=(choices*w[:,:,None,None]).sum(axis=0).astype(np.float32)
            # Keep quality identical across ordered and shuffled feature controls.
            qual=float(np.average(q,weights=np.exp(7*(q-q.max()))))
            selected=ids
        keep.append(j);quality.append(qual);features.append(feat);refs.append(selected)
    return np.array(keep,int),np.array(quality),np.array(features),refs
def gait_matrix(keys,vecs,policy='multi'):
    a,b=[gait_vectors(k,v,policy) for k,v in zip(keys,vecs)]
    nctrl=vecs[0]['z'].shape[1]
    result=np.full((nctrl,len(keys[0]),len(keys[1])),np.nan)
    weight=np.zeros(result.shape[1:])
    if len(a[0]) and len(b[0]):
        ii=np.ix_(a[0],b[0])
        weight[ii]=np.minimum(a[1][:,None],b[1][None,:])
        for j in range(nctrl):result[j][ii]=gait_distance(a[2][:,j],b[2][:,j])
    return result,weight
def build_inputs(s,scene,with_gait=None,with_visual=True):
    cams=PAIR[scene]
    items=[selected(s,c) for c in cams]
    app=[desc(s,c) for c in cams]
    vis=[read_visual(s,c) for c in cams] if with_visual else None
    z=evidence(scene,cams,items,app,vis,[calibrations(c) for c in cams],[times_for(s,c) for c in cams])
    keys=[list(t) for t in items]
    matrices={}
    for size in with_gait or []:
        vecs=[load_gait(s,c,size) for c in cams]
        for policy in ('single','retry','auto','best','multi'):
            matrices[size,policy]=gait_matrix(keys,vecs,policy)
    return keys,z,matrices
def family(scene):return 'transit' if scene=='corridor' else 'overlap'
def appearance_score(z,fraction,local=.28,reciprocal=.10):
    if fraction==0:return z['raw']
    os=.55*z['raw']+.45*z['os']
    dino=.5*z['dino_raw']+.5*z['dino']
    visual=os*(1-fraction)+fraction*(.93*dino+.07*z['palette'])
    return contrast(visual,local,reciprocal)
def make_route(z,scene,cfg):
    """Same candidate library for all methods. No thresholds inferred from a target ID."""
    if cfg['method']=='base':return z['base']
    if cfg['method']=='raw':return z['raw']
    v=appearance_score(z,cfg['dino'],cfg.get('local',.23),cfg.get('reciprocal',.10))
    if cfg['method']=='visual':return v
    space=cfg['space'];tm=cfg['tm']
    if scene=='corridor':
        geo=z['spatial']
        timing=z['time'];gap=z['gap']
        impossible=np.clip(-gap/1.5,0,1)
        return v+space*geo+tm*timing-cfg.get('overlap_penalty',.08)*impossible
    else:
        alpha=cfg.get('world',.60) if scene=='plaza' else 1.
        sim=alpha*z['world']+(1-alpha)*z['spatial']
        return v+space*sim+tm*z['time']
