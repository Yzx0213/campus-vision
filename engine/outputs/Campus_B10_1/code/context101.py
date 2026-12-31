"""Camera-independent spatial competition and soft evidence from nearby fragments.
Never changes within-camera IDs or the set of gallery tracks. No annotation access.
"""
from matrix101 import *
def edges(items):
    outputs=[]
    for tr in items.values():
        obs=[o for o in tr['observations'] if not o.get('interpolated')]
        if not obs:obs=tr['observations']
        f=np.array([o['source_frame'] for o in obs])/10.
        l,t,r,b=np.array([o['bbox_xyxy'] for o in obs]).T
        xy=np.c_[(l+r)*.5,t*.55+b*.45]
        h=b-t
        pair=[]
        for rev in (False,True):
            ids=np.arange(len(f))
            if rev:ids=ids[::-1]
            ids=ids[:10];a=f[ids];a=a-a.mean()
            vel=a@xy[ids]/max(.15,np.dot(a,a))
            dim=max(25.,np.median(h[ids[:3]]))
            vel=vel*min(1,2.6*dim/max(1.,np.linalg.norm(vel)))
            pair.append([f[ids[0]],*xy[ids[0]],*vel,dim])
        outputs.append(pair)
    return np.array(outputs).reshape(-1,2,6)
def neighbors(items,vectors,visual):
    n=len(items)
    out=np.zeros((n,n))
    if n<2:return out
    ends=edges(items)
    a=ends[:,None,1];b=ends[None,:,0];gap=b[:,:,0]-a[:,:,0]
    scale=np.maximum(1.,.5*(a[:,:,5]+b[:,:,5]))
    ratio=np.abs(np.log(a[:,:,5]/b[:,:,5]))
    pk=np.maximum(-.2,np.minimum(1.3,gap))
    pred=a[:,:,1:3]+.5*pk[:,:,None]*(a[:,:,3:5]+b[:,:,3:5])
    dist=np.linalg.norm(pred-b[:,:,1:3],axis=2)/scale
    residual=dist/(.31+.46*np.maximum(0,gap))
    speed=np.linalg.norm(a[:,:,3:5]-b[:,:,3:5],axis=2)/scale
    # Short interruptions take priority over long, visually ambiguous breaks.
    continuity=np.exp(-.39*residual**2-.7*ratio-.26*np.maximum(0,gap)-.16*np.minimum(2,speed))
    look=unit(np.array([vectors[k][:512] for k in items]));app=look@look.T
    if visual is not None:
        dino=unit(np.stack([visual.get(k,np.zeros((5,384)))[0] for k in items]))
        v=dino@dino.T
        app=.7*app+.3*np.where(v!=0,v,app)
    w=continuity*np.clip((app-.46)/.31,0,1)
    w[(gap<-.24)|(gap>4.0)|(ratio>.95)|(app<.52)]=0
    np.fill_diagonal(w,0.)
    for i,j in enumerate(w.argmax(1)):
        if w[i,j]<.24 or w[:,j].argmax()!=i:continue
        candidate=np.partition(w[i,:],-2)[-2]
        other=np.partition(w[:,j],-2)[-2]
        if w[i,j]<max(candidate,other)+.035:continue
        out[i,j]=out[j,i]=min(.97,w[i,j]*1.20)
    return out
def floor_tracks(items,calib):
    if not items or calib is None:return {}
    by_frame={};flat=[]
    for i,tr in enumerate(items.values()):
        for o in tr['observations']:
            if not o.get('interpolated'):flat.append([i,o['source_frame'],*o['bbox_xyxy']])
    if not flat:return {}
    idx,f,l,t,r,b=np.array(flat,float).T
    K,R,T,dist=[np.array(calib[k],float) for k in ('K','R','T','dist')]
    C=-R.T@T.ravel()
    if not (1.9<C[2]<20):return {}
    h=np.maximum(1.,b-t);w=r-l
    x=.5*(l+r);edge=(l<1)|(r>1919)
    # The SCOUT detector predicts wide projected boxes. A clipped foot may still have a visible head.
    def ground(x,y,height):
        ray=np.c_[cv2.undistortPoints(np.c_[x,y][:,None,:],K,dist).reshape(-1,2),np.ones(len(x))]@R
        dz=ray[:,2]
        xy=C[:2]+ray[:,:2]*((height-C[2])/np.minimum(-.018,dz))[:,None]
        return xy,(dz<-.022)
    foot,valid=ground(x-.10*h*(x-K[0,2])/K[0,0],b-.060*h,.12)
    head,ok=ground(x+.07*h*(x-K[0,2])/K[0,0],t+.043*h,1.82)
    ok&=t>1;valid&=b<1079
    err=np.linalg.norm(foot-head,axis=1)
    alpha=np.where(valid,np.where(ok,np.clip(.35-err*.10,0.,.30),0.),1.)
    xy=foot*(1.-alpha[:,None])+head*alpha[:,None]
    uncertainty=.33+60/np.maximum(h,32)+.38*(~valid)+.12*np.minimum(err,2.)*(valid&ok)
    keep=(valid|ok)&(h>=33)&(w>9)&(~edge)&np.isfinite(xy).all(axis=1)
    for i in np.flatnonzero(keep):
        by_frame.setdefault(int(f[i]),[]).append([idx[i],*xy[i],uncertainty[i]])
    return by_frame
def synchronized(left,right,counts):
    n,m=counts;shape=(n,m)
    instant=np.zeros(shape);hits=np.zeros(shape);seen=np.zeros(shape);frames=np.zeros(shape,dtype=int)
    for f in sorted(set(left)&set(right)):
        a,b=np.array(left[f]),np.array(right[f]);loc=np.ix_(a[:,0].astype(int),b[:,0].astype(int))
        d=np.linalg.norm(a[:,None,1:3]-b[None,:,1:3],axis=2)
        normal=d/np.maximum(.30,.5*(a[:,None,3]+b[None,:,3]))
        value=1./(1.+normal**2)
        ratio=np.sqrt(value/(value.sum(1,keepdims=True)+.08)*value/(value.sum(0,keepdims=True)+.08))
        mutual=((normal<=normal.min(1,keepdims=True)+.05)&(normal<=normal.min(0,keepdims=True)+.05))
        strength=value*(.30+.40*ratio+.30*mutual)
        instant[loc]+=strength;seen[loc]+=1
        hits[loc]+=mutual&(normal<=1.35);frames[loc]+=normal<=1.45
    s=instant/np.maximum(1,seen)
    votes=hits/np.maximum(1,seen)
    sim=(.68*s+.32*votes)*np.clip(.25+seen/13.,0,1)
    return dict(sync=sim,visible=seen,coincident=frames)
def build_context(items,vectors,visual=None,calibs=None):
    weights=[];data=[];valid=[]
    for i,q in enumerate(items):
        weights.append(neighbors(q,vectors[i],None if visual is None else visual[i]))
        data.append(floor_tracks(q,None if calibs is None else calibs[i]))
        valid.append(len(q))
    z=synchronized(*data,valid)
    z.update(left=weights[0],right=weights[1])
    return z
def context(s,scene):
    cams=PAIR[scene]
    dst=CACHE/f'context/{s}_{scene}.npz'
    token=hashlib.sha256('|'.join(sha(p) for p in [Path(__file__),D/'code/matrix101.py',CACHE/f'bank/{s}_{scene}.npz']).encode()).hexdigest()
    if dst.is_file():
        with np.load(dst,allow_pickle=False) as h:
            if token==str(h['token']):return {k:h[k] for k in h.files if k!='token'}
    z=build_context([selected(s,c) for c in cams],[desc(s,c) for c in cams],
                    [read_visual(s,c) for c in cams],[calibrations(c) for c in cams])
    npz(dst,token=token,**z)
    return z
def spread(x,weights):
    y=x.copy()
    if x.size:
        for r in range(len(weights)):
            links=np.flatnonzero(weights[r]>.1)
            if not len(links):continue
            gain=(x[links]-x[r])*(weights[r,links,None])
            y[r]+=np.maximum(0.,gain.max(axis=0))
    return y
def bridge(x,z,strength):
    if strength<=0 or not x.size:return x
    lx=spread(x,z['left']);rx=spread(x.T,z['right']).T
    both=np.maximum(spread(lx.T,z['right']).T,spread(rx,z['left']))
    return x+strength*(both-x)
def integrate(z,scene,recipe):
    # Geometry and fragment consensus are separate from the silhouette branch.
    score=make_route(z,scene,recipe)
    if recipe.get('sync',0.) and scene!='corridor':
        score=score+recipe['sync']*z['sync']
    return bridge(score,z,recipe.get('bridge',0.))
