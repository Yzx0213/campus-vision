"""Offline multi-view ranking for the configured SCOUT camera pairs. No identity annotations."""
from __future__ import annotations
import numpy as np
from src.association.route_search import build,links,_unit
from src.reid.temporal_retrieval import interval_gap

def adjusted(a,amount=.45):
    return _unit(a-amount*a.mean(axis=0,keepdims=True))
def density(a,k=4):
    if not a.size:return a
    k=min(a.shape[1],k)
    return np.partition(a,-k,axis=1)[:,-k:].mean(axis=1,keepdims=True)
def centered(sim,k=4,amount=.32):
    return sim-amount*(density(sim,k)+density(sim.T,k).T) if sim.size else sim.copy()
def score_views(A,B):
    # Four sub-track views avoid relying on a single pose or corrupted end point.
    x=A[:,512:2560].reshape(-1,512)
    y=B[:,512:2560].reshape(-1,512)
    sim=(adjusted(x,.45)@adjusted(y,.45).T).reshape(len(A),4,len(B),4)
    both=.5*(sim.max(axis=1).mean(axis=2)+sim.max(axis=3).mean(axis=1))
    return both

def shared_motion(a,b):
    """Velocity agreement after mapping both paths into the same ground plane."""
    out=np.zeros((len(a),len(b)))
    for i,(fa,xy) in enumerate(a):
        for j,(fb,other) in enumerate(b):
            if fa[0]>fb[-1] or fb[0]>fa[-1]:continue
            f,u,v=np.intersect1d(fa,fb,assume_unique=True,return_indices=True)
            if len(f)<5 or f[-1]-f[0]<4:continue
            t=f-f.mean()
            va=t@xy[u]/np.dot(t,t);vb=t@other[v]/np.dot(t,t)
            a1=np.linalg.norm(va);a2=np.linalg.norm(vb)
            if min(a1,a2)<.0005:continue
            out[i,j]=np.clip(np.dot(va,vb)/(a1*a2),-1.,1.)*np.exp(-abs(np.log(a1/a2))*.55)*min(1,(len(f)-3)/10)
    return out
def motion_profile(t,H):
    a=np.array([[o.source_frame,*o.foot_xy] for o in t.observations])
    xy=a[:,1:]/np.array([1920.,1080.])
    if H is not None:
        proj=np.c_[xy,np.ones(len(xy))]@np.asarray(H).T
        xy=proj[:,:2]/np.where(abs(proj[:,2])[:,None]>1.e-6,proj[:,2:3],1.e-6)
    return a[:,0],xy

def transit(tail,begin):
    # Encode travel direction and compatibility of the speed near the portals.
    def stats(t,left,origin):
        o=t.observations
        group=o[-28:] if origin else o[:28]
        time=np.array([b.source_frame*.1 for b in group]);time-=time.mean()
        pos=np.array([b.foot_xy for b in group])/[1920,1080]
        slope=(time@pos)/max(.5,np.dot(time,time))
        rate=(-slope[1]/.012 if left else slope[0]/.025)
        if not origin:rate*=-1.
        return float(np.clip(rate,-1.5,2.4))
    aa=np.array([stats(t,True,True) for t in tail])[:,None]
    bb=np.array([stats(t,False,False) for t in begin])[None,:]
    cc=np.array([stats(t,True,False) for t in tail])[:,None]
    dd=np.array([stats(t,False,True) for t in begin])[None,:]
    e1=np.array([t.observations[-1].source_frame for t in tail])[:,None]
    e2=np.array([t.observations[-1].source_frame for t in begin])[None,:]
    s1=np.array([t.observations[0].source_frame for t in tail])[:,None]
    s2=np.array([t.observations[0].source_frame for t in begin])[None,:]
    x=np.where(s2-e1>s1-e2,aa,cc);y=np.where(s2-e1>s1-e2,bb,dd)
    return np.tanh(.7*(x+y))-.26*np.minimum(np.abs(x-y),2.)

class Bank:
    def __init__(self,scene,tracks,desc,prior,reference):
        self.scene=scene
        self.e=e=build(scene,tracks,{k:z[:512] for k,z in desc.items()},prior)
        self.reference=e.score(**reference)
        self.views=np.zeros_like(e.raw);self.palette=np.zeros_like(e.raw)
        self.direction=np.zeros_like(e.raw)
        if not e.raw.size:return
        a,b=[np.stack([desc[t.tracklet_key] for t in g]) for g in e.tracks]
        self.views=score_views(a,b)
        self.palette=adjusted(a[:,2560:],.65)@adjusted(b[:,2560:],.65).T
        if scene=='plaza':
            self.direction=shared_motion(*[[motion_profile(t,h) for t in group] for group,h in zip(e.tracks,[prior['plaza']['forward'],None])])
        else:self.direction=transit(*e.tracks)

    def score(self,mode='reference',*,color=0.,motion=0.,geo=0.,timing=0.,local=.25,reciprocal=.14,views=.35):
        e=self.e
        if not e.raw.size:return e.raw.copy()
        if mode=='appearance':return e.raw.copy()
        if mode=='reference':return self.reference.copy()
        if mode!='multi':raise ValueError(mode)
        visual=(1-views)*(.56*e.raw+.44*e.centered)+views*self.views+color*self.palette
        physical=geo*e.spatial+timing*e.timing
        value=centered(visual,amount=local)+physical+motion*self.direction*np.sqrt(e.spatial)
        if reciprocal:value-=reciprocal*(value.max(axis=1,keepdims=True)+value.max(axis=0,keepdims=True))
        if not np.isfinite(value).all():raise ValueError('Nonfinite rank scores')
        return value

def proposals(bank,settings):
    e=bank.e
    scores=bank.score(**settings['weights'])
    mutual=links(e,scores,**settings['gates'])
    indexed={(r['a'],r['b']):r for r in mutual}
    for d in mutual:
        d['passed_gates']=d['accept']
        d['accept']=bool(d['accept'] and settings['auto'] and e.scene=='plaza')
    top={};gallery={}
    for side,S in enumerate([scores,scores.T]):
        for i,t in enumerate(e.tracks[side]):
            rows=[];k=t.tracklet_key
            gallery[k]=S.shape[1]
            for j in np.argsort(-S[i],kind='stable')[:5]:
                u=e.tracks[1-side][j]
                r,c=(i,j) if side==0 else (j,i)
                a,b=e.tracks[0][r].tracklet_key,e.tracks[1][c].tracklet_key
                link=indexed.get((a,b))
                equal=bool(link)
                ref_agree=bool(bank.reference[r].argmax()==c and bank.reference[:,c].argmax()==r)
                accepted=bool(link and link['accept'])
                if accepted and not ref_agree:
                    link['accept']=False
                    accepted=False
                level='prediction' if accepted else 'review' if equal and e.spatial[r,c]>=.20 else 'weak'
                fields=dict(score=S[i,j],appearance=e.raw[r,c],views=bank.views[r,c],color=bank.palette[r,c],
                    timing=e.timing[r,c],spatial=e.spatial[r,c],motion=bank.direction[r,c])
                vals={key:round(float(v),6) for key,v in fields.items()}
                rows.append(dict(key=u.tracklet_key,**vals,support=int(e.support[r,c]),mutual=equal,level=level,
                     agreement=ref_agree,margin=link['margin'] if equal else None))
            top[k]=rows
    return dict(top5=top,mutual=mutual,gallery=gallery)