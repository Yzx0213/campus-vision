"""Separate low-capacity transfer experiment, calibrated only on the old sequence.
A nonnegative logistic ranker reweights fixed appearance and geometry signals.
A second fit adjusts only score differences contributed by 4 horizontal gait bands.
"""
from common101 import *
from predict101 import make_route,build_context,ordinary,certainty,gate
from matrix101 import read_visual,evidence,load_gait,gait_vectors
from selfmap101 import infer
from portable101 import rules
from transfer_metrics101 import save_prediction
from scipy.optimize import minimize
from scipy.special import expit
from collections import Counter
ALOCK=D/'design/metric.json'
AMAIN=R/'metric_seal.json'
AEXTRA=R/'extension_metric_seal.json'
TRAINING=DEV+VAL+HIST+('other',)
def path(s,scene):return CACHE/f'metric/{s}_{scene}.npz'
def part_features(keys,vecs):
    """Similarity on four strips plus normalized dot products in each strip."""
    (ix,qx,x,_),(iy,qy,y,_)=[gait_vectors(k,v,'multi') for k,v in zip(keys,vecs)]
    dims=(len(keys[0]),len(keys[1]))
    full=np.zeros((7,*dims,8));confidence=np.zeros(dims)
    if not len(ix) or not len(iy):return full,confidence
    grid=np.ix_(ix,iy)
    confidence[grid]=certainty(np.minimum(qx[:,None],qy[None,:]))
    for k in range(7):
        a=x[:,k].astype(float);b=y[:,k].astype(float)
        cross=np.einsum('iac,jac->ijc',a,b)
        u=(a*a).sum(1)[:,None,:];v=(b*b).sum(1)[None,:,:]
        d=-np.sqrt(np.maximum(0.,u+v-2*cross))
        cos=cross/np.maximum(1.e-9,np.sqrt(u*v))
        full[k][grid]=np.concatenate([z.reshape(len(ix),len(iy),4,4).mean(-1) for z in [d,cos]],axis=-1)
    return full,confidence
def center(x):
    return x-np.mean(x,axis=1,keepdims=True) if x.size else x
def evidence_for(s,scene,cams,topology):
    tracks_=[selected(s,c) for c in cams];keys=[list(t) for t in tracks_]
    v=[read_visual(s,c) for c in cams];app=[desc(s,c) for c in cams]
    cfg=load(D/'design/selfmap.json')
    base=evidence('unseen',cams,tracks_,app,v,None,None,'unspecified')
    base.update(build_context(tracks_,app,v,None))
    no_cal,hint=infer(base,tracks_,cfg['config'])
    generic=no_cal[cfg['name']]
    appearance=make_route(base,'unseen',dict(method='visual',dino=.4))
    cal=[calibrations(c) for c in cams]
    z=evidence('unseen',cams,tracks_,app,v,cal,None,topology)
    z.update(build_context(tracks_,app,v,cal))
    tm,route,velocity=rules(z,tracks_,appearance,cfg['config'],topology,cal,load(D/'design/travel_prior.json')['median_speed'])
    v0=[z[k] for k in ['raw','os','dino_raw','dino','palette']]
    x={'portable':np.stack(v0+[generic],axis=-1),'calibrated':np.stack(v0+[generic,route,velocity],axis=-1)}
    raw={'portable':generic,'calibrated':route}
    gait,q=part_features(keys,[load_gait(s,c,320) for c in cams])
    return dict(keys=keys,features=x,raw=raw,gait=gait,quality=q)
def transform(x,mode):
    return x if mode==0 else np.swapaxes(x,0,1)
def pairs(blocks,mode,kind,ref=None):
    for tag,a,y in blocks:
        for side in [0,1]:
            base=transform(a['features'][mode],side)
            motion=transform(a['gait'][0],side);quality=transform(a['quality'],side)
            for i,p in enumerate(y[side]):
                if p<0:continue
                others=y[1-side];ok=others>=0
                if kind=='gait':ok&=quality[i]>.0
                positive=np.flatnonzero(ok&(others==p));negative=np.flatnonzero(ok&(others!=p))
                if not len(positive) or not len(negative):continue
                order=base[i,:,-1] if ref is None else base[i]@ref
                good=positive[np.argmax(order[positive])]
                hard=negative[np.argsort(-order[negative],kind='stable')[:6]]
                if kind=='gait':
                    signal=motion[i,good]-motion[i,hard]
                    conf=np.minimum(quality[i,good],quality[i,hard])
                    offset=np.clip(order[good]-order[hard],-9.,9.)
                else:
                    signal=base[i,good]-base[i,hard];conf=np.ones(len(hard));offset=np.zeros(len(hard))
                yield tag,int(p),signal,offset,conf
def train(blocks,mode,kind,ref=None):
    batch=list(pairs(blocks,mode,kind,ref))
    if len(batch)<10:raise ValueError('Insufficient old-sequence training queries')
    ids=Counter(p for _,p,_,_,_ in batch)
    x=np.concatenate([r[2] for r in batch]);base=np.concatenate([r[3] for r in batch])
    strength=np.concatenate([r[4] for r in batch])
    weight=np.concatenate([np.full(len(v),1./(ids[p]*len(v))) for tag,p,v,b,q in batch])
    weight/=weight.sum()
    scale=np.maximum(np.sqrt(weight@(x*x)),1.e-6)
    x=x/scale*strength[:,None]
    alpha=.025 if kind=='image' else .085
    def objective(beta):
        score=base+x@beta
        loss=float(weight@np.logaddexp(0.,-score)+.5*alpha*(beta@beta))
        grad=(-weight*expit(-score))@x+alpha*beta
        return loss,grad
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,bounds=[(0.,4.)]*x.shape[1],method='L-BFGS-B',options={'ftol':1.e-12})
    if not fit.success:raise ValueError(str(fit.message))
    return dict(n_query=len(batch),n_id=len(ids),n_comparisons=len(weight),alpha=alpha,scale=scale.tolist(),
                normalized=fit.x.tolist(),beta=(fit.x/scale).tolist(),training_objective=float(fit.fun))
def learn(blocks):
    result={}
    for mode in ('portable','calibrated'):
        image=train(blocks,mode,'image')
        gait=train(blocks,mode,'gait',np.array(image['beta']))
        result[mode]=dict(image=image,gait=gait)
    return result
def rerank(score,motion,confidence,beta):
    output=[]
    for side in [0,1]:
        base=transform(score,side);g=transform(motion,side);q=transform(confidence,side)
        first=np.argsort(-base,axis=1,kind='stable')
        ret=first.copy()
        for i,row in enumerate(first):
            if not len(row) or q[i,row[0]]<=0:continue
            pool=row[:5];positions=np.flatnonzero(q[i,pool]>0)
            if len(positions)<2:continue
            ix=pool[positions]
            sim=g[i,ix]@beta
            change=np.clip(sim-np.median(sim),-1.15,1.15)*q[i,ix]
            ret[i,positions]=ix[np.argsort(-(base[i,ix]+change),kind='stable')]
            assert np.array_equal(np.sort(first[i,:5]),np.sort(ret[i,:5]))
        output.append(ret)
    return tuple(output)
def orders(a,model):
    out={}
    for mode in ('portable','calibrated'):
        ref=a['raw'][mode];score=a['features'][mode]@model[mode]['image']['beta']
        out[mode+'_fixed']=ordinary(ref)
        out[mode]=ordinary(score)
        beta=model[mode]['gait']['beta']
        for i,name in enumerate(('motion','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5')):
            out[mode+'_'+name]=rerank(score,a['gait'][i],a['quality'],beta)
    return out
def guard():
    spec=load(ALOCK)
    for name,h in spec['code'].items():must(D/f'code/{name}.py',h)
    for name,h in spec['design'].items():must(D/f'design/{name}.json',h)
    return spec
def seal(extra=False):
    annotation=R/'seal.json';dest=AEXTRA if extra else AMAIN
    if dest.exists() or (not extra and annotation.exists()) or (extra and (R/'extension_seal.json').exists()):raise RuntimeError('Locked')
    plan=guard()
    if extra:
        from expand101 import enable,XH,XTIME,XPAIR
        enable();periods=XTIME;teams=XPAIR;topology=XH['topology']
    else:
        periods=FRESH;teams=PAIR;topology={s:'transit' if s=='corridor' else 'overlap' for s in teams}
    records=[]
    for s in periods:
        for scene,cams in teams.items():
            data=evidence_for(s,scene,cams,topology[scene]);output=orders(data,plan['model'])
            f=path(s,scene);save_prediction(f,data['keys'],output,{})
            records.append(dict(clip=s,scene=scene,sha256=sha(f),rows=list(map(len,data['keys']))))
            print(s,scene,records[-1]['rows'],flush=True)
    save(dest,dict(policy=sha(ALOCK),reports=records,completed=now()))
if __name__=='__main__':
    if sys.argv[1:] not in ([],['--extension']):raise SystemExit('Use --extension for the 12 additional cameras.')
    seal(bool(sys.argv[1:]))
