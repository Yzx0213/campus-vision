"""Deployment adapter for the two frozen low-capacity S2 rankers.
No labels or training are needed for a new camera pair. The first time order
is exactly the deployed one. Other orders are needed only for evaluation.
"""
from common101 import *
from matrix101 import evidence,gait_vectors
from predict101 import certainty,make_route,build_context
from adaptive_metric101 import guard,rerank
from portable101 import rules
from selfmap101 import infer
from geometry101 import learned_route
def estimate(items,apps,vis,cams,cal,topology):
    spec=guard();cfg=load(D/'design/selfmap.json');cf=cfg['config']
    neutral=evidence('unseen',cams,items,apps,vis,None,None,'unspecified')
    neutral.update(build_context(items,apps,vis,None))
    no_cal,hint=infer(neutral,items,cf);portable=no_cal[cfg['name']]
    if not cal:
        score=learned_route(neutral,portable,None,None,spec['model'],'portable')
        return score,portable,hint,'portable'
    image=make_route(neutral,'unseen',dict(method='visual',dino=.4))
    z=evidence('unseen',cams,items,apps,vis,cal,None,topology)
    z.update(build_context(items,apps,vis,cal))
    _,physical,velocity=rules(z,items,image,cf,topology,cal,load(D/'design/travel_prior.json')['median_speed'])
    return learned_route(z,portable,physical,velocity,spec['model'],'calibrated'),physical,None,'calibrated'
def parts(keys,vecs):
    (ix,qx,x,_),(iy,qy,y,_)=[gait_vectors(k,v,'multi') for k,v in zip(keys,vecs)]
    dims=(len(keys[0]),len(keys[1]))
    full=np.zeros((*dims,8));confidence=np.zeros(dims)
    if not len(ix) or not len(iy):return full,confidence
    grid=np.ix_(ix,iy)
    confidence[grid]=certainty(np.minimum(qx[:,None],qy[None,:]))
    a=x[:,0].astype(float);b=y[:,0].astype(float)
    cross=np.einsum('iac,jac->ijc',a,b)
    u=(a*a).sum(1)[:,None,:];v=(b*b).sum(1)[None,:,:]
    d=-np.sqrt(np.maximum(0.,u+v-2*cross));cos=cross/np.maximum(1.e-9,np.sqrt(u*v))
    full[grid]=np.concatenate([z.reshape(len(ix),len(iy),4,4).mean(-1) for z in [d,cos]],axis=-1)
    return full,confidence
def gait_rerank(score,keys,vecs,mode):
    g,q=parts(keys,vecs)
    spec=load(D/'design/metric.json')
    return rerank(score,g,q,spec['model'][mode]['gait']['beta'])
