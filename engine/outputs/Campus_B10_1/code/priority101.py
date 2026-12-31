"""A prioritization filter over existing reciprocal matches. Does not change the gallery or ranking."""
from common101 import *
from scipy.special import expit
CHOICE=D/'design/review_policy.json'
COLS=['appearance','vision','colors','image_margin','vision_margin','weak_margin','strong_margin','support','confidence','size','geometry']
def row_quality(t):
    obs=[x for x in t['observations'] if not x.get('interpolated')]
    if not obs:return np.zeros(3)
    return np.array([min(1.,len(obs)/50.),np.mean([float(x['conf']) for x in obs]),
                    min(1.,np.median([x['bbox_xyxy'][3]-x['bbox_xyxy'][1] for x in obs])/150.)])
def pairs(items,score,z,geo=None):
    if not score.size:return
    f=np.argmax(score,axis=1);b=np.argmax(score,axis=0)
    a,c=[list(q.values()) for q in items]
    def difference(arr,k):
        return float(arr[k]-np.max(np.delete(arr,k))) if len(arr)>1 else 0.
    for i,j in enumerate(f):
        if b[j]!=i:continue
        def margin(m):return sorted([difference(m[i],j),difference(m[:,j],i)])
        q=np.minimum(row_quality(a[i]),row_quality(c[j]))
        x=[z['raw'][i,j],z['dino_raw'][i,j],z['palette'][i,j],margin(z['raw'])[0],margin(z['dino_raw'])[0],
           *margin(score),*q,0. if geo is None else geo[i,j]]
        assert len(x)==len(COLS) and np.isfinite(x).all()
        yield i,j,np.array(x)
def rate(x,model):
    # Score for triage, not a calibrated probability on a previously unseen camera.
    return expit(((x-np.asarray(model['center']))/np.asarray(model['sd']))@np.asarray(model['coef'])+model['bias'])
def apply(items,score,z,kind,geo=None,policy=None):
    policy=policy or load(CHOICE)
    must(Path(__file__),policy['source'])
    model=policy['heads'][kind];result=np.zeros(score.shape,bool)
    if not model['active']:return result
    for i,j,x in pairs(items,score,z,geo):
        if rate(x,model)>=model['cut']:result[i,j]=True
    return result
