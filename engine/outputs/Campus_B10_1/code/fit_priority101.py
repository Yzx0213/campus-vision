"""Fit separate review filters using only the original four views in sequence 2."""
from priority101 import *
from adaptive_metric101 import TRAINING,read_visual,build_context,make_route,evidence,rules,infer
from predict101 import ordinary,gate
from geometry101 import consistency,soft_route
from score101 import labels
from scipy.optimize import minimize
from collections import Counter
def train(X,y):
    x=np.stack(X);means=x.mean(0);sd=np.maximum(x.std(0),.04);x=(x-means)/sd
    def objective(w):
        s=x@w[1:]+w[0]
        e=expit(s)-y
        return (float(np.mean(np.logaddexp(0,s)-s*y)+.02*(w[1:]@w[1:])),
                np.r_[np.mean(e),x.T@e/len(x)+.04*w[1:]])
    r=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',bounds=[(None,None)]+[(0,None)]*x.shape[1],options={'maxiter':500,'ftol':1.e-11})
    if not r.success:raise RuntimeError(r.message)
    return dict(bias=float(r.x[0]),coef=r.x[1:].tolist(),center=means.tolist(),sd=sd.tolist())
def collect():
    cf=load(D/'design/selfmap.json')['config'];v=load(D/'design/travel_prior.json')['median_speed']
    for s in TRAINING:
        assert seq(s)==2
        for scene in KNOWN:
            cams=PAIR[scene]
            keys,y=labels(s,scene,.3)
            items=[selected(s,c) for c in cams]
            assert keys==[list(t) for t in items]
            cal=[calibrations(c) for c in cams];app=[desc(s,c) for c in cams];vis=[read_visual(s,c) for c in cams]
            neutral=evidence('unseen',cams,items,app,vis,None,None,'unspecified')
            neutral.update(build_context(items,app,vis,None))
            auto=infer(neutral,items,cf)[0]['auto']
            visual=make_route(neutral,'unseen',dict(method='visual',dino=.4))
            topo='overlap' if scene=='plaza' else 'transit'
            z=evidence('unseen',cams,items,app,vis,cal,None,topo)
            z.update(build_context(items,app,vis,cal))
            _,phy,_=rules(z,items,visual,cf,topo,cal,v)
            ep=soft_route(z,items,visual,cal,cf,topo,phy);extra=None;support=z
            if topo=='overlap':
                extra,n=consistency(*items,cal)
                support=dict(z,sync=np.zeros_like(extra),world=extra,coincident=n)
            for name,val,sup,geom in [('auto',auto,neutral,None),('epipolar',ep,support,extra)]:
                ref=gate(val,ordinary(val),sup,'unseen',geom is not None)
                for i,j,x in pairs(items,val,sup,geom):
                    a,b=y[0][i],y[1][j]
                    yield dict(clip=s,scene=scene,kind=name,x=x,old=int(ref[i,j]),hit=int(a==b and a>=0),unknown=int(min(a,b)<0))
        print('Development',s,flush=True)
def counts(data,m):
    n=int(m.sum())
    return dict(n=n,periods=len(set(r['clip'] for r,c in zip(data,m) if c)),confirmed=sum(r['hit'] for r,c in zip(data,m) if c),
        unknown=sum(r['unknown'] for r,c in zip(data,m) if c),conservative=round(sum(r['hit'] for r,c in zip(data,m) if c)/n,7) if n else None)
def fit():
    if CHOICE.exists() or (R/'distance/seal.json').exists():raise RuntimeError('Closed')
    rows=list(collect());res={};curve=[];summary=[]
    for name in ['auto','epipolar']:
        r=[a for a in rows if a['kind']==name]
        period=np.array([a['clip'] for a in r]);x=np.stack([a['x'] for a in r]);y=np.array([a['hit'] for a in r])
        ref=np.array([a['old'] for a in r],bool)
        z=np.full(len(y),np.nan)
        for t in sorted(set(period)):
            val=period==t
            head=train(x[~val],y[~val]);z[val]=rate(x[val],head)
        assert np.isfinite(z).all()
        for bound in np.arange(.05,1.,.025).round(4):
            curve.append(dict(mode=name,threshold=float(bound),**counts(r,z>=bound)))
        enough=[rec for rec in curve if rec['mode']==name and rec['n']>=12 and rec['periods']>=4 and rec['conservative']>=.85]
        threshold=max(enough,key=lambda a:(a['n'],a['threshold']))['threshold'] if enough else 1.01
        res[name]=dict(**train(x,y),cut=threshold,active=bool(enough))
        for kind,yes in [('all',np.ones(len(y),bool)),('existing',ref),('restricted',z>=threshold)]:
            summary.append(dict(mode=name,kind=kind,cut=threshold if kind=='restricted' else None,**counts(r,yes)))
            print(summary[-1],flush=True)
    emit(R/'review_development.csv',summary);emit(R/'review_curve.csv',curve)
    save(CHOICE,dict(created=now(),origin='Exploratory triage design following primary results. Frozen before the distance evaluation. It changes only which reciprocal matches are highlighted.',
        development='Sequence 2 only. All mutual pairs at 30% mapping support. Unmapped cases are counted as unconfirmed. Train nonnegative logistic scores with standardized inputs and L2 penalty .04. Leave one time segment out across both camera pairs. Choose greatest coverage (higher threshold if tied) meeting 85% confirmed among at least 12 pairs in at least four segments. Otherwise disable. Engineering heuristic only. Repeated people across periods are possible.',
        cols=COLS,heads=res,periods=list(TRAINING),source=sha(D/'code/priority101.py'),fit=sha(Path(__file__)),
        tables={k:sha(R/k) for k in ['review_development.csv','review_curve.csv']}))
if __name__=='__main__':fit()
