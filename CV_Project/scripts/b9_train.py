"""Fit track-aware classifiers on B8 fit and development clips only."""
from b9_screen import *
from src.tracking.reliability import context,estimate,adjust,run_model
from src.tracking.bidirectional import frame_index
from src.tracking.offline_refine import iou
from b8_calibrate import export
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

def streams(get,name):
    if name=='base':return get(name)
    return smooth_pass(get(name),length=5,quality=.18,radius=10,fill=11)
def reverse(get,name):
    return get('open' if name=='open-' else 'open-')

def targets(tracks,g):
    index=frame_index(tracks)
    off=np.cumsum([0]+[len(t['observations']) for t in tracks])
    cur=off[:-1].copy()
    y=np.zeros((off[-1],6))
    for f,events in sorted(index.items()):
        ii=[j for j,o in events];b=np.array([o['bbox_xyxy'] for k,o in events])
        a=np.array([p['bbox_xyxy'] for p in g.get(f,[])])
        if len(a):
            sim=iou(b,a)
            r,c=linear_sum_assignment(-np.where(sim>=.50,100+sim,np.where(sim>=.28,1+sim,0.)))
            take=sim[r,c]>=.28
            r,c=r[take],c[take]
            idx=cur[ii][r]
            y[idx,0]=sim[r,c]>=.50
            y[idx,1:5]=(a[c]-b[r])/np.tile(np.maximum(2.,b[r,2:]-b[r,:2]),2)
            y[idx,5]=sim[r,c]
        cur[ii]+=1
    return y

def fit():
    import time
    from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
    if (N/'lock_mot.json').exists() or (N/'trust.json').exists():raise FileExistsError('fit already finished')
    X=[];Y=[]
    for s in ['fit','dev']:
        for c in [15,12,23,24]:
            g=truth(c,s);get=reader(c,s);det=dets(c,s)
            for name in ('base','open','open-','loose','moderate'):
                for step in range(900):
                    try:tracks=streams(get,name);back=reverse(get,name);break
                    except FileNotFoundError:time.sleep(2)
                else:raise TimeoutError(name)
                X.append(context(tracks,c,det,back))
                Y.append(targets(tracks,g))
            print('Fit input',s,c,len(Y[-1]),flush=True)
            get.cache_clear()
    x=np.vstack(X);y=np.vstack(Y)
    del X,Y
    kw=dict(max_iter=90,max_leaf_nodes=19,learning_rate=.07,l2_regularization=9,early_stopping=False,min_samples_leaf=90,random_state=1229)
    clf=HistGradientBoostingClassifier(**kw).fit(x,y[:,0])
    model=dict(splits=['fit','dev'],rows=len(y),prob=export(clf),offsets=[])
    np.testing.assert_allclose(expit(run_model(x[:500],model['prob'])),clf.predict_proba(x[:500])[:,1],atol=1.e-8)
    kw.update(max_iter=55,max_leaf_nodes=13,min_samples_leaf=120)
    ok=(y[:,5]>.38)&(np.abs(y[:,1:5]).max(axis=1)<.46)
    for j in range(1,5):
        m=HistGradientBoostingRegressor(**kw).fit(x[ok],y[ok,j],sample_weight=y[ok,5])
        tree=export(m)
        np.testing.assert_allclose(run_model(x[:500],tree),m.predict(x[:500]),atol=1.e-8)
        model['offsets'].append(tree)
    dump(N/'trust.json',model)
    print('TRAINED',len(x),flush=True)
if __name__=='__main__':fit()