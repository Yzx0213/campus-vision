"""A single calibrated quality estimator. No identity model and no use of held-out data for fitting."""
import os
for n in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='3'
from temporal101 import *
from score101 import ground
def targets(s,c):
    if s not in DEV:raise ValueError('training spans only')
    a=getdet(s,c);g=ground(s,c)
    y=np.zeros(len(a),int)
    idx=np.searchsorted(a[:,0],range(len(sample(s,c))+1))
    for i,ann in g.items():
        start,end=idx[i:i+2]
        if not ann or start==end:continue
        overlap=iou(a[start:end,1:5],[row['bbox_xyxy'] for row in ann])
        weight=(overlap+.08*a[start:end,5,None])
        u,v=linear_sum_assignment(-np.where(overlap>=.50,60+weight,0.))
        y[start+u[overlap[u,v]>=.50]]=1
    return y
def export(model):
    trees=[]
    for step in model._predictors:
        trees.append([[float(n['value']),int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),bool(n['is_leaf'])] for n in step[0].nodes])
    return dict(features=int(model.n_features_in_),bias=float(model._baseline_prediction.item()),trees=trees)
def fit():
    if TMODEL.is_file() or TCFG.is_file():raise RuntimeError('Locked. Clone into a fresh research folder to train again.')
    from sklearn.ensemble import HistGradientBoostingClassifier
    ys=[];source=[];xt=[]
    for s,sg,cc in clips('dev'):
        for c in cc:
            t=time.monotonic()
            a=feature(s,c);y=targets(s,c)
            assert len(a)==len(y)
            xt.append(a);ys.append(y)
            source.append(dict(clip=s,camera=c,rows=len(y),positives=int(y.sum()),det=sha(detpath(s,c))))
            print('TRAIN',s,c,a.shape,y.sum(),round(time.monotonic()-t,2),flush=True)
    x=np.concatenate(xt);y=np.concatenate(ys)
    del xt,ys
    opt=dict(max_iter=118,max_leaf_nodes=20,learning_rate=.075,min_samples_leaf=65,l2_regularization=9.,early_stopping=False,random_state=101)
    model=HistGradientBoostingClassifier(**opt).fit(x,y)
    m=export(model)
    np.testing.assert_allclose(score_features(x[::128],m),model.predict_proba(x[::128])[:,1],atol=1.e-8)
    save(TMODEL,dict(created=now(),sources=source,method='Binary foreground reliability target at IoU 0.50. Assignment with temporal support up to 14 frames in either direction. No camera code in the estimator.',params=opt,model=m,
                         code=sha(Path(__file__)),features=sha(D/'code/temporal101.py')))
    print('MODEL',len(x),int(y.sum()),sha(TMODEL),flush=True)
if __name__=='__main__':
    fit()
    for s,sc,cams in clips('valid'):
        for c in cams:
            p=votes(s,c)
            print(s,c,len(p),[int((p>=v).sum()) for v in [.1,.2,.35,.5,.75]],flush=True)
