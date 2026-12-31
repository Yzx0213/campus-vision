"""Fit a local confidence and localization model from training targets, using only numeric tree exports."""
from b8_common import *
from src.tracking.offline_refine import temporal_features,score_features,iou
from scipy.optimize import linear_sum_assignment
from scipy.special import expit,logit

def encode(a,n,c):
    x,_=temporal_features(a,n,c)
    u=a[:,1:5];wh=np.maximum(1,u[:,2:]-u[:,:2])
    return np.column_stack([x,u/[1920.,1080.,1920.,1080.],np.log(wh[:,1]/wh[:,0])]).astype('float32')
def label(c,s,a):
    ids=ids_for(c,s);g=gt(c,ids)
    y=np.zeros((len(a),6));y[:,5]=-1
    offsets=np.searchsorted(a[:,0],np.arange(len(ids)+1))
    for i,ann in g.items():
        start,end=offsets[i:i+2]
        if start==end or not ann:continue
        boxes=a[start:end,1:5]
        qq=np.array([u['bbox_xyxy'] for u in ann])
        overlap=iou(boxes,qq)
        u,v=linear_sum_assignment(-np.where(overlap>=.5,60+overlap,np.where(overlap>=.30,1+overlap,0.0)))
        vals=overlap[u,v]
        good=vals>=.3
        u,v=u[good],v[good]
        wh=np.maximum(2,boxes[u,2:]-boxes[u,:2])
        y[start+u,0]=overlap[u,v]>=.5
        y[start+u,1:5]=(qq[v]-boxes[u])/np.tile(wh,2)
        y[start+u,5]=overlap[u,v]
    return y

def export(m):
    trees=[]
    for step in m._predictors:
        nodes=step[0].nodes
        trees.append([[float(n['value']),int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),bool(n['is_leaf'])] for n in nodes])
    return dict(features=int(m.n_features_in_),bias=float(m._baseline_prediction.item()),trees=trees)
def run_model(x,m):
    return logit(np.clip(score_features(x,m),1e-7,1.-1e-7))

def fit(splits,out):
    from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
    assert all(s in ('fit','dev') for s in splits)
    parts=[];label_list=[]
    for s in splits:
        for c in CAMS:
            a=detections(c,s)
            features=encode(a,len(ids_for(c,s)),c)
            y=label(c,s,a)
            parts.append(features);label_list.append(y)
            print('labels',c,s,len(a),int(y[:,0].sum()),flush=True)
    x=np.vstack(parts);y=np.vstack(label_list)
    opts=dict(max_iter=95,max_leaf_nodes=17,learning_rate=.078,min_samples_leaf=55,l2_regularization=5.,early_stopping=False,random_state=1229)
    clf=HistGradientBoostingClassifier(**opts).fit(x,y[:,0])
    model=dict(method='score and offsets',splits=splits,n=len(y),prob=export(clf))
    np.testing.assert_allclose(score_features(x[:500],model['prob']),clf.predict_proba(x[:500])[:,1],atol=1e-8)
    valid=(y[:,5]>.38)&(np.abs(y[:,1:5]).max(axis=1)<.6)
    opts.update(max_iter=50,max_leaf_nodes=11,l2_regularization=15.,min_samples_leaf=80)
    offsets=[]
    for i in range(1,5):
        reg=HistGradientBoostingRegressor(**opts).fit(x[valid],y[valid,i],sample_weight=y[valid,5])
        m=export(reg)
        np.testing.assert_allclose(run_model(x[:500],m),reg.predict(x[:500]),atol=1e-8)
        offsets.append(m)
    model['delta']=offsets
    dump(out,model)
    print('FIT DONE',out.name,len(y),flush=True)
    return model

def calibrate(a,n,c,model):
    x=encode(a,n,c)
    p=score_features(x,model['prob'])
    offsets=np.stack([run_model(x,m) for m in model['delta']],axis=1)
    return p,offsets

def load_calibrated(c,s,name='cal'):
    a=detections(c,s)
    pad=TEMP/f'{name}_{s}_{c}.npz';key=matrix_hash(a)
    mod=B/f'{name}.json'
    if pad.exists():
        with np.load(pad) as f:
            if str(f['key'])==key and str(f['sha'])==sha(mod):
                return a,f['p'],f['delta']
    p,z=calibrate(a,len(ids_for(c,s)),c,load(mod))
    TEMP.mkdir(exist_ok=True,parents=True)
    tmp=pad.with_suffix('.'+str(os.getpid())+'.npz')
    np.savez_compressed(tmp,key=key,sha=sha(mod),p=p,delta=z)
    tmp.replace(pad)
    return a,p,z
def boxes(a,p,delta,alpha=.55,beta=.6):
    out=a.copy()
    out[:,5]=alpha*p+(1-alpha)*np.clip((a[:,5]-.055)*1.76,0,1)
    wh=np.maximum(1,a[:,3:5]-a[:,1:3])
    out[:,1:5]+=beta*np.clip(delta,-.30,.30)*np.tile(wh,2)
    out[:,1:3]=np.clip(out[:,1:3],[0,0],[1919,1079])
    out[:,3:5]=np.clip(out[:,3:5],out[:,1:3]+1,[1920,1080])
    return out
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--extra',action='store_true')
    opt=pa.parse_args()
    name='cal2' if opt.extra else 'cal'
    if (B/f'{name}.json').exists():raise FileExistsError(name)
    model=fit(['fit','dev'] if opt.extra else ['fit'],B/f'{name}.json')
    for c in CAMS:
        a,p,z=load_calibrated(c,'val',name)
        print('cache',c,len(a),flush=True)
    print('COMPLETE',flush=True)
