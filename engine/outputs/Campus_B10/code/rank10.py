"""B10 rank functions. Pure NumPy, no file access or annotations."""
import numpy as np
METHODS=('C0','E1','C1','C2','C3_101','C3_211','C3_307','C3_401','C3_503','E2','strict30')
def eligible(order,valid):
    if len(order)<2 or not valid[order[0]]:return np.empty(0,np.int64)
    where=np.flatnonzero(valid[order[:5]])
    return where if len(where)>1 else np.empty(0,np.int64)
def rerank(base,gait,valid,sb,sg,weight=.30):
    b=np.asarray(base,float);g=np.asarray(gait,float);v=np.asarray(valid,bool)
    if b.ndim!=1 or b.shape!=g.shape or b.shape!=v.shape:raise ValueError('shapes')
    order=np.argsort(-b,kind='stable')
    if weight==0 or any(x is None or not np.isfinite(x) or x<1.e-6 for x in (sb,sg)):return order
    positions=eligible(order,v)
    if not len(positions):return order
    idx=order[positions]
    if not np.isfinite(g[idx]).all() or not np.isfinite(b[idx]).all():return order
    score=(b[idx]-np.max(b[idx]))/sb + weight*np.clip((g[idx]-np.median(g[idx]))/sg,-2.,2.)
    order[positions]=idx[np.argsort(-score,kind='stable')]
    return order
def distances(a,b):
    # Negative average Euclidean distance over the 16 horizontal parts.
    x=a.astype('float64');y=b.astype('float64')
    xx=(x*x).sum(axis=1)[:,None,:]
    yy=(y*y).sum(axis=1)[None,:,:]
    return -np.sqrt(np.maximum(0.,xx+yy-2*np.einsum('acp,bcp->abp',x,y))).mean(axis=2)
def gei_distance(a,b):
    x=a.astype('float64');y=b.astype('float64')
    return -np.sqrt(np.maximum(0.,((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T)/x.shape[1]))
def range_stats(b,g,valid):
    result=[]
    for score,values,ok in zip(b,g,valid):
        order=np.argsort(-score,kind='stable')
        pos=eligible(order,ok)
        if len(pos):
            idx=order[pos]
            if np.isfinite(values[idx]).all():result.append((float(np.ptp(score[idx])),float(np.ptp(values[idx]))))
    return result
def scales(samples):
    positive=[[a[j] for a in samples if a[j]>0 and np.isfinite(a[j])] for j in (0,1)]
    sb,sg=[float(np.median(x)) if len(x)>=10 else None for x in positive]
    return dict(sb=sb,sg=sg,n_base=len(positive[0]),n_gait=len(positive[1]),enabled=bool(sb and sg and min(sb,sg)>=1.e-6))
def predict_row(b,g,valid,strict,scale):
    base=np.argsort(-b,kind='stable')
    sb,sg=scale['ordered']['sb'],scale['ordered']['sg']
    pos=eligible(base,valid)
    if not scale['ordered']['enabled']:state='disabled_scale'
    elif not len(base):state='empty'
    elif not valid.any():state='missing_any_pair'
    elif not valid[base[0]]:state='winner_missing'
    elif not len(pos):state='single_eligible'
    else:state='active'
    if not np.array_equal(base,rerank(b,g[0],valid,sb,sg,0)):raise RuntimeError('zero-weight regression')
    allorders=[base]
    for method in METHODS[1:]:
        valid_m=valid
        if method=='C2':
            sc=scale['gei'];out=rerank(b,g[7],valid,sc['sb'],sc['sg'])
        elif method=='E2':
            out=base.copy()
            if state=='active':
                chosen=base[pos];out[pos]=chosen[np.argsort(-g[0,chosen],kind='stable')]
        else:
            if method=='strict30':valid_m=strict
            k={'E1':0,'C1':1,'strict30':0,'C3_101':2,'C3_211':3,'C3_307':4,'C3_401':5,'C3_503':6}[method]
            out=rerank(b,g[k],valid_m,sb,sg)
        if not np.array_equal(np.sort(base[:5]),np.sort(out[:5])) or not np.array_equal(base[5:],out[5:]):
            raise ValueError('candidate set changed')
        if (not np.array_equal(base[~valid_m[base]],out[~valid_m[base]]) or
            (state!='active' and not np.array_equal(out,base))):raise ValueError('invalid fallback')
        allorders.append(out)
    return np.asarray(allorders,dtype=np.int32),state
