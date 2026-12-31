"""Frozen ordered, static and shuffled silhouettes, shared eligibility, no access to annotations."""
from common101 import *
from collections import defaultdict
import argparse
def cache_path(s,c,size=320):return CACHE/f'gait{size}/{s}_{c}.npz'
def create():
    from network10 import official
    return official()
def encode(model,blobs,controls=True):
    from features10 import controls as control_batch
    from network10 import embed
    count=len(blobs['keys'])
    total=7 if controls else 1
    z=np.zeros((count,total,256,16),np.float32);means=np.zeros((count,64*44),np.float32)
    groups=defaultdict(list);mirror=[];seen={}
    for i,(key,f,x) in enumerate(zip(blobs['keys'],blobs['frames'],blobs['sil'])):
        ids=f[f>=0];n=len(ids)
        assert 24<=n<=30 and np.diff(ids).min()>0 and np.diff(ids).max()<=2
        xx=x[:n];means[i]=xx.mean(axis=0).ravel()/255.
        token=hashlib.sha256(xx.tobytes()).hexdigest()
        signature=(str(key),tuple(map(int,ids)),token)
        if signature in seen:
            mirror.append((i,seen[signature]));continue
        seen[signature]=i
        groups[n].append((i,token))
    for n,items in groups.items():
        for a in range(0,len(items),max(1,14//total)):
            jobs=items[a:a+max(1,14//total)]
            lot=[]
            for i,token in jobs:
                x=blobs['sil'][i,:n]
                lot.append(control_batch(x,token) if controls else x[None])
            features=embed(model,np.concatenate(lot)).reshape(len(jobs),total,256,16)
            for (i,token),feat in zip(jobs,features):z[i]=feat
    for i,j in mirror:z[i]=z[j]
    if not np.isfinite(z).all():raise ValueError('embedding')
    return dict(z=z,means=means,**{k:blobs[k] for k in ('keys','tags','q','frames','features')})
def run(parts,size,wait=False):
    model=None;remaining=[(s,c) for name in parts for s,scene,cams in clips(name) for c in cams];start=time.monotonic()
    while remaining:
        progress=False
        for s,c in tuple(remaining):
            p=CACHE/f'mask{size}/{s}_{c}.npz';dest=cache_path(s,c,size)
            if not p.exists():continue
            if dest.is_file():
                with np.load(dest,allow_pickle=False) as z:assert str(z['src'])==sha(p) and str(z['code'])==sha(Path(__file__))
            else:
                if model is None:model=create()
                begin=time.monotonic()
                with np.load(p,allow_pickle=False) as obj:blobs={k:obj[k] for k in obj.files if k!='metadata'}
                vec=encode(model,blobs,True)
                npz(dest,**vec,src=sha(p),code=sha(Path(__file__)))
                print('GAIT',size,s,c,len(vec['z']),round(time.monotonic()-begin,2),flush=True)
            progress=True;remaining.remove((s,c))
        if not progress:
            if not wait or time.monotonic()-start>16000:raise RuntimeError(remaining)
            time.sleep(6.)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('parts',nargs='+');a.add_argument('--size',type=int,default=320)
    a.add_argument('--wait',action='store_true')
    o=a.parse_args();run(o.parts,o.size,o.wait)
