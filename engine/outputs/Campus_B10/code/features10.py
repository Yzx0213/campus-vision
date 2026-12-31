"""Frozen P3D inference. All controls use the same selected windows and eligibility mask."""
from network10 import *
import argparse
def controls(arr,track):
    middle=np.repeat(arr[len(arr)//2:len(arr)//2+1],len(arr),axis=0)
    outputs=[arr,middle]
    for seed in PROTOCOL['shuffle_seeds']:
        derived=int.from_bytes(hashlib.sha256(f"{seed}/{track}".encode()).digest()[:8],'little')
        rng=np.random.default_rng(derived)
        outputs.append(arr[rng.permutation(len(arr))])
    return np.stack(outputs)
def infer_group(model,v,s,c):
    p=mask_path(v,s,c);dst=vector_path(v,s,c);tag=slot(v,s,c)
    for _ in range(3600):
        if p.is_file():break
        time.sleep(1)
    if dst.exists():
        with np.load(dst,allow_pickle=False) as x:
            info=json.loads(str(x['meta']))
            if info['masks']!=sha(p) or info['code']!=sha(Path(__file__)):raise ValueError('stale vectors')
            return info
    start=time.monotonic()
    with np.load(p,allow_pickle=False) as z:
        meta=json.loads(str(z['meta']))
        if meta['code']!=sha(CODE/'sil10.py') or meta['tracks_sha256']!=sha(tracks_path(v,s,c)):raise ValueError('stale masks')
        gate=z['gate'];keys=z['keys'][gate];frames=z['frames'][gate];sil=z['sil'][gate]
    n=len(keys)
    features=np.empty((n,7,256,16),np.float32)
    gei=np.empty((n,64*44),np.float32)
    lengths=np.sum(frames>=0,axis=1)
    for i,key in enumerate(keys):
        arr=sil[i,:lengths[i]]
        if not 24<=len(arr)<=30 or (np.diff(frames[i,:lengths[i]])>2).any():raise ValueError('mask eligibility')
        gei[i]=arr.astype(np.float32).mean(axis=0).reshape(-1)/255.
        obs=controls(arr,f'{tag}/{key}')
        features[i]=embed(model,obs)
    if n and ((np.linalg.norm(features,axis=(2,3))<1.e-5).any() or not np.isfinite(features).all()):
        raise RuntimeError('degenerate embeddings')
    secs=round(time.monotonic()-start,3)
    stat=dict(version=v,part=s,camera=c,usable=n,sequences=7*n,frames=int(lengths.sum()),seconds=secs,
              peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/1048576,2),masks=sha(p),code=sha(Path(__file__)))
    save_npz(dst,keys=keys,z=features,gei=gei,lengths=lengths,meta=json.dumps(stat))
    print('FEATURES',tag,n,secs,'s',flush=True)
    return stat
def main(dev):
    if not dev:check_lock()
    verify_base();model=official();stats=[]
    for u in units(dev):
        stats.append(infer_group(model,*u))
        savecsv(RESULT/('features_dev.csv' if dev else 'features_eval.csv'),stats)
    print('Complete',sum(r['usable'] for r in stats),sum(r['seconds'] for r in stats))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('split',choices=['dev','eval'])
    main(a.parse_args().split=='dev')
