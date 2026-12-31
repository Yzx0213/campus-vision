"""Additional windows are joined by track key. Primary embeddings remain byte-for-byte unchanged."""
from common101 import *
from matrix101 import load_gait,gait_matrix
def augmented(s,c):
    standard=load_gait(s,c,320)
    path=CACHE/f'partial_gait/{s}_{c}.npz'
    with np.load(path,allow_pickle=False) as extra:
        assert str(extra['token'])==sha(CACHE/f'partial_mask/{s}_{c}.npz')+sha(D/'code/partial101.py')
        if set(standard['keys'])&set(extra['keys']):raise ValueError('rescue overwrote existing windows')
        if len(set(extra['keys']))!=len(extra['keys']):raise ValueError('duplicate rescue attempt')
        combined={k:np.concatenate([a,extra[k]],axis=0) for k,a in standard.items()}
    return combined
def add_rescue(s,scene,keys,gg):
    vectors=[augmented(s,c) for c in PAIR[scene]]
    g,q=gait_matrix(keys,vectors,'multi')
    a,b=gg[320,'multi'];valid=np.isfinite(a)
    if not np.allclose(a[valid],g[valid],rtol=1.e-6,atol=1.e-5):raise RuntimeError('unexpected change to original gait distance')
    if not np.allclose(b[valid[0]],q[valid[0]]):raise RuntimeError('unexpected change to original quality')
    gg[320,'rescue']=g,q
