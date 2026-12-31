"""Cached full pair matrices. All keys and descriptors stay in the local workspace."""
from matrix101 import *
def receipt(parts):
    return hashlib.sha256('|'.join(sha(p) for p in parts).encode()).hexdigest()
def base_bank(s,scene):
    cams=PAIR[scene];dst=CACHE/f'bank/{s}_{scene}.npz'
    sources=[D/'code'/n for n in ['common101.py','matrix101.py','appearance101.py']]
    sources.extend([B8/'priors.json',B8/'route_lock.json',PRE/'src/association/route_search.py'])
    for c in cams:sources.extend([tracks_path(s,c),desc_path(s,c),CACHE/f'dino/{s}_{c}.npz',DS/f'calibrations/cam_{c}.json'])
    if s in SLICES:sources.append(DS/'timestamps/timestamps_sequence_1.json')
    token=receipt(sources)
    if dst.exists():
        with np.load(dst,allow_pickle=False) as f:
            if str(f['token'])==token:
                return [f[k].tolist() for k in ['one','two']],{k:f[k] for k in f.files if k not in ('token','one','two')}
    keys,z,_=build_inputs(s,scene)
    npz(dst,token=token,one=np.array(keys[0],'U64'),two=np.array(keys[1],'U64'),**z)
    return keys,z
POLICIES=('single','retry','auto','best','multi')
def bank(s,scene,sizes=(320,)):
    keys,z=base_bank(s,scene);all_gait={}
    for size in sizes:
        paths=[CACHE/f'gait{size}/{s}_{c}.npz' for c in PAIR[scene]]
        dst=CACHE/f'bank/G{size}_{s}_{scene}.npz'
        token=receipt(paths+[D/'code/matrix101.py',D/'code/gait101.py',TEN/'code/rank10.py',CACHE/f'bank/{s}_{scene}.npz'])
        if dst.exists():
            with np.load(dst,allow_pickle=False) as f:
                if str(f['token'])==token:
                    for label in POLICIES:all_gait[size,label]=f['G'+label],f['Q'+label]
                    continue
        vecs=[load_gait(s,c,size) for c in PAIR[scene]];pair={}
        for label in POLICIES:
            g,q=gait_matrix(keys,vecs,label)
            if g.shape!=(7,*z['base'].shape) or not np.isfinite(q).all():raise RuntimeError('invalid gait bank')
            pair.update({'G'+label:g,'Q'+label:q});all_gait[size,label]=g,q
        npz(dst,token=token,**pair)
    return keys,z,all_gait
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stages',nargs='+')
    parser.add_argument('--sizes',nargs='*',type=int,default=[])
    opt=parser.parse_args()
    for stage in opt.stages:
        for s,scene,cams in clips(stage):
            keys,z,gm=bank(s,scene,opt.sizes);print(s,scene,z['raw'].shape,len(gm),flush=True)
