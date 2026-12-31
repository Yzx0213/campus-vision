"""Additional development windows and independent temporal checks for the second, conservative policy."""
from b9_common import *
from b9_hypotheses import CFG,run_pass,FRONT,calibrate,calibrate_input,predict,boxes,cached
from b9_inference import check_mot
from b9_train import streams,context,estimate
from b9_quick import match_stats
from functools import lru_cache
S=N/'stable'
SPEC=load(S/'protocol.json')
EXTRA=list(SPEC['independent'])
NEW=['other']+EXTRA
def sids(c,s):
    if s=='other':return list(range(3000,4200) if c<20 else range(1200,2400))
    if s in EXTRA:return list(range(*SPEC['independent'][s]))
    return seq(c,s)
def separated():
    check_separation()
    for c in CAMS:
        used=set(range(20,960))|set(range(4480,6720))
        for s in ['dev','val']+BENCH+NEW:
            a=sids(c,s)
            assert not used.intersection(a),(c,s)
            used.update(a)
def detinput(c,s):
    if s not in NEW:return dets(c,s)
    with np.load(S/f'det/{s}_{c}.npz',allow_pickle=False) as d:
        assert d['ids'].tolist()==sids(c,s) and str(d['sha'])==M['sha']['weights/'+M['model']]
        return d['boxes']
def prep(root):
    separated();check_lock()
    from run_b8 import detect_frames
    model=candidate_detector(TAG)
    assert model.weights_sha256==M['sha']['weights/'+M['model']]
    (S/'det').mkdir(exist_ok=True)
    for s in NEW:
        for c in CAMS:
            p=S/f'det/{s}_{c}.npz'
            if p.exists():detinput(c,s);continue
            ids=sids(c,s)
            a=detect_frames(model,root,ids,c)
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids,boxes=a,sha=model.weights_sha256)
            tmp.replace(p)
            print('DETECTED',s,c,len(ids),len(a),flush=True)
    print('ADDITIONAL DATA READY')
def baseline(c,s):
    return S/f'baseline/{s}_{c}.json' if s in NEW else lastfile(c,s,'B8')
def source(c,s):
    return S/f'tracks/{s}_{c}.json'
def evidence(c,ids,a,base=None,aux=None):
    if not len(a):return [],[],np.empty((0,5))
    if base is None or aux is None:
        p,z=calibrate(a,len(ids),c,load(B/'cal2.json'))
        x=(a,p,z)
        if base is None:base=predict(x,ids,c,CFG,None)
        if aux is None:aux=run_pass(x,ids,c,FRONT['open'],True)
    x=context(base,c,a,aux)
    quality=estimate(x,load(N/'trust.json'))
    return base,aux,quality
def inputs(c,s):
    folder=CACHE/'support';folder.mkdir(exist_ok=True)
    p=folder/f'{s}_{c}.json'
    sig=sha(N/'lock_mot.json')+sha(Path(__file__))
    if p.exists():
        d=load(p)
        if d['sig']==sig:return d['base'],d['aux'],np.array(d['quality'])
    ids=sids(c,s)
    if s not in NEW:
        data=evidence(c,ids,detinput(c,s),get_tracks(c,s,'B8'),cached(c,s,'open',True))
    else:
        data=evidence(c,ids,detinput(c,s))
        bp=baseline(c,s);bp.parent.mkdir(exist_ok=True)
        obj=dict(stats=dict(processed_frames=len(ids)),tracklets=data[0])
        if bp.exists():assert obj==load(bp)
        else:dump(bp,obj)
    base,aux,q=data
    dump(p,dict(base=base,aux=aux,quality=q.tolist(),sig=sig))
    print('SUPPORT',s,c,len(base),len(aux),flush=True)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--detect',type=Path)
    p.add_argument('--cache',nargs='+',default=[])
    args=p.parse_args()
    if args.detect:prep(args.detect)
    for s in args.cache:
        for c in CAMS:
            if s in NEW:
                for _ in range(1500):
                    if (S/f'det/{s}_{c}.npz').exists():break
                    time.sleep(2)
            inputs(c,s)
