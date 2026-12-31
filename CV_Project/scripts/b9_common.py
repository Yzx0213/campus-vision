"""B9 immutable windows and detector inputs. No per-test tuning."""
from b8_common import *
import b8_common as v8
from collections import defaultdict,Counter
import argparse
N=ROOT/'experiments/b9'
CACHE=ROOT/'.cache/b9'
CACHE.mkdir(exist_ok=True,parents=True)
PLAN=load(N/'protocol.json')
KNOWN=['test','fresh','hold','transfer']
BLIND=list(PLAN['blind'])
BENCH=KNOWN+BLIND
def seq(c,s):
    if s in BLIND:return list(range(*PLAN['blind'][s]))
    return ids_for(c,s)
def detpath(c,s):
    return N/f'det/{s}_{c}.npz' if s in BLIND else detfile(c,s)
def dets(c,s):
    if s not in BLIND:return detections(c,s)
    with np.load(detpath(c,s),allow_pickle=False) as d:
        assert d['ids'].tolist()==seq(c,s)
        assert str(d['sha'])==M['sha']['weights/'+M['model']]
        a=d['boxes']
        return a[(a[:,5]>=.05)&((a[:,3]-a[:,1])>=2)&((a[:,4]-a[:,2])>=2)].copy()
def lastfile(c,s,version):
    if version=='B9':return N/f'tracks/{s}_{c}.json'
    if s in BLIND or s in ['dev','fit']:return N/f'base/{s}_{c}.json'
    return B/f'tracks/{s}_{c}.json'
def get_tracks(c,s,ver):return load(lastfile(c,s,ver))['tracklets']
def truth(c,s):return gt(c,seq(c,s))
def check_separation():
    for c in CAMS:
        used=set(range(20,960))|set(range(4480,6720))
        for s in ['dev','val']+BENCH:
            ids=seq(c,s)
            assert not used.intersection(ids) and ids==sorted(set(ids)),(c,s)
            used.update(ids)
def prepare(root):
    check_separation();check_lock()
    (N/'det').mkdir(exist_ok=True)
    for c in CAMS:
        for s in BLIND:
            if not all((root/f'images/sequence_2/cam_{c}/image_{f}.jpg').exists() for f in seq(c,s)):raise ValueError((c,s))
    from run_b8 import detect_frames
    model=candidate_detector(TAG)
    assert model.weights_sha256==M['sha']['weights/'+M['model']]
    for s in BLIND:
        for c in CAMS:
            p=detpath(c,s)
            if p.exists():dets(c,s);continue
            t=time.monotonic();ids=seq(c,s)
            a=detect_frames(model,root,ids,c)
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids,boxes=a,sha=model.weights_sha256)
            tmp.replace(p)
            print('Cached',s,c,len(ids),round(time.monotonic()-t,2),flush=True)
    print('NEW CACHES READY')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);prepare(p.parse_args().source)