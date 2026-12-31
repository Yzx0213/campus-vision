"""Independent replay of B9-S using the same detection output and previously frozen reliability model."""
from common101 import *
import argparse
def alternate(s,c):
    return CACHE/f'stable/{s}_{c}.json'
def build(s,c):
    import b8_tracker as tracker
    from b9_support import evidence
    from src.tracking.stable import stable
    tracker.TEMP=CACHE/'byte_tmp'
    dest=alternate(s,c);path=CACHE/f'det/{s}_{c}.npz';ids=sample(s,c)
    meta=load(CACHE/f'receipts/{s}_{c}.json');must(path,meta['det_file']);must(tracks_path(s,c),meta['trk_file'])
    base=load(tracks_path(s,c))['tracklets']
    cfg=load(B9/'stable/lock.json')
    for name,ref in cfg['sha'].items():must(PRE/name,ref)
    assert cfg['method']=='guard_0.49'
    token=hashlib.sha256(''.join(sha(f) for f in [Path(__file__),path,tracks_path(s,c),B9/'stable/lock.json',
            B9/'trust.json',PRE/'src/tracking/reliability.py',PRE/'src/tracking/stable.py',PRE/'scripts/b9_hypotheses.py']).encode()).hexdigest()
    if dest.exists():
        if load(dest)['token']!=token:raise RuntimeError('stable record changed')
    else:
        with np.load(path,allow_pickle=False) as fb:
            assert fb['ids'].tolist()==ids
            data=fb['boxes']
        before=time.monotonic()
        refs,aux,quality=evidence(c,ids,data,base=base)
        assert refs==base
        out=stable(refs,aux,quality,cfg['policy'])
        assert len({t['local_track_id'] for t in out})==len(out)
        for track in out:
            ff=[o['frame_idx'] for o in track['observations']]
            assert ff==sorted(set(ff)) and all(ids[o['frame_idx']]==o['source_frame'] for o in track['observations'])
        save(dest,dict(token=token,tracklets=out))
        print('STABLE',s,c,len(base),len(out),round(time.monotonic()-before,2),flush=True)
    return dict(clip=s,cam=c,source=meta['trk_file'],sha256=sha(dest))
def main():
    if (R/'seal.json').exists():raise RuntimeError('A final score seal exists')
    rec=[]
    for s,sc,cams in clips('new'):
        for c in cams:
            row=build(s,c);rec.append(row)
    save(R/'tracking_seal.json',dict(completed=now(),blocks=len(rec),code=sha(Path(__file__)),policy=sha(B9/'stable/lock.json'),entries=rec))
if __name__=='__main__':main()
