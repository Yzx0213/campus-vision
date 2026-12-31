"""Compute temporal alternatives without looking at test labels, and preserve the receipts."""
from extend101 import *
def guard():
    plan=load(TCFG);must(TMODEL,plan['model'])
    for script,digest in plan['code'].items():must(D/f'code/{script}.py',digest)
    for filename,digest in plan['tables'].items():must(R/filename,digest)
    assert tuple(plan['config'])==choices()[plan['name']]
    return plan
def prepare(s,c,plan):
    ids=sample(s,c);a=getdet(s,c)
    r=load(CACHE/f'receipts/{s}_{c}.json')
    must(detpath(s,c),r['det_file']);must(tracks_path(s,c),r['trk_file'])
    path=temporal_path(s,c)
    items=load(tracks_path(s,c))['tracklets']
    p=votes(s,c);probes=gather(a,p,items,ids)
    tracks_=anchored(a,p,items,ids,probes,plan['name'])
    count=sum(len(i['observations']) for i in tracks_)-sum(len(i['observations']) for i in items)
    assert len(tracks_)==len(items)
    for x,y in zip(items,tracks_):
        assert x['local_track_id']==y['local_track_id']
        assert x['observations']==[o for o in y['observations'] if not o.get('recovered')]
    save(path,dict(tracklets=tracks_))
    return dict(clip=s,cam=c,added=count,original=r['trk_file'],detections=r['det_file'],temporal=sha(path),p=sha(TROOT/f'votes/{s}_{c}.npz'))
def main():
    if TSEAL.is_file() or (R/'seal.json').is_file():raise RuntimeError('Predictions already sealed')
    plan=guard();items=[]
    for s,sc,cs in clips('new'):
        for c in cs:
            t=time.monotonic();items.append(prepare(s,c,plan))
            print(s,c,items[-1]['added'],round(time.monotonic()-t,2),flush=True)
    save(TSEAL,dict(policy=sha(TCFG),sources=items,completed=now()))
if __name__=='__main__':main()
