"""Diagnostics on separate R1-R6 blocks. All identity matching after seal only."""
from repeat101 import *
from transfer_metrics101 import read_prediction,report
from funnel101 import attributes,observe,aggregate
from src.evaluation.scout_gt import load_scout_mot_gt
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from curve101 import exact
from functools import lru_cache
from collections import Counter
METHODS=['routed','motion','still','appearance','auto','epipolar','osnet','learned','learned_free','trained_motion','free_motion','auto_motion']
TESTS=[('motion','routed'),('motion','still'),('motion','shuffle_mean'),('routed','osnet'),('learned','routed'),('epipolar','routed'),
    ('trained_motion','learned'),('trained_motion','routed'),('free_motion','learned_free'),('auto_motion','auto')]
def verify():
    check();z=load(SEAL);must(LOCK,z['policy'])
    assert load(LOCK)['created']<=z['completed']
    h=spec()['holdout']
    assert len(z['pairs'])==24 and len(z['cameras'])==48
    assert {(r['clip'],r['scene'],r['arm']) for r in z['pairs']}=={(s,k,m) for s in h['test'] for k in h['pairs'] for m in ARMS}
    assert {(r['clip'],r['camera'],r['arm']) for r in z['cameras']}=={(s,c,m) for s,c,_ in blocks(spec()) for m in ARMS}
    return z
@lru_cache(maxsize=24)
def truth(s,c):
    if not SEAL.exists():raise RuntimeError('Sealed predictions required')
    ids=list(range(*spec()['holdout']['test'][s]))
    return load_scout_mot_gt(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt',source_frame_ids=ids)
@lru_cache(maxsize=48)
def evidence(s,c,arm):
    r=next(a for a in load(SEAL)['cameras'] if a['clip']==s and a['camera']==c and a['arm']==arm)
    p=link.folder(arm,s,c)
    for n,h in r['track'].items():must(p/n,h)
    tracks_={groupkey(c,r['local_track_id']):r for r in load(p/'tracks.json')['tracklets']}
    avail,_=link.filtered_items(p,c)
    must(link.file_for(s,c,arm,r['side']),r['boxes'])
    a,_=link.read_output(s,c,arm,r['side'])
    return tracks_,avail,attributes(truth(s,c),a)
def retrieval():
    z=verify();h=spec()['holdout'];out=[];end=[]
    def join(rec,cut):
        s,sc,arm=rec['clip'],rec['scene'],rec['arm'];cams=h['pairs'][sc]
        keys,ranks,gates,aux=read_prediction(link.rankfile(arm,s,sc),rec)
        tracks,items,counters=map(list,zip(*[evidence(s,c,arm) for c in cams]))
        assert [list(v) for v in items]==keys
        y,joint,tall,stats=observe(cams,[truth(s,c) for c in cams],counters,tracks,items,cut)
        out.append(dict(clip=s,scene=sc,arm=arm,cutoff=cut,**stats))
        for m in METHODS:
            success=[]
            for i in [0,1]:
                a,b=y[i],y[1-i]
                good=set(a[(a>=0)&(b[ranks[m][i][:,0]]==a)]) if len(b) else set()
                success.append(good)
            either=success[0]|success[1]
            assert either<=joint and len(either)<=stats['mapped_joint']
            end.append(dict(clip=s,scene=sc,arm=arm,cutoff=cut,method=m,gt_common=len(joint),mapped=stats['mapped_joint'],
                either=len(either),both=len(success[0]&success[1]),tall=len(tall),tall_hit=len(tall&either)))
        return keys,y,ranks,gates,aux
    for arm in ARMS:
        report(RESULT/arm,[r for r in z['pairs'] if r['arm']==arm],{k:[k] for k in h['pairs']},join,TESTS)
        print('scored',arm,flush=True)
    aggregate(RESULT,out);emit(RESULT/'person_blocks.csv',end)
    pipeline=[]
    for scene in h['pairs']:
        for arm in ARMS:
            for cut in (.3,.5):
                for m in METHODS:
                    rows=[a for a in end if a['scene']==scene and a['arm']==arm and a['cutoff']==cut and a['method']==m]
                    assert len(rows)==6
                    pipeline.append(dict(scene=scene,arm=arm,cutoff=cut,method=m,
                         **{k:sum(r[k] for r in rows) for k in ['gt_common','mapped','either','both','tall','tall_hit']}))
    emit(RESULT/'pipeline.csv',pipeline)
    print('replication scores ready',now(),flush=True)
def front():
    z=verify();rows=[];x=spec()['holdout']
    for r in z['cameras']:
        s,c,arm=r['clip'],r['camera'],r['arm']
        sc=next(k for k,views in x['pairs'].items() if c in views)
        g=truth(s,c);n=x['test'][s][1]-x['test'][s][0]
        file=link.folder(arm,s,c)/'tracks.json';must(file,r['track']['tracks.json'])
        must(link.file_for(s,c,arm,r['side']),r['boxes'])
        a,t=link.read_output(s,c,arm,r['side'])
        det=exact(a,g,None,n,op=.35)
        mot=evaluate_single_cam_mot(file,g,num_frames=n)
        rows.append(dict(clip=s,scene=sc,camera=c,arm=arm,frames=n,seconds=t,**det,idf1=mot['IDF1'],mota=mot['MOTA'],
                          switches=mot['IDSW'],misses=mot['FN'],false=mot['FP']))
        print(s,c,arm,det['AP50'],mot['IDF1'],flush=True)
    emit(RESULT/'front_blocks.csv',rows)
    summary=[]
    for sc,cams in x['pairs'].items():
        for c in [*cams,'both']:
            for method in ARMS:
                group=[r for r in rows if r['arm']==method and r['scene']==sc and c in (r['camera'],'both')]
                q={k:sum(r[k] for r in group) for k in ('frames','gt','tp','fp','fn','switches','misses','false')}
                q.update({k:round(float(np.mean([r[k] for r in group])),7) for k in ('AP50','AP50_95','idf1','mota')})
                summary.append(dict(scene=sc,camera=c,arm=method,blocks=len(group),**q))
    emit(RESULT/'front.csv',summary)
if __name__=='__main__':
    prepare()
    if sys.argv[1:] == ['retrieval']:retrieval()
    elif sys.argv[1:] == ['front']:front()
    else:raise SystemExit('retrieval | front')
