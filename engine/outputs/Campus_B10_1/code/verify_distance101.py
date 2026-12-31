"""Independent arithmetic checks for the follow-up. Only Python's standard library is used."""
from pathlib import Path
import sys,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify101 import D,R,load,digest,eq,csvrows,subset
F=R/'distance'
def audit_replay():
    replay=load(R/'recomputed.json')
    assert len(replay['stages'])==14 and len(replay['regenerated'])==36
    assert all(digest(R/k)==v for k,v in replay['regenerated'].items())
    for part in ['new','history']:
        groups=csvrows(R/part/'vote_ambiguity.csv')
        summary=csvrows(R/part/'summary.csv')
        for row in subset(groups,kind='all'):
            scene=row['scene'];rows=[r for r in groups if r['scene']==scene and r['kind']!='all']
            for k in ('n','reference','quality_multi','auto','proposed'):
                eq(row[k],sum(int(r[k]) for r in rows))
                item=subset(summary,scene=scene,method='auto' if k=='n' else k,cutoff=.3)[0]
                eq(row[k],item['n' if k=='n' else 'correct'])
    print('Replay and observation vote checks passed')
def audit_sources():
    plan=load(D/'design/distance.json');policy=load(D/'design/distance_policy.json');seal=load(F/'seal.json')
    h=plan['holdout'];g=plan['training'];views=set(sum(h['pairs'].values(),[]))
    assert h['sequence']==1 and g['sequence']==2
    assert views&set(g['original']+g['small'])=={12,15,23,24} and len(views)==12
    a=load(D/'design/split.json')['holdout'];b=load(D/'design/extension_split.json')['holdout']
    for x,y in h['test'].values():
        assert y-x==360
        assert all(y<=c or x>=d for c,d in [a['bootstrap'],*a['test'].values(),*b['test'].values()])
    for k,hsh in policy['scripts'].items():assert digest(D/f'code/{k}.py')==hsh
    for k,hsh in policy['lockfiles'].items():assert digest(D/f'design/{k}.json')==hsh
    for k,hsh in policy['val'].items():assert digest(F/k)==hsh
    assert digest(F/'tracking_dev.csv')==policy['calibration']
    assert digest(D/'design/distance_policy.json')==seal['choice']
    assert digest(D/'design/distance.json')==seal['design']==policy['source']
    assert digest(F/'subset.json')==seal['samples']
    assert load(F/'subset.json')['frames']==12960+2918
    assert digest(F/'training.json')==policy['training']
    data=load(F/'training.json')
    assert data['sha256']==policy['weights'] and data['plan']==seal['design']
    assert data['started_from']==plan['original_detector']
    assert data['train']==digest(F/'training_data.csv') and data['logs']==digest(F/'epochs.csv')
    assert plan['created']<data['completed']<=policy['created']<=seal['completed']
    review=load(D/'design/review_policy.json')
    assert review['created']<policy['created']
    for k,v in review['tables'].items():assert digest(R/k)==v
    for k,n in [('train',1790),('val',488)]:
        rows=subset(csvrows(F/'training_data.csv'),split=k)
        assert len(rows)==10 and sum(int(r['images']) for r in rows)==n
    assert {(r['clip'],r['camera']) for r in seal['cameras']}=={(s,c) for c in views for s in h['test']}
    assert len(seal['cameras'])==36 and all(len(r['det'])==6 for r in seal['cameras'])
    assert {(r['arm'],r['clip'],r['scene']) for r in seal['pairs']}=={(a,s,k) for a in ['old','far','adaptive'] for k in h['pairs'] for s in h['test']}
    print('Training, independent cameras, staged selection and 54 frozen rankings verified')
    return {**{s:[s] for s in h['pairs']},**plan['scopes']}
def valid_ratio(v,x,n):
    if n:eq(v,x/n)
    else:assert v==''
def audit_curves(groups):
    for kind in ('detection','tracking'):
        det=kind=='detection';agg=csvrows(F/(kind+'.csv'));raw=csvrows(F/(kind+'_camera.csv'))
        # Size filtering only exists in the detection files. The tracker is always scored on all targets.
        whole=subset(raw,policy='all') if det else raw
        methods={'original','resolution','fine960','fine','adaptive','stock','stock960'} if det else {'old','common','far','adaptive'}
        assert len(whole)==36*len(methods)
        assert {x['method'] for x in whole}==methods
        assert len({(x['clip'],x['camera'],x['method']) for x in whole})==len(whole)
        if not det:assert all(x['policy']=='all' for x in agg)
        for r in agg:
            q=[x for x in raw if x['scene'] in groups[r['scene']] and x['method']==r['method'] and (not det or x['policy']==r['policy'])]
            assert len(q)==int(r['blocks'])
            for k in (['AP50','AP50_95'] if det else ['idf1','mota']):
                eq(statistics.mean(float(x[k]) for x in q),r[k])
            for k in (['gt','frames','tp','fp','fn'] if det else ['gt','frames','switches','misses','false','fm','windows','continuous','measured','same80','missed','changed']):
                assert sum(int(x[k]) for x in q)==int(r[k])
            if det:
                assert int(r['tp'])+int(r['fn'])==int(r['gt'])
                valid_ratio(r['recall'],int(r['tp']),int(r['gt']))
                valid_ratio(r['precision'],int(r['tp']),int(r['tp'])+int(r['fp']))
            else:
                assert 0<=int(r['measured'])<=int(r['continuous'])<=int(r['same80'])<=int(r['windows'])
                valid_ratio(r['actual'],int(r['measured']),int(r['windows']))
                valid_ratio(r['whole'],int(r['continuous']),int(r['windows']))
    for part in ('new','extension','distance'):
        for x in csvrows(R/part/'localization.csv'):
            assert int(x['gt'])==sum(int(x[k]) for k in ['high','low','loose','absent'])
            valid_ratio(x['chance35'],int(x['high']),int(x['gt']))
            valid_ratio(x['chance05'],int(x['high'])+int(x['low']),int(x['gt']))
    print('Verified detection curves, scale diagnostics and single-camera continuity')
def audit_ranking(groups):
    raw=csvrows(F/'person_blocks.csv');out=csvrows(F/'pipeline.csv')
    assert len(raw)==3*18*12*2 and len(out)==len(groups)*3*12*2
    data={(x['arm'],x['cutoff'],x['scene'],x['method']):x for x in out}
    for key,r in data.items():
        a,cut,s,m=key
        sub=[v for v in raw if v['arm']==a and v['cutoff']==cut and v['scene'] in groups[s] and v['method']==m]
        assert len(sub)==len(groups[s])*3
        for k in ['gt_common','mapped','either','both','tall','tall_hit']:
            assert int(r[k])==sum(int(x[k]) for x in sub)
        assert int(r['both'])<=int(r['either'])<=int(r['mapped'])<=int(r['gt_common'])
        valid_ratio(r['hit_rate'],int(r['either']),int(r['gt_common']))
    for r in csvrows(F/'pipeline_pairs.csv'):
        n=int(r['records']);s=r['scene']
        def lookup(spec):
            a,m=spec.split('/');return data[a,'0.3',s,m]
        first,second=lookup(r['method']),lookup(r['reference'])
        assert int(first['gt_common'])==int(second['gt_common'])==n
        assert int(r['wins'])-int(r['losses'])==int(first['either'])-int(second['either'])
        eq(r['delta'],(int(r['wins'])-int(r['losses']))/n)
    for a in ('old','far','adaptive'):
        scores=csvrows(F/a/'summary.csv');periods=csvrows(F/a/'by_period.csv')
        for x in scores:
            s=x['scene'];m=x['method'];cut=x['cutoff']
            rows=[r for r in periods if r['method']==m and r['cutoff']==cut and r['scene'] in groups[s]]
            assert len(rows)==len(groups[s])*3
            for k in ['n','correct','correct5']:eq(sum(float(r[k]) for r in rows),x[k])
            n=int(x['n'])
            if n:
                valid_ratio(x['rank1'],float(x['correct']),n)
                valid_ratio(x['rank5'],float(x['correct5']),n)
                eq(sum(float(r['mAP'] or 0.)*int(r['n']) for r in rows)/n,x['mAP'],2.e-6)
        for x in csvrows(F/a/'gates.csv'):
            assert int(x['proposals'])==sum(int(x[k]) for k in ['matches','conflicts','unresolved'])
            valid_ratio(x['precision_conservative'],int(x['matches']),int(x['proposals']))
    print('Verified all query, pair and co-presence denominators')
def check_distance():
    if not __debug__:raise RuntimeError('Run without -O')
    audit_replay()
    groups=audit_sources()
    audit_curves(groups)
    audit_ranking(groups)
    print('Distance follow-up PASS')
if __name__=='__main__':check_distance()
