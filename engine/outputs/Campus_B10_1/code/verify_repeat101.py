"""Offline replication audit. No SCOUT data, weights or extra packages required."""
import sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify101 import D,R,load,digest,csvrows,eq,subset
F=R/'repeat'
def sources():
    policy=D/'design/replication_policy.json';plan=D/'design/replication.json'
    a=load(plan);b=load(policy);h=a['holdout'];z=load(F/'seal.json');data=load(F/'subset.json')
    assert z['policy']==digest(policy) and b['choice']==digest(D/'design/distance_policy.json')
    assert b['design']==data['plan']==digest(plan) and b['subset']==digest(F/'subset.json')
    assert a['created']<=data['completed']<=b['created']<=z['completed']
    assert a['created']>=load(R/'extension_seal.json')['completed']
    assert a['saved']['extension']==digest(R/'extension/summary.csv') and a['saved']['extension_people']==digest(R/'extension/pipeline.csv')
    assert a['saved']['metric']==digest(D/'design/metric.json') and a['saved']['code']==digest(D/'code/repeat_data101.py')
    for k,d in b['scripts'].items():assert digest(D/f'code/{k}.py')==d
    q=load(D/'design/distance.json');cameras=sum(h['pairs'].values(),[])
    assert h['sequence']==1 and h['pairs']=={'turn13':[13,14],'road20':[20,21]}
    assert set(cameras)&set(q['training']['original']+q['training']['small'])=={14}
    assert b['original']==q['original_detector'] and b['trained']==load(F.parent/'distance/training.json')['sha256']
    times=[load(D/'design/split.json')['holdout']['bootstrap']]
    for name in ['split','extension_split','distance']:times+=list(load(D/f'design/{name}.json')['holdout']['test'].values())
    for x,y in h['test'].values():
        assert all(y<=l or x>=u for l,u in times)
        times.append([x,y])
    assert data['count']==sum(v['frames'] for v in data['records'])==9760
    assert {(a['clip'],a['camera'],a['frames']) for a in data['records']}=={(s,c,y-x) for s,(x,y) in h['test'].items() for c in cameras}
    assert len(data['records'])==24 and len(z['pairs'])==24 and len(z['cameras'])==48
    assert {(r['clip'],r['scene'],r['arm']) for r in z['pairs']}=={(s,k,arm) for s in h['test'] for k in h['pairs'] for arm in ['old','far']}
    assert {(r['clip'],r['camera'],r['arm']) for r in z['cameras']}=={(s,c,arm) for s in h['test'] for c in cameras for arm in ['old','far']}
    print('Verified replication plan, sample hashes, dates and disjoint periods')
def funnel(folder,n):
    chunks=csvrows(folder/'funnel_periods.csv')
    rank=csvrows(folder/'pipeline.csv')
    for x in csvrows(folder/'funnel.csv'):
        arm=x['arm'];sg=x['scene'];cut=x['cutoff']
        rows=subset(chunks,scene=sg,arm=arm,cutoff=cut)
        assert len(rows)==int(x['periods'])==n
        for k in rows[0]:
            if k not in ('arm','scene','clip','cutoff'):assert int(x[k])==sum(int(r[k]) for r in rows)
        for key in ['ten','peak50','tall','box','boxes10','track','mapped']:
            assert int(x[key+'_joint'])<=min(int(x[key+'_a']),int(x[key+'_b']))<=int(x['present_joint'])
        assert int(x['mapped_joint'])<=int(x['track_joint'])
        p=subset(rank,scene=sg,cutoff=cut,method='routed',**({'arm':arm} if folder==F else {}))
        assert len(p)==1 and p[0]['gt_common']==x['present_joint'] and p[0]['mapped']==x['mapped_joint']
def scores():
    funnel(F,6);funnel(R/'extension',4)
    front=csvrows(F/'front_blocks.csv');assert len(front)==48
    for x in csvrows(F/'front.csv'):
        rows=subset(front,scene=x['scene'],arm=x['arm'])
        if x['camera']!='both':rows=subset(rows,camera=x['camera'])
        assert len(rows)==int(x['blocks'])
        for k in ['gt','frames','tp','fp','fn','misses','false','switches']:eq(x[k],sum(int(r[k]) for r in rows))
        for k in ['AP50','AP50_95','idf1','mota']:eq(x[k],statistics.mean(float(r[k]) for r in rows))
    blocks=csvrows(F/'person_blocks.csv');pipes=csvrows(F/'pipeline.csv')
    assert len(pipes)==96
    for a in pipes:
        match=subset(blocks,**{k:a[k] for k in ('scene','arm','method','cutoff')})
        assert len(match)==6
        for key in ['gt_common','mapped','either','both','tall','tall_hit']:eq(a[key],sum(int(r[key]) for r in match))
        assert int(a['both'])<=int(a['either'])<=int(a['mapped'])<=int(a['gt_common'])
    for arm in ['old','far']:
        values=csvrows(F/arm/'summary.csv');detail=csvrows(F/arm/'by_period.csv')
        for x in values:
            query=dict(cutoff=x['cutoff'],scene=x['scene']);m=x['method']
            parts=subset(detail,method=m,**query)
            assert len(parts)==6
            for k in ['n','correct','correct5']:eq(x[k],sum(float(r[k]) for r in parts))
            n=int(x['n'])
            for k in ['rank1','rank5','mAP']:
                if n:eq(x[k],sum(int(r['n'])*float(r[k] or 0) for r in parts)/n)
                else:assert not x[k]
            if m in ['motion','still','shuffle_mean','trained_motion','free_motion']:
                ref={'trained_motion':'learned','free_motion':'learned_free'}.get(m,'routed')
                eq(x['correct5'],subset(values,method=ref,**query)[0]['correct5'])
        for x in csvrows(F/arm/'paired.csv'):
            a,b=[subset(values,scene=x['scene'],cutoff=x['cutoff'],method=x[k])[0] for k in ('method','comparator')]
            assert a['n']==x['n']==b['n']
            eq(x['delta_rank1'],float(a['rank1'])-float(b['rank1']))
            if x['comparator']!='shuffle_mean':eq(int(x['wins'])-int(x['losses']),float(a['correct'])-float(b['correct']))
    print('Verified six-period denominators and conditional vs joint hits')
def adapter():
    a=load(R/'adapter_verification.json')
    assert a['errors']==0 and a['pairs']==len(a['blocks'])==40 and a['matrices']==1184
    assert sum(r['tracks'][0]*r['tracks'][1]*(36 if r['clip'].startswith('X') else 20) for r in a['blocks'])==a['entries']
    for k,h in a['code'].items():assert digest(D/f'code/{k}.py')==h
    for k,h in a['seals'].items():assert digest(R/k)==h
    print('Verified adapter replay receipt')
def cohorts():
    cfg=load(D/'design/cohorts.json');m=load(R/'cohort_check.json')
    assert m['plan']==digest(D/'design/cohorts.json') and m['sha256']==digest(R/'cohorts.csv')
    assert cfg['code']==digest(D/'code/cohort101.py')
    for n,h in cfg['files'].items():assert digest(D/f'design/{n}.json')==h
    for group in ('distance','repeat'):assert cfg['created']<load(R/group/'seal.json')['completed']<=m['completed']
    rows=csvrows(R/'cohorts.csv');assert len(rows)==m['rows']==384
    for q in subset(rows,group='all'):
        a,k,c,s=(q[n] for n in ['phase','arm','cutoff','scene'])
        terms={r['group']:r for r in subset(rows,phase=a,arm=k,cutoff=c,scene=s)}
        assert len(terms)==6
        assert int(terms['unseen_code']['n'])<=int(terms['fresh_query']['n'])<=int(terms['fresh_pair']['n'])
        for field in ['n','base','gait','shuffled','still','osnet','learned','trained_motion','portable','free_motion']:
            eq(q[field],sum(float(terms[t][field]) for t in ['fresh_pair','repeat_pair']))
        for r in terms.values():
            assert 0<=int(r['identities'])<=int(r['n'])
            eq(int(r['gait_wins'])-int(r['gait_losses']),float(r['gait'])-float(r['base']))
            eq(int(r['trained_motion_wins'])-int(r['trained_motion_losses']),float(r['trained_motion'])-float(r['learned']))
        if s=='overall':
            same=subset(rows,phase=a,arm=k,cutoff=c,group='all')
            for field in ['base','gait','n']:eq(q[field],sum(float(t[field]) for t in same if t['scene']!='overall'))
        else:
            folder={'main':'new','extension':'extension'}.get(a,a+'/'+k)
            base=csvrows(R/f'{folder}/summary.csv')
            method='proposed' if a=='main' else 'routed'
            for f,x in [('base',method),('gait','quality_multi' if a=='main' else 'motion'),('still','still'),('shuffled','shuffle_mean')]:
                ref=subset(base,scene=s,method=x,cutoff=c)[0];eq(ref['correct'],q[f]);eq(q['n'],ref['n'])
    print('Verified first-query and previous-identity sensitivity checks')
def opportunities():
    a=load(F/'diagnosis.json')
    assert a['code']==digest(D/'code/turn_diagnosis101.py')
    assert set(a['files'])=={'seal.json','funnel.csv','opportunities.csv','iou_sensitivity.csv'}
    for f,h in a['files'].items():assert digest(F/f)==h
    sides=csvrows(F/'opportunities.csv');joint=csvrows(F/'iou_sensitivity.csv')
    assert len(sides)==8 and len(joint)==32
    for r in csvrows(F/'funnel.csv'):
        group=dict(scene=r['scene'],arm=r['arm'])
        for c,k in zip(([13,14] if r['scene']=='turn13' else [20,21]),'ab'):
            z,=subset(sides,camera=str(c),**group)
            b={key:int(x) for key,x in z.items() if key not in group}
            assert b['n']==b['low']+b['near']+b['hit']
            assert b['any']==int(r['box_'+k]) and b['ten']==int(r['boxes10_'+k])
            assert b['ten']<=b['ten_near']<=int(r['present_joint'])
            assert 0<=b['hit_no_track']<=b['hit'] and b['hit']-b['hit_no_track']<=b['track_possible']
            for cat in ['tall','border','crowd']:assert 0<=b[cat+'_hits']<=min(b['hit'],b[cat])
        for t in ['0.3','0.4','0.5','0.6']:
            x,=subset(joint,cutoff=r['cutoff'],iou=t,**group)
            assert x['common']==r['present_joint']
            assert 0<=int(x['both'])<=min(int(x['a']),int(x['b']))<=int(x['common'])
            if t=='0.5':assert [x[k] for k in ('a','b','both')]==[r['mapped_'+k] for k in ('a','b','joint')]
    print('Verified detection opportunity and IoU sensitivity tables against the original funnel')
def check_repeat():
    if not __debug__:raise RuntimeError('Run without -O')
    sources();scores();adapter();opportunities()
if __name__=='__main__':check_repeat()
