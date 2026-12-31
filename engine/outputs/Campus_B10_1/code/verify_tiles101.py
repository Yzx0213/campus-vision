"""Audit the last detector study from exported counts, using the standard library."""
import sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify101 import D,R,csvrows,subset,load,digest,eq
F=R/'tiles'
def avg(part,k):
    values=[float(q[k]) for q in part if q[k]!='']
    return statistics.mean(values) if values else None
def same(value,reference):
    if reference is None:assert value==''
    else:eq(value,reference)
def divide(a,b):return a/b if b else None
def preregistration():
    design=D/'design/tiles.json';rule=D/'design/tile_policy.json'
    spec=load(design);p=load(rule);h=spec['holdout']
    assert digest(D/'code/tile_data101.py')==spec['script']
    assert digest(design)==p['design'] and spec['created']<=p['created']
    for k,v in spec['frozen'].items():assert digest(D/f'design/{k}.json')==v
    for k,v in spec['prior'].items():assert digest(R/k)==v
    for k,v in p['sources'].items():assert digest(D/f'code/{k}.py')==v
    for k,v in p['development'].items():assert digest(F/k)==v
    tn=load(D/'design/distance.json')['training']
    old=set(tn['original']+tn['small']);seen=set(old);intervals=[load(D/'design/split.json')['holdout']['bootstrap']]
    for name in ('split','extension_split','distance','replication'):
        info=load(D/f'design/{name}.json')['holdout']
        intervals.extend(info['test'].values());seen.update(sum(info['pairs'].values(),[]))
    assert h['sequence']==1 and set(h['unseen'])==set(range(25))-seen=={1,5,22}
    assert not old.intersection(sum(h['pairs'].values(),[]))
    assert len(set(sum(h['pairs'].values(),[])))==10
    for a,b in h['test'].values():
        assert b-a==200 and all(b+30<=i or a>=j+30 for i,j in intervals)
        intervals.append((a,b))
    dev=csvrows(F/'development.csv');data=csvrows(F/'development_camera.csv')
    assert len(dev)==6 and {r['method'] for r in dev}=={'base','tile','stock','dual','blend','triple'}
    assert len(data)==84
    for q in dev:
        rows=subset(data,method=q['method']);a=subset(rows,phase='val');b=subset(rows,phase='calibration')
        assert len(a)==10 and len(b)==4
        assert sum(int(z['frames']) for z in a)==488 and sum(int(z['frames']) for z in b)==640
        assert {int(z['camera']) for z in a}==old and {int(z['camera']) for z in b}==set(tn['calibration'])
        eq(q['seconds'],sum(float(z['seconds']) for z in rows))
        score=0.
        for group,weight in [('added',.8),('known',.2)]:
            raw=subset(a,group=group)
            assert {int(z['camera']) for z in raw}==set(tn['small' if group=='added' else 'original'])
            ap=avg(raw,'AP50');ap95=avg(raw,'AP50_95');small=avg(raw,'small_ap')
            eq(q[group],ap)
            if group=='added':same(q['small'],small)
            score+=weight*(.5*ap+.2*ap95+.30*(ap if small is None else small))
        eq(score,q['detection']);eq(q['idf1'],avg(b,'idf1'));eq(q['mota'],avg(b,'mota'))
        eq(q['score'],.6*score+.25*avg(b,'idf1')+.15*avg(b,'mota'))
    base,=subset(dev,method='base')
    alts=[v for v in dev if v['method']!='base']
    hi=max(float(v['score']) for v in alts)
    chosen=min((v for v in alts if float(v['score'])>=hi-.002),key=lambda v:float(v['seconds']))
    assert p['method']==chosen['method'] and p['tracker']=='lenient'
    for k,col in [('score_delta','score'),('IDF1_delta','idf1')]:eq(p[k],float(chosen[col])-float(base[col]))
    assert p['eligible']==(p['score_delta']>=.005 and p['IDF1_delta']>=-.005)
    print('Verified image split, six development alternatives and the selection decision')
    return h,p
def check_tiles():
    h,p=preregistration();z=load(F/'seal.json');receipt=load(F/'receipt.json')
    sample=load(F/'subset.json');arms=['base',p['method']]
    assert z['policy']==digest(D/'design/tile_policy.json') and p['design']==sample['plan']==z['plan']
    assert z['subset']==digest(F/'subset.json') and receipt['seal']==digest(F/'seal.json')
    assert max(sample['completed'],p['created'])<=z['completed']<=receipt['done']
    assert z['arms']==arms and receipt['method']==p['method']
    for k,v in receipt['tables'].items():assert digest(F/k)==v
    cams=h['unseen']+sum(h['pairs'].values(),[])
    assert sample['count']==sum(q['frames'] for q in sample['records'])==7800
    assert {(q['camera'],q['clip'],q['frames']) for q in sample['records']}=={(c,s,200) for c in cams for s in h['test']}
    assert len(z['cameras'])==78 and len(z['pairs'])==30
    assert {(r['camera'],r['clip'],r['arm']) for r in z['cameras']}=={(c,s,m) for c in cams for s in h['test'] for m in arms}
    assert {(r['scene'],r['clip'],r['arm']) for r in z['pairs']}=={(g,s,m) for g in h['pairs'] for s in h['test'] for m in arms}
    for x in z['cameras']:assert ('osnet' in x)==(x['camera'] not in h['unseen'])
    raw=csvrows(F/'camera_blocks.csv');front=csvrows(F/'front.csv')
    assert len(raw)==78 and len(front)==30
    assert {(int(r['camera']),r['clip'],r['arm']) for r in raw}=={(c,s,m) for c in cams for s in h['test'] for m in arms}
    for q in raw:
        assert q['scope']==('fresh' if int(q['camera']) in h['unseen'] else 'pairs')
        assert int(q['frames'])==200 and int(q['gt'])==int(q['fn'])+int(q['tp'])
        assert int(q['windows'])>=int(q['continuous'])>=int(q['measured'])>=0
        assert 0<=float(q['AP50_95'])<=float(q['AP50'])+.0001<=1.0001
        assert (int(q['small_gt'])==0)==(q['small_ap']=='')
    for q in front:
        sub=[r for r in subset(raw,scope=q['scope'],arm=q['arm']) if q['camera'] in [r['camera'],'all']]
        assert len(sub)==int(q['blocks']) and len(sub)>0
        for k in ('AP50','AP50_95','small_ap','idf1','mota'):same(q[k],avg(sub,k))
        for k in ('frames','gt','tp','fp','fn','misses','false','switches','windows','continuous','measured','seconds','small_gt'):
            eq(q[k],sum(float(r[k]) for r in sub))
        tp=int(q['tp']);gt=int(q['gt'])
        same(q['recall'],divide(tp,gt));same(q['precision'],divide(tp,tp+int(q['fp'])))
        same(q['switches_per_k'],divide(1000*int(q['switches']),gt-int(q['misses'])))
    details=csvrows(F/'pair_blocks.csv');totals=csvrows(F/'pipeline.csv');paired=csvrows(F/'paired.csv')
    assert (len(details),len(totals),len(paired))==(60,24,12)
    for q in details+totals:
        assert int(q['common'])>=int(q['mapped'])>=int(q['either'])>=int(q['both'])>=0
        assert int(q['queries'])>=int(q['correct5'])>=int(q['correct'])>=int(q['either'])
        assert int(q['queries'])>=2*int(q['mapped']) and float(q['ap_sum'])<=int(q['queries'])+.0001
    for q in totals:
        sub=[r for r in subset(details,arm=q['arm'],cutoff=q['cutoff']) if q['scene'] in ('all',r['scene'])]
        assert len(sub)==(15 if q['scene']=='all' else 3)
        for k in ('common','mapped','either','both','queries','correct','correct5','ap_sum'):eq(q[k],sum(float(r[k]) for r in sub))
        for a,b,c in [('rank1','correct','queries'),('rank5','correct5','queries'),('mAP','ap_sum','queries'),('hit_rate','either','common')]:
            same(q[a],divide(float(q[b]),int(q[c])))
    for q in paired:
        a,b=[subset(totals,scene=q['scene'],arm=m,cutoff=q['cutoff'])[0] for m in arms]
        assert a['common']==q['common']==b['common']
        assert int(q['wins'])-int(q['losses'])==int(b['either'])-int(a['either'])
        same(q['delta'],divide(int(q['wins'])-int(q['losses']),int(q['common'])))
        if q['common']!='0':assert -1<=float(q['low'])<=float(q['high'])<=1
    def gain(rows,key,**attrs):
        x,y=[subset(rows,arm=m,**attrs)[0] for m in arms]
        return float(y[key])-float(x[key])
    eq(receipt['fresh_ap50_gain'],gain(front,'AP50',scope='fresh',camera='all'))
    eq(receipt['pair_idf1_gain'],gain(front,'idf1',scope='pairs',camera='all'))
    eq(receipt['extra_hits'],gain(totals,'either',scene='all',cutoff=.3))
    assert receipt['dev_ok']==p['eligible']
    assert receipt['optional']==(p['eligible'] and receipt['fresh_ap50_gain']>0 and receipt['pair_idf1_gain']>=0 and receipt['extra_hits']>=0)
    print('Verified the three-camera transfer test, ten-camera follow-up, tracking and joint retrieval statistics')
if __name__=='__main__':
    if 'dev' in sys.argv:preregistration()
    else:check_tiles()
