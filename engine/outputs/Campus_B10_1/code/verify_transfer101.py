"""Validate independent and supplementary tables without access to raw images or weights."""
from verify101 import D,R,load,digest,csvrows,eq
from collections import defaultdict
from itertools import product
def locked(name):
    spec=load(D/f'design/{name}.json')
    for k,h in spec['code'].items():assert digest(D/f'code/{k}.py')==h,k
    for k,h in spec.get('design',{}).items():assert digest(D/f'design/{k}.json')==h,k
    for k,h in spec.get('tables',{}).items():assert digest(R/k)==h,k
    return spec
def index(rows):return {(r['scene'],r['cutoff'],r['method']):r for r in rows}
def compare(left,right):
    for k in ('n','correct','correct5','rank1','rank5','mAP'):
        if left[k]=='' or right[k]=='':assert left[k]==right[k]
        else:eq(left[k],right[k])
def scope_map(extra):
    h=load(D/('design/extension_split.json' if extra else 'design/split.json'))['holdout']
    groups={k:[k] for k in h['pairs']};groups['overall']=list(h['pairs'])
    if extra:groups.update(h['categories'],**{k:[n for n,t in h['topology'].items() if t==k] for k in ['overlap','transit']})
    else:groups.update(known=['plaza','corridor'],unseen=['new34','new67'])
    return groups
def tables(folder,extra):
    groups=scope_map(extra)
    y=csvrows(folder/'summary.csv');lookup=index(y);assert len(lookup)==len(y)
    periods=csvrows(folder/'by_period.csv')
    detail=defaultdict(list)
    for r in periods:
        for key,items in groups.items():
            if r['scene'] in items:detail[key,r['cutoff'],r['method']].append(r)
    assert set(lookup)==set(detail)
    for (sg,th,name),item in lookup.items():
        parts=detail[sg,th,name];assert len(parts)==4*len(groups[sg])
        n=int(item['n'])
        assert n==sum(int(r['n']) for r in parts)
        for k in ('correct','correct5'):eq(item[k],sum(float(r[k]) for r in parts))
        if not n:
            assert not item['rank1'] and not item['mAP'];continue
        for k in ('rank1','rank5','mAP'):
            eq(item[k],sum(int(r['n'])*float(r[k] or 0.) for r in parts)/n)
        eq(item['rank1'],float(item['correct'])/n)
        eq(item['rank5'],float(item['correct5'])/n)
        if name=='motion' or name=='still' or name.startswith('shuffle'):
            ref='learned' if (sg,th,'learned') in lookup else 'routed'
            eq(item['correct5'],lookup[sg,th,ref]['correct5'])
    for p in csvrows(folder/'paired.csv'):
        key=(p['scene'],p['cutoff']);a=lookup[(*key,p['method'])];b=lookup[(*key,p['comparator'])]
        assert a['n']==b['n']==p['n']
        eq(p['delta_rank1'],float(a['rank1'])-float(b['rank1']))
        eq(p['delta_map'],float(a['mAP'])-float(b['mAP']))
        if p['method']!='shuffle_mean' and p['comparator']!='shuffle_mean':
            eq(float(p['wins'])-float(p['losses']),float(a['correct'])-float(b['correct']))
    g=folder/'gates.csv'
    if g.exists():
        for r in csvrows(g):
            assert int(r['proposals'])==sum(int(r[k]) for k in ['matches','conflicts','unresolved'])
            assert int(r['joint_found'])<=int(r['joint_people'])
    print('Table OK',folder.relative_to(D),len(y))
    return lookup
def check():
    if not __debug__:raise RuntimeError('Run without -O')
    a=load(R/'seal.json');b=load(R/'extension_seal.json');policy=locked('extension_policy');metric=locked('metric')
    assert policy['created']<a['completed']<b['completed']
    assert metric['created']<a['completed']
    assert digest(R/'metric_folds.csv')==metric['prior_tables']
    for name in ['selfmap','temporal_choice']:locked(name)
    assert digest(R/'extension_seal.json') and b['primary']==digest(D/'design/frozen.json')
    for rec,config,n,latest in [('selfmap','selfmap',16,a),('temporal','temporal_choice',32,a),('metric','metric',16,a),
                                 ('extension_metric','metric',24,b),('extension','extension_policy',24,b)]:
        z=load(R/(rec+'_seal.json'));assert z['completed']<=latest['completed']
        assert z['policy']==digest(D/f'design/{config}.json')
        assert len(z.get('reports',z.get('sources',[])))==n
    assert digest(D/'design/temporal_model.json')==load(D/'design/temporal_choice.json')['model']
    original=load(D/'design/split.json')['holdout'];extra=load(D/'design/extension_split.json')['holdout']
    for h,expected in [(original,8),(extra,12)]:
        assert len(sum(h['pairs'].values(),[]))==len(set(sum(h['pairs'].values(),[])))==expected
        assert len(h['test'])==4 and all(t-s==750 for s,t in h['test'].values())
    assert not set(sum(original['pairs'].values(),[]))&set(sum(extra['pairs'].values(),[]))
    intervals=[original['bootstrap'],*original['test'].values(),*extra['test'].values()]
    for i,(s,t) in enumerate(intervals):
        assert all(t<=u or v<=s for u,v in intervals[i+1:])
    assert sorted((q['clip'],q['scene']) for q in b['reports'])==sorted(product(extra['test'],extra['pairs']))
    auto=tables(R/'automatic',False);primary=index(csvrows(R/'new/summary.csv'))
    ext=tables(R/'extension',True)
    for sg,th,mode in auto:
        k='proposed' if mode=='routed' else mode
        if k in ['osnet','auto','appearance','reference','proposed']:compare(auto[sg,th,mode],primary[sg,th,k])
    for flag in (False,True):
        which=R/('extension_metric' if flag else 'metric')
        for mode in ['portable','calibrated']:
            alt=tables(which/mode,flag)
            for sg,th,m in alt:
                if m!='fixed':continue
                if flag:compare(alt[sg,th,m],ext[sg,th,'landmark' if mode=='portable' else 'routed'])
                elif mode=='portable':compare(alt[sg,th,m],auto[sg,th,'selected'])
                elif sg in ['new34','new67','unseen']:compare(alt[sg,th,m],primary[sg,th,'proposed'])
    for row in csvrows(R/'extension/pipeline.csv'):
        assert int(row['both'])<=int(row['either'])<=int(row['mapped'])<=int(row['gt_common'])
    for row in csvrows(R/'extension/coverage.csv'):
        assert 0<=int(row['wins'])<=int(row['actionable'])<=int(row['in5'])<=int(row['errors'])<=int(row['n'])
    src=csvrows(R/'extension/per_camera.csv')
    assert len(src)==48 and sum(int(q['frames']) for q in src)==36000
    assert sum(int(q['described']) for q in src)==sum(sum(r['gallery']) for r in b['reports'])
    base=csvrows(R/'new/continuity.csv')
    for z in csvrows(R/'new/temporal_summary.csv'):
        if z['method']!='B8':continue
        match=next(t for t in base if t['scene']==z['scene'] and t['method']=='B8')
        for k in ['idf1','mota']:eq(z[k],match[k+'_macro'])
        for k in ['continuous','windows','switches']:eq(z[k],match[k])
    print('PASS. Main and supplementary samples, predictions and figures cross-checked.')
if __name__=='__main__':check()
