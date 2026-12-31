"""Numerical reconstruction of the extra ID-switch analysis, no PyTorch or SCOUT needed."""
from verify101 import R,D,load,csvrows,digest,subset,eq
import steadytrack101 as tracker
def switches(parts=('calibration','distance','repeat')):
    folder=R/'switch_check'
    plan=D/'design/switches.json';policy=D/'design/switch_choice.json'
    meta=load(plan);chosen=load(policy)
    assert digest(D/'code/steadytrack101.py')==meta['code'] and tracker.settings()==meta['definitions']
    assert digest(D/'design/distance_policy.json')==meta['original']
    assert digest(R/'distance/tracking.csv')==meta['input'] and digest(D/'design/replication.json')==meta['replication']
    assert digest(D/'code/switch_probe101.py')==chosen['code'] and digest(plan)==chosen['plan']
    assert digest(folder/'calibration.csv')==chosen['selection']
    assert digest(folder/'calibration_views.csv')==chosen['records']
    assert digest(folder/'calibration_seal.json')==chosen['predictions']
    if 'repeat' in parts:
        assert meta['created']<=chosen['created']<=load(R/'repeat/seal.json')['completed']
    for phase in parts:
        groups={'overall':None}
        if phase=='repeat':groups.update(road20=['road20'],turn13=['turn13'])
        if phase=='distance':groups.update(known=['plaza','corridor'],unseen=['new34','new67','sibling','oblique'])
        methods=list(meta['definitions']) if phase=='calibration' else ['lenient',chosen['method']]
        file=folder/(phase+'.csv');rawfile=folder/(phase+'_views.csv');seal=folder/(phase+'_seal.json')
        done=load(seal)
        assert done['definition']==digest(plan if phase=='calibration' else policy)
        if phase!='calibration':
            control=load(folder/(phase+'_check.json'))
            assert control['parent']==digest(R/phase/'seal.json') and control['choice']==digest(policy)
            assert control['views']==digest(rawfile) and control['summary']==digest(file) and control['seal']==digest(seal)
        rows=csvrows(file);raw=csvrows(rawfile)
        assert len(done['files'])=={'calibration':4,'distance':36,'repeat':24}[phase]
        assert len(rows)==len(methods)*len(groups) and len(raw)==len(done['files'])*len(methods)
        for entry in done['files']:
            by_view=subset(raw,clip=entry['clip'],camera=entry['camera'])
            assert {t['method'] for t in by_view}==set(methods)==set(entry['predictions'])
            for k in ['frames','gt','windows']:
                assert len({r[k] for r in by_view})==1
            for t in by_view:
                assert int(t['measured'])<=int(t['continuous'])<=int(t['same80'])<=int(t['windows'])
        summaries=[]
        for scope,scenes in groups.items():
            for method in methods:
                active=[r for r in raw if r['method']==method and (not scenes or r['scene'] in scenes)]
                totals=tracker.group(active)
                row,=subset(rows,scope=scope,method=method)
                assert int(row['blocks'])==len(active)
                for k,v in totals.items():eq(row[k],v)
                if phase=='calibration':summaries.append(dict(method=method,**totals))
                elif phase=='distance' and method=='lenient':
                    x,=subset(csvrows(R/'distance/tracking.csv'),scene=scope,method='far')
                    for k in ['idf1','mota','switches','misses','false','gt','continuous','measured','windows','switches_per_k']:eq(x[k],totals[k])
        if phase=='calibration':
            name,passed,labels=tracker.decide(summaries)
            assert name==chosen['method'] and passed==chosen['passed']
            for l in labels:
                target,=subset(rows,method=l['method'])
                eq(l['objective'],target['objective'])
                for k in ('eligible','switch_goal'):assert str(l[k])==target[k]
        print('Verified switch rate and continuity:',phase,len(raw))
if __name__=='__main__':switches()
