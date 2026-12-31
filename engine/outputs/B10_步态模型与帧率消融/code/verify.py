"""Offline consistency checks for released B10 diagnostics. Standard library only."""
from pathlib import Path
import csv,json,hashlib,math
from collections import Counter
D=Path(__file__).resolve().parents[1]
E=D/'evidence'
def read(f):return json.loads(f.read_bytes())
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as a:return list(csv.DictReader(a))
def require(path,h):
    assert path.resolve().is_relative_to(D) and hashlib.sha256(path.read_bytes()).hexdigest()==h,path
def main():
    if not __debug__:raise RuntimeError('Use without optimization')
    if (D/'MANIFEST.json').exists():
        for k,v in read(D/'MANIFEST.json').items():require(D/k,v)
    lock=read(E/'input_lock.json')
    require(D/'design.json',lock['design']);require(E/'official_weights.json',lock['models'])
    for k,v in lock['code'].items():require(D/'code'/k,v)
    require(D/'code/probe_swin.py',read(E/'swin/model_check.json')['code'])
    summary=rows(E/'overview.csv')
    trials=0;integrations={};matches=set();models=set();totalrows=0
    for group in [E,E/'swin']:
        run=read(group/'predictions.json');require(D/'code/probe_scoring.py',run['code'])
        require(group/'feature_checks.csv',run['features'])
        data=rows(group/'outcomes.csv');totalrows+=len(data)
        key=lambda r:(r['cutoff'],r['phase'],r['model'],r['condition'])
        indexed={}
        for r in data:
            assert (int(r['rank0'])<=5)==(int(r['rank'])<=5)
            if r['active']=='0':assert r['rank']==r['rank0'] and r['change']=='0'
            if r['rank']=='1' and r['rank0']!='1':assert r['exchange']=='1'
            indexed.setdefault(key(r),[]).append(r)
        for item in rows(group/'end_to_end.csv'):
            vals=indexed[key(item)];trials+=1;models.add(item['model'])
            assert len(vals)==len(set(r['case'] for r in vals))==int(item['n'])
            assert sum(r['rank']=='1' for r in vals)==int(item['correct'])
            assert sum(r['rank0']=='1' for r in vals)==int(item['base'])
            assert abs(sum(float(r['ap']) for r in vals)/len(vals)-float(item['mAP']))<1.e-6
            if item['condition']=='full':
                expected={('0.3','retry'):75,('0.3','first'):73,('0.5','retry'):51,('0.5','first'):51}
                assert int(item['correct'])==expected[item['cutoff'],item['phase']]
                if item['cutoff']=='0.3' and item['phase']=='retry':
                    wins=tuple(sorted(r['case'] for r in vals if r['rank']=='1' and r['rank0']!='1'))
                    assert len(wins)==2 and sum(r['rank0']=='1' and r['rank']!='1' for r in vals)==0
                    matches.add(wins)
        for item in rows(group/'standalone.csv'):
            if item['subset']!='competitive':continue
            vals=[r for r in indexed[key(item)] if r['competitive']=='1']
            assert len(vals)==int(item['n']) and sum(r['standalone']=='1' for r in vals)==int(item['gait'])
            if item['cutoff']=='0.3' and item['phase']=='retry':
                assert len(vals)==73 and sum(r['same_gallery_base']=='1' for r in vals)==54
                integrations[item['model'],item['condition']]=int(item['gait'])
    assert len(matches)==1 and len(models)==len(summary)==5 and trials==240 and totalrows==22440
    for r in summary:
        a=lambda c:integrations[r['model'],c]
        assert a('full')==int(r['standalone_73'])==int(r['aligned_44'])+int(r['remaining_29'])
        assert sum(a('shuffle'+str(i)) for i in range(5))/5==float(r['standalone_shuffled'])
        assert (a('stride0')+a('stride1'))/2==float(r['stride'])
    assert len(rows(E/'audit_tracks.csv'))==135 and len(rows(E/'audit_scores.csv'))==73
    assert sum(r['joint_support80']=='1' for r in rows(E/'audit_scores.csv'))==44
    print('PASS | 5 checkpoints, 12 input variants, 2 window policies, 2 evaluation thresholds, 240 summaries, 22440 records.')
if __name__=='__main__':main()
