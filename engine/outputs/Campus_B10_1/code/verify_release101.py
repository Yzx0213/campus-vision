"""Final cross-check for preserved project checkpoints, peer review scope and software exports."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify101 import D,R,load,digest,eq,csvrows,subset
def window_checks():
    root=R/'window_ablation';plan=D/'design/window_ablation.json'
    design=load(plan)
    for k,v in design['code'].items():assert digest(D/f'code/{k}.py')==v
    cols=['queries','comparable','changed','scored','paired','active','correctable','base','correct','gains','losses']
    for phase,nb,ng in [('extension',24,7),('distance',12,5),('repeat',24,4)]:
        record=load(root/f'{phase}.json')
        assert record['policy']==digest(plan)
        seal=R/'extension_seal.json' if phase=='extension' else R/phase/'seal.json'
        assert record['predictions']==digest(seal)
        if phase!='extension':assert design['created']<=load(seal)['completed']
        for n,h in record['files'].items():assert digest(root/n)==h
        raw=csvrows(root/f'{phase}_blocks.csv');rows=csvrows(root/f'{phase}.csv')
        assert len(raw)==nb*12 and len(rows)==ng*12
        assert {x['policy'] for x in raw}==set(design['versions'])
        for x in raw+rows:
            for k in cols:assert int(x[k])>=0
            assert int(x['queries'])>=int(x['comparable'])>=int(x['changed'])>=int(x['gains'])+int(x['losses'])
            assert int(x['scored'])<=int(x['queries']) and int(x['active'])<=int(x['comparable'])
            assert int(x['scored'])>=max(int(x['base']),int(x['correct']),int(x['paired']),int(x['active']))
            assert min(int(x['paired']),int(x['active']))>=int(x['correctable'])>=int(x['gains'])
            eq(int(x['correct'])-int(x['base']),int(x['gains'])-int(x['losses']))
        for x in rows:
            tag=x['scene'];arm=x['arm'];cut=x['cutoff']
            parts=subset(raw,arm=arm,cutoff=cut,policy=x['policy'])
            if tag not in ('overall','unseen'):parts=subset(parts,scene=tag)
            assert len(parts)==int(x['blocks'])
            for c in cols:eq(x[c],sum(int(r[c]) for r in parts))
            s=phase if phase=='extension' else phase+'/'+arm
            rr=subset(csvrows(R/s/'summary.csv'),cutoff=cut,scene=tag)
            base=subset(rr,method='routed')[0]
            eq(x['scored'],base['n']);eq(x['base'],base['correct'] or 0)
            if x['policy']=='multi':
                eq(x['correct'],subset(rr,method='motion')[0]['correct'] or 0)
                plain=subset(rows,scene=tag,arm=arm,cutoff=cut,policy='uniform')[0]
                for c in ('active','paired','comparable','scored','correctable'):eq(x[c],plain[c])
    print('Checked six window and weighting variants across 60 camera-pair, period and detector combinations')
def paper_trail():
    p=load(R/'previous_review.json')
    assert p['verified_equal'] and p['verified_cases']==52 and p['verified_positive']==25 and p['verified_negative']==27
    assert p['subsequent_cases']==p['subsequent_pending']==57 and digest(R/'previous_review.csv')==p['csv_sha256']
    rows=csvrows(R/'previous_review.csv')
    assert len(rows)==6
    for x in rows:
        a,b,c=(int(x[k]) for k in ['selected','correct','positives'])
        eq(x['missed'],c-b);eq(x['different'],a-b)
        eq(x['precision'],b/a);eq(x['pool_recall'],b/c);eq(x['pool_f1'],2*b/(a+c))
    print('Checked original plaza review and independent B7 template status')
def demos():
    info=load(R/'demo_verification.json')
    assert not info['fail'] and set(info['runs'])=={'reference','detail','adaptive','epipolar','trained','portable','auto','selfmap'}
    for name,r in info['runs'].items():
        folder=D/'demo'
        if name!='reference':folder/=name
        meta=load(folder/'summary.json')
        assert r['mode']==meta['mode'] and r['frames']==meta['frames']==360 and r['cameras']==2
        assert r['tracks']==meta['track_counts'] and r['priority']==meta['paired_candidates']
        assert r['searchable']==meta['eligible'] and all(r['same_as_shipped'].values())
        assert r['detector']==meta.get('detector','standard')
        if name in ['trained','portable']:assert r['ranking']==meta['ranking']=='trained'
        assert set(r['hashes'])=={'trajectories.csv','candidates.csv','regions.csv'}
        for k,ref in r['hashes'].items():assert digest(folder/k)==ref
        if name not in ['reference','auto','selfmap']:eq(r['seconds'],sum(meta['seconds_by_step'].values()))
    for f in (D/'demo').rglob('*.html'):
        page=f.read_text(encoding='utf8')
        assert 'assembleJourneys(' in page and 'exportJourney' in page and '__JOURNEY_CODE__' not in page
        assert 'collectInput(' in page and 'exportQuality' in page and '__INPUT_CHECK__' not in page
    z=load(R/'full_replay.json')
    assert len(z['stages'])==26 and len(z['regenerated'])==61 and len(z['inputs'])==9
    assert not set(z['inputs']).intersection(z['regenerated'])
    for f,v in {**z['regenerated'],**z['inputs']}.items():assert digest(R/f)==v
    print('Checked real deployment runs and anonymous replay pages')
def release():
    if not __debug__:raise RuntimeError('Use default Python assertions')
    paper_trail();window_checks();demos()
if __name__=='__main__':release()
