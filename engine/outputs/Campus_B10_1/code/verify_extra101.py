"""Check timing, detection, and local review data using the Python standard library."""
from verify101 import D,R,load,digest,csvrows,eq
from verify_transfer101 import tables,compare,index
from statistics import mean
import json,itertools,math,re
def clock():
    config=D/'design/stress.json';spec=load(config)
    for k,h in spec['code'].items():assert digest(D/f'code/{k}.py')==h,k
    for k,h in spec['design'].items():assert digest(D/f'design/{k}.json')==h,k
    for k,h in spec['tables'].items():assert digest(R/f'{k}.csv')==h,k
    for prefix,n in [('',16),('extension_',24)]:
        receipt=load(R/(prefix+'stress_seal.json'));main=load(R/(prefix+'seal.json'))
        assert receipt['policy']==digest(config) and spec['created']<=receipt['completed']<=main['completed']
        assert n==len(receipt['reports'])==len({(r['clip'],r['scene']) for r in receipt['reports']})
        scores=tables(R/(prefix+'stress'),bool(prefix))
        for m,kind in [('portable','portable'),('physical','calibrated')]:
            expected=index(csvrows(R/(prefix+'metric')/kind/'summary.csv'))
            for (sg,th,key),r in expected.items():
                if key!='fixed':continue
                compare(scores[sg,th,m+'_base'],r)
                for shift in spec['timing'].values():assert scores[sg,th,m+'_'+shift]['n']==r['n']
                if spec['scales'][m]==0:compare(scores[sg,th,m+'_selected'],r)
    print('PASS. Synchronous references and four offset controls.')
def curves():
    for part,n in [('new',32),('extension',48)]:
        rr=csvrows(R/(part+'_curve_run.csv'));assert len(rr)==n
        cases={(r['clip'],r['camera']) for r in rr};assert len(cases)==n
        entries=csvrows(R/(part+'_curve.csv'))
        assert len(entries)==2*n
        ss=csvrows(R/(part+'_curve_summary.csv'))
        for policy in ('all','h50'):
            a=[r for r in entries if r['policy']==policy]
            assert {(r['clip'],r['camera']) for r in a}==cases
            record=next(r for r in ss if r['scene']=='overall' and r['policy']==policy)
            assert int(record['frames'])==n*750
            for k in ['AP50','AP50_95']:
                eq(record[k],mean(float(r[k]) for r in a))
                assert all(0<=float(r[k])<=1 for r in a)
            for r in a:assert float(r['AP50_95'])<=float(r['AP50'])+1.e-5
        print('PASS. Detection curves',part,'exact threshold matches',sum(r['exact_match']=='True' for r in rr),'of',n)
    q=next(r for r in csvrows(R/'history_curve_summary.csv') if r['scene']=='overall' and r['policy']=='h50')
    a=load(R/'legacy.json')['detection'][-1]
    for k in ['AP50','AP50_95']:eq(q[k],a[k])
def review():
    from rebuild101 import traces_from_export,occupancy
    folders=['demo','demo/auto','demo/selfmap','demo/epipolar','demo/detail','demo/adaptive','demo/trained','demo/portable']
    for folder in folders:
        u=D/folder
        meta=load(u/'summary.json');uid=csvrows(u/'trajectories.csv');candidates=csvrows(u/'candidates.csv')
        html=(u/'index.html').read_text(encoding='utf-8')
        data=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        assert data['meta']==meta and len(candidates)==len(data['proposals'])
        assert meta['seconds']==36 and meta['frames']==360
        assert meta['mode']=={'demo':'overlap','demo/auto':'auto','demo/selfmap':'selfmap','demo/epipolar':'epipolar','demo/detail':'epipolar','demo/adaptive':'epipolar','demo/trained':'overlap','demo/portable':'auto'}[folder]
        if folder in ('demo/trained','demo/portable'):
            assert meta['ranking']=='trained' and meta['gait']=='rerank' and meta['detector']=='detail'
            assert all(a['display']==a['gait'] for a in candidates)
        _,rebuilt,tracks=traces_from_export(u)
        assert rebuilt==data['proposals'] and tracks==data['tracks']
        assert occupancy(tracks,meta['frames'],meta['sample_rate'])[0]==data['zones']
        assert 'http://' not in html and 'https://' not in html and 'file:///' not in html
        names={k['id'] for k in data['tracks']};assert len(names)==sum(meta['track_counts'])
        assert all(re.fullmatch(r'[AB][0-9]+',k) for k in names)
        assert all(u.joinpath(f).is_file() for f in ['regions.csv','summary.json','trajectories.csv','candidates.csv'])
        assert {r['track'] for r in uid}==names and len(uid)==sum(len(r['points']) for r in data['tracks'])
        assert all(all(v in names for v in [a['query'],a['display'],a['base'],a['gait'],*a['candidates'].split()]) for a in candidates)
        assert sum(r['recommended'] for r in data['proposals'])==2*meta['paired_candidates']
        regions=csvrows(u/'regions.csv');assert len(regions)==20
        for i in range(2):
            ids='AB'[i]
            observed=sum(r['camera']==ids and int(r['interpolated'])==0 for r in uid)
            occ=data['zones'][i]['occupancy'];assert len(occ)==10 and len(occ[9])==meta['frames']
            assert sum(occ[9])==observed and all(sum(line[:9])==line[9] for line in zip(*occ))
            for j in range(10):
                r=next(z for z in regions if z['camera']==ids and z['zone']==('all' if j==9 else str(j+1)))
                eq(max(occ[j]),r['max_occupancy']);eq(round(sum(occ[j])/meta['sample_rate'],3),r['track_seconds'])
        print('PASS. Anonymous review',folder,len(names),'tracks,',len(candidates),'query rows.')
def check_all():
    clock();curves();review()
if __name__=='__main__':check_all()
