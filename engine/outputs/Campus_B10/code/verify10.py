"""Independent audit of exported B10 results. Requires only Python 3.12 standard library."""
from pathlib import Path
import csv, hashlib, json, math, statistics, os
from collections import Counter
P=Path(__file__).resolve().parents[1]
R=P/"results"
def h(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def match(p,value):
    if h(p)!=value:raise ValueError("checksum mismatch "+p.name)
def table(name):
    with (R/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def read(p):return json.loads(p.read_bytes())
def close(a,b,tol=1.e-7):
    if not math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0.):raise ValueError((a,b))
def audit():
    if not __debug__:raise RuntimeError("Run without -O")
    lock=read(P/'frozen.json')
    for name,sha in lock['files'].items():match(P/name,sha)
    seal=read(R/'predictions_sealed.json');scores=read(R/'verified.json')
    match(P/'frozen.json',seal['lock'])
    match(R/'inference_eval.csv',seal['prediction_list'])
    match(R/'predictions_sealed.json',scores['prediction_seal'])
    match(P/'code/score10.py',scores['scoring_code'])
    for name,digest in scores['sha'].items():match(R/name,digest)
    assert seal['count']==scores['baseline_rows_checked']==40 and lock['start']<=seal['at']<=scores['at']
    print('Frozen inputs and source hashes OK.',len(lock['files']),'locked files,',seal['count'],'prediction groups.')
    base=Path(os.environ.get("B10_BASE",P.parent/'Campus_MTMCT_v1.1.11/CV_Project'))
    refs=read(P/'reference_sha256.json')
    if base.is_dir():
        for name,sha in refs.items():match(base/name,sha)
        print('Original B8 / B9 / B9-S files OK.',len(refs),'reference hashes unchanged.')
    else:print('No original project alongside this bundle. Reference hash comparison skipped.')
    inputs=table('inputs');masks=table('masks_dev')+table('masks_eval');features=table('features_dev')+table('features_eval')
    key=lambda r:(r['version'],r['part'],r['camera'])
    assert len(inputs)==len(masks)==len(features)==88
    assert len(set(map(key,inputs)))==88
    assert set(map(key,inputs))==set(map(key,masks))==set(map(key,features))
    for i,m,f in zip(inputs,masks,features):
        assert key(i)==key(m)==key(f)
        assert m['crops']==i['crops'] and m['windows']==i['chosen']
        assert int(m['crops'])==sum(int(m[x]) for x in ('valid','none','low_iou','ambiguous','short','fill'))
        assert int(m['windows'])==sum(int(m[x]) for x in ('too_few','gap','usable'))
        assert m['usable']==f['usable'] and int(f['sequences'])==7*int(f['usable'])
        assert int(f['usable'])*24<=int(f['frames'])<=int(f['usable'])*30
        assert i['tracks_sha256']==m['tracks_sha256']
        match(P/'code/sil10.py',m['code']);match(P/'code/features10.py',f['code'])
    print('Frame / sequence accounting OK.',sum(int(m['crops']) for m in masks),'crops,',sum(int(m['usable']) for m in masks),'usable windows.')
    q=table('query_outcomes')
    assert scores['queries']==len(q)==len(set(r['case'] for r in q))==281
    assert all(len(r['case'])==12 for r in q)
    methods=seal['methods']
    def stats(group,method):
        rank=lambda r,m:int(r['rank_'+m])
        hits=lambda r,m:int(rank(r,m)==1)
        wins=sum(hits(r,method)>hits(r,'C0') for r in group)
        loss=sum(hits(r,method)<hits(r,'C0') for r in group)
        n=len(group);correct=sum(hits(r,method) for r in group)
        return dict(queries=n,correct=correct,wins=wins,losses=loss,rank1=correct/n,
                    delta=(wins-loss)/n,rank5=sum(rank(r,method)<=5 for r in group)/n,
                    reid_map=statistics.fmean(float(r['ap_'+method]) for r in group))
    for r in q:
        for m in methods:
            assert (int(r['rank_'+m])<=5)==(int(r['rank_C0'])<=5)
            if int(r['rank_C0'])>5:assert r['rank_'+m]==r['rank_C0']
            if (r['original_gate'] if m=='B10' else r['status'])!='active':
                assert r['rank_'+m]==r['rank_C0'] and r['ap_'+m]==r['ap_C0']
            assert 0.<float(r['ap_'+m])<=1.
        assert int(r['net'])==int(r['rank_E1']=='1')-int(r['rank_C0']=='1')
    same=lambda a,b:a['version']==b['version'] and a['scene']==b['scene']
    expected={('B8','plaza'):(110,73,101),('B8','corridor'):(38,11,25),
              ('B9-S','plaza'):(101,69,95),('B9-S','corridor'):(32,6,19)}
    summary=table('summary');periods=table('by_period')
    assert len(periods)==40*2*len(methods)
    for r in summary:
        if float(r['cutoff'])!=.30:continue
        group=[u for u in q if same(r,u)]
        m=r['method']
        if m=='C3_mean':
            records=[stats(group,tag) for tag in methods if tag.startswith('C3_')]
            check={k:statistics.fmean(row[k] for row in records) for k in records[0]}
        else:check=stats(group,m)
        for k,v in check.items():close(v,r[k])
        if m=='C0':
            assert (len(group),check['correct'],round(check['rank5']*len(group)))==expected[r['version'],r['scene']]
        if m in ('E1','B10'):
            key2='top1_changed' if m=='E1' else 'b10_changed'
            close(sum(int(u[key2]) for u in group),r['changed'])
    for r in periods:
        if float(r['cutoff'])!=.30:continue
        group=[u for u in q if same(u,r) and u['part']==r['part']]
        assert int(r['queries'])==len(group)
        if not group:
            assert r['rank1']==r['reid_map']==r['rank5']==''
            continue
        d=stats(group,r['method'])
        for key1,key2 in [('correct','correct1'),('wins','wins'),('losses','losses')]:close(d[key1],r[key2])
        for stat in ('rank1','rank5','reid_map'):
            directional=[]
            for cam in set(z['query_cam'] for z in group):
                sub=stats([z for z in group if z['query_cam']==cam],r['method'])
                directional.append(sub[stat])
            close(statistics.fmean(directional),r[stat],.000101)
    print('Paired outcomes OK.',len(q),'queries,',len(methods),'rankings, including all shuffles.')
    print('Rank-5 and missing-evidence invariants OK. Summary and per-direction tables matched.')
    diagnosis=read(R/'diagnosis.json')
    match(R/'verified.json',diagnosis['verified'])
    match(P/'code/diagnose10.py',diagnosis['source'])
    for name,sig in diagnosis['sha'].items():match(R/name,sig)
    exchange={x['case']:x for x in q if x['baseline_diagnostic']=='exchange_possible'}
    margins=table('diagnostic_margins')
    assert set(exchange)=={x['case'] for x in margins}
    for d in margins:
        orig=exchange[d['case']]
        assert orig['rank_C0']==d['original_rank'] and orig['rank_E1']==d['fused_rank'] and orig['rank_E2']==d['gait_only_rank']
        close(float(d['base_difference'])+.30*float(d['gait_difference']),d['weighted_difference'],.0000002)
    for rec in table('diagnostic_summary'):
        subset=[x for x in margins if same(x,rec)]
        assert len(subset)==int(rec['exchange_possible'])
        assert sum(int(x['any_gait_support']) for x in subset)==int(rec['gait_supports_true'])
    print('Post-score case diagnostics OK.',len(margins),'eligible error cases.')
    if (P/'MANIFEST.json').exists():
        manifest=read(P/'MANIFEST.json')
        for name,digest in manifest['sha256'].items():match(P/name,digest)
        print('Bundle hashes OK.',len(manifest['sha256']),'files.')
    print('PASS')
if __name__=='__main__':audit()
