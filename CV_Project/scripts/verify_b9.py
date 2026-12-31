"""Read-only release acceptance of B9 and its shared-policy follow-up. Does not require source imagery."""
from b9_dashboard import ROOT,N,S,P,B,TITLE,rows,load,summary,PAIRS
import hashlib,json,re,cv2,base64
import numpy as np
from collections import Counter
from pathlib import Path
cv2.setNumThreads(1)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_metrics():
    for folder,want in [(N,16),(S,24)]:
        scores=rows(folder/'summary.csv');detail=rows(folder/'mot.csv')
        assert len(scores)==want and len(detail)==4*want
        for s in scores:
            group=[r for r in detail if r['part']==s['part'] and r['version']==s['version']]
            assert {r['cam'] for r in group}=={12,15,23,24}
            for k in ('IDF1','MOTA','precision','recall'):
                assert abs(s[k]-sum(r[k] for r in group)/4)<1e-7,(k,s)
            for k in ('IDSW','FM','FP','FN','GT','windows','clean','missed','changed','measured','filled'):
                assert s[k]==sum(r[k] for r in group),(k,s)
            assert s['measured']<=s['clean']<=s['windows']-s['missed']
        for r in detail:
            if r['version']=='B8':continue
            p=folder/f"tracks/{r['part']}_{r['cam']}.json"
            data=load(p)
            assert data['stats']['lock']==digest(folder/('lock.json' if folder==S else 'lock_mot.json'))
            assert len(data['tracklets'])==r['tracks']
            assert sum(len(t['observations']) for t in data['tracklets'])==r['GT']-r['FN']+r['FP']
            for t in data['tracklets']:
                frames=[o['frame_idx'] for o in t['observations']]
                assert frames==sorted(set(frames)) and frames[-1]<data['stats']['processed_frames']
        search=rows(folder/'search.csv')
        assert len(search)==(84 if folder==N else 78),(folder,len(search))
        keys={(r['part'],r['scene'],r['version']) for r in search}
        assert len(keys)*3==len(search)
        for key in keys:
            q=[t for t in search if (t['part'],t['scene'],t['version'])==key]
            assert {t['route'] for t in q}=={'appearance','B8_route','B9_route'}
            for k in ('queries','shared','gallery_ab','gallery_ba','queries_ab','queries_ba'):
                assert len({t[k] for t in q})==1
            for t in q:
                assert t['queries_ab']+t['queries_ba']==t['queries']
                assert 0<=t['correct1']<=t['correct5']<=t['queries']
                if t['shared']:assert 0<=t['rank1']<=t['rank5']<=1
                else:assert t['rank1']==t['rank5']==t['reid_map']==None
        qc=rows(folder/'agreement.csv');assert len(qc)==len(keys)*2
        assert all(0<=r['agree']<=r['comparable']<=r['count'] for r in qc)
        assert all(r['count']==0 for r in qc if r['scene']=='corridor' and r['gate']=='auto')
        rec=rows(folder/'recovery.csv');assert len(rec)==2*len(keys)
        assert all(r['hit1']<=r['hit3']<=r['offered']<=r['opportunities'] for r in rec)
    print('PASS per-camera metrics, 5-second blocks, search pools and abstentions',flush=True)
def check_locks():
    entries=[ROOT/'experiments/b7/lock.json',B/'tracking_lock.json',B/'route_lock.json',N/'lock_mot.json',N/'lock_search.json',S/'lock.json']
    seen={}
    for p in entries:
        lock=load(p)
        for name,expected in lock['sha'].items():
            if name not in seen:seen[name]=digest(ROOT/name)
            assert seen[name]==expected,name
    print('PASS six experiment locks and',len(seen),'file fingerprints',flush=True)
def clip(path):
    v=cv2.VideoCapture(str(path))
    try:
        assert v.isOpened() and int(v.get(cv2.CAP_PROP_FRAME_COUNT))==1200,path
        assert abs(v.get(cv2.CAP_PROP_FPS)-10)<.01
        for i in [0,517,1199]:
            v.set(cv2.CAP_PROP_POS_FRAMES,i);ok,a=v.read()
            assert ok and a.shape==(1080,1920,3) and np.std(a)>1,(path,i)
    finally:v.release()
def validate_run(sc,name,d):
    out=ROOT/'outputs'/d['run'];p2=out/'phase2_association'
    meta=load(out/'run_summary.json')
    assert meta['association_scheme']==name.lower().replace('-','')
    assert meta['blur_head'] and not meta['retain_raw_crops']
    assert len(meta['cameras'])==2 and meta['total_tracklets']==len(d['tracks'])
    assert meta['total_links']==sum(p['accept'] for p in d['search']['mutual'])
    assert (sc!='corridor' or not meta['total_links'])
    keys={r['key'] for r in d['tracks']};tr={r['key']:r for r in d['tracks']}
    anon=load(p2/'global_identities.json')['tracklet_to_anon']
    assert set(anon)==keys==set(d['lost'])
    assert {k:t['number'] for k,t in tr.items()}==anon
    assert len(set(anon.values()))==len(keys)-meta['total_links']
    assert all(anon[r['a']]==anon[r['b']] for r in d['search']['mutual'] if r['accept'])
    for k,t in tr.items():
        assert t['start']==t['points'][0][0]<=t['points'][-1][0]==t['end']
        assert 1<=len(t['pics'])<=3
        for pic in t['pics']:
            img=cv2.imdecode(np.frombuffer(base64.b64decode(pic['img'].split(',',1)[1]),np.uint8),cv2.IMREAD_COLOR)
            assert img.shape==(176,100,3)
        assert len(d['lost'][k])<=3
        for a in d['lost'][k]:
            b=tr[a['key']]
            assert t['cam']==b['cam'] and 1<=b['start']-t['end']<=80
        for table in [d['search']['top5'],d['alternate']]:
            group=table.get(k,[])
            assert len({a['key'] for a in group})==len(group)<=5
            for a in group:
                assert tr[a['key']]['cam']!=t['cam']
                assert (a['level']=='prediction')==(anon[k]==anon[a['key']])
    if name!='B8':
        assert d['search']==load(p2/'b9_search.json')
        assert d['lost']==load(p2/'b9_recover.json')
        assert not (out/'crops').exists()
    for c in PAIRS[sc]:
        cam='cam_'+str(c)
        inp=load(out/f'phase1_tracking/tracks_{cam}.json')
        assert len(inp['tracklets'])==sum(t['cam']==c for t in tr.values())
        for t in inp['tracklets']:
            k=t['tracklet_key']
            assert [p[0] for p in tr[k]['points']]==[a['frame_idx'] for a in t['observations']]
            assert all(np.allclose(p[1:5],a['bbox_xyxy'],atol=.501) for p,a in zip(tr[k]['points'],t['observations']))
        if name!='B8':
            clip(out/f'phase1_tracking/tracked_{cam}.mp4');clip(p2/f'global_{cam}.mp4')
        for f in ['trajectory_map_','heatmap_']:
            assert (out/f'analytics/{f}{cam}.png').stat().st_size>500
    print('PASS',d['run'],len(keys),'tracks',meta['total_links'],'model links',flush=True)
def check():
    check_locks();check_metrics()
    p=ROOT.parent/TITLE
    assert digest(p)==digest(P/'b9.html')
    body=p.read_text(encoding='utf8')
    assert not any(key in body for key in ['gt_id','world_xyz','person_id','source_path','__RESULTS__','__LOGIC__','__THEME__'])
    results=json.loads(body.split('<script id="results" type="application/json">',1)[1].split('</script>',1)[0])
    assert len(results['models'])==6
    for k,v in summary().items():assert results[k]==v,k
    assert len(results['events'])==sum(r['IDSW'] for r in results['overall'] if r['part']=='test')
    for event in results['events']:
        assert event['source']==event['frame']+(7200 if event['cam']<20 else 8400)
        assert len(event['focus'][str(event['frame'])])==4
    for sc in PAIRS:
        for name in ['B8','B9','B9-S']:validate_run(sc,name,results['models'][name+'_'+sc])
    print('PASS',len(results['events']),'switch markers, identical dashboard files and 16 newly decoded video checks')
if __name__=='__main__':check()
