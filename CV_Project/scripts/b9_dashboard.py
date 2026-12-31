"""Build offline and served pages. Selection and inference are never run here."""
from pathlib import Path
import json,csv,base64,hashlib,sys
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/'experiments/b9'
B=ROOT/'experiments/b8'
P=ROOT/'web/static'
S=N/'stable'
PAIRS={'plaza':(23,24),'corridor':(12,15)}
TITLE='00_B9_跟踪诊断与跨镜复核.html'
def load(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def pack(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
def atom(v):
    if v in ('True','False'):return v=='True'
    if v=='':return None
    try:return int(v)
    except ValueError:
        try:return float(v)
        except ValueError:return v
def rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as fh:
        return [{k:atom(q) for k,q in r.items()} for r in csv.DictReader(fh)]
def b7():
    motion=[r for r in rows(B/'mot.csv') if r['part']=='test' and r['method']=='B7']
    wins=[r for r in rows(B/'blocks_per_camera.csv') if r['part']=='test' and r['method']=='B7' and r['seconds']==5]
    assert len(motion)==len(wins)==4
    out=[]
    for m in motion:
        w=next(r for r in wins if r['cam']==m['cam'])
        out.append(dict(**{k:m[k] for k in ['part','cam','IDF1','MOTA','precision','recall','IDSW','FM','GT','FN','FP']},
            version='B7',windows=w['windows'],clean=w['clean'],measured=w['clean_measured'],missed=w['missed'],changed=w['changed']))
    a=dict(part='test',version='B7',frames=4800)
    for k in ['IDF1','MOTA','precision','recall']:a[k]=round(sum(d[k] for d in out)/4,7)
    for k in ['windows','clean','measured','missed','changed','IDSW','FM','FP','FN','GT']:a[k]=sum(d[k] for d in out)
    a['id_rate']=1000*a['IDSW']/(a['GT']-a['FN'])
    return a,out
def summary():
    row,seven=b7()
    overall=[row]+[r for r in rows(N/'summary.csv') if r['part']!='val']
    scores=rows(N/'search.csv')+rows(S/'search.csv')
    for t in rows(B/'retrieval.csv'):
        if t['split']=='test' and t['tracker']=='B7' and t['method']=='B7_time':
            scores.append(dict(**t,part='test',version='B7',route='B7_time'))
    if (S/'summary.csv').is_file() and len(rows(S/'summary.csv'))==24:
        overall+=[r for r in rows(S/'summary.csv') if r['part'] not in ['val','other'] and (r['version']=='B9-S' or r['part'] in ('dawn','noon','end'))]
    order=['test','fresh','hold','transfer','early','gap','late','dawn','noon','end']
    overall.sort(key=lambda r:(order.index(r['part']),['B7','B8','B9','B9-S'].index(r['version'])))
    detail=seven+[r for r in rows(N/'mot.csv') if r['part']=='test']
    if (S/'summary.csv').is_file() and len(rows(S/'summary.csv'))==24:detail+=[r for r in rows(S/'mot.csv') if r['version']=='B9-S' and r['part']=='test']
    ev=[r for p in ['switches_b7','switches'] for r in rows(N/(p+'.csv')) if r['part']=='test']
    ev+=rows(S/'switches.csv')
    ev.sort(key=lambda x:(x['cam'],x['frame'],x['version']))
    # Only the chosen model's boxes are used for the three synchronized overlays.
    for c in [12,15,23,24]:
        for v,folder in [('B7',ROOT/'experiments/b7'),('B8',B),('B9',N),('B9-S',S)]:
            src=folder/f'test/B7_cam_{c}.json' if v=='B7' else folder/f'tracks/test_{c}.json'
            points={t['local_track_id']:{o['frame_idx']:[round(z) for z in o['bbox_xyxy']] for o in t['observations']} for t in load(src)['tracklets']}
            for event in (r for r in ev if r['cam']==c and r['version']==v):
                f=event['frame']
                event['focus']={str(i):points[event['before'] if i<f else event['after']].get(i) for i in range(max(0,f-15),min(1200,f+16))}
                assert event['focus'][str(f)] is not None
    for r in overall:
        if r['part']=='test':
            assert r['IDSW']==sum(e['version']==r['version'] for e in ev)
    return dict(cohorts=rows(N/'cohorts.csv'),cases=load(N/'examples.json')['examples'],paired=rows(N/'paired_ranks.csv'),overall=overall,detail=detail,events=ev,scores=scores,agreement=rows(N/'agreement.csv')+rows(S/'agreement.csv'),recovery=rows(N/'recovery.csv')+rows(S/'recovery.csv'))
def image(file):
    data=file.read_bytes()
    assert data.startswith(bytes([255,216]))
    return 'data:image/jpeg;base64,'+base64.b64encode(data).decode()
def model(scene,version,include_images=True):
    run='scout_'+scene+'_'+version.lower().replace('-','')
    folder=ROOT/'outputs'/run
    p2=folder/'phase2_association'
    guide=load(S/f'advice_{scene}.json' if version=='B9-S' else N/f'advice/{scene}_{version}.json')
    guide['alternate']=load(N/f'alternates/{scene}_{version}.json')
    assert set(guide['alternate'])==set(guide['search']['top5'])
    meta=load(folder/'run_summary.json')
    numbers=load(p2/'global_identities.json')['tracklet_to_anon']
    cams=PAIRS[scene];tracks=[]
    thumbs=defaultdict(list)
    proofs=ROOT/'.cache/b9/proofs_s/B9' if version=='B9-S' else ROOT/'.cache/b9/proofs'/version
    if include_images:
        files=sorted(proofs.glob('*.jpg'))
        if not files and (P/'b9.html').is_file():
            doc=(P/'b9.html').read_text(encoding='utf8')
            saved=json.loads(doc.split('<script id="results" type="application/json">',1)[1].split('</script>',1)[0])
            for tr in saved['models'][version+'_'+scene]['tracks']:thumbs[tr['key']]=tr['pics']
        for fi in files:
            c,tid,n,f=map(int,fi.stem.split('_'))
            if c in cams:thumbs[f'cam_{c}:T{tid}'].append(dict(frame=f,img=image(fi)))
    for c in cams:
        cam=next(q for q in meta['cameras'] if q['camera_id']=='cam_'+str(c))
        entry={'B9-S':S,'B9':N,'B8':B}[version]/f'tracks/test_{c}.json'
        for t in load(entry)['tracklets']:
            tid=t['local_track_id'];k=f'cam_{c}:T{tid}'
            points=[]
            for o in t['observations']:
                f=o['frame_idx'];x,y,r,b=o['bbox_xyxy']
                assert o['source_frame']==cam['source_frame_ids'][f]
                points.append([f,round(x),round(y),round(r),round(b),int(bool(o.get('interpolated'))),round(cam['frame_timestamps_sec'][f],3)])
            pics=thumbs[k]
            if include_images:assert 1<=len(pics)<=3,(k,len(pics))
            tracks.append(dict(key=k,cam=c,local=tid,number=numbers[k],start=points[0][0],end=points[-1][0],
                points=points,pics=pics))
    assert len(tracks)==len(guide['lost'])==len(numbers)
    assert sum(x['accept'] for x in guide['search']['mutual'])==meta['total_links']
    assert all(x['a'] in numbers and x['b'] in numbers for x in guide['search']['mutual'])
    token=hashlib.sha256(pack([run,numbers,guide['search']['mutual']]).encode()).hexdigest()[:15]
    return dict(**guide,run=run,version=version,token=token,scene=scene,cams=list(cams),
        source=meta['cameras'][0]['source_frame_ids'][0],tracks=tracks)
def build():
    data=summary();models={};index={}
    for scene in PAIRS:
        for version in ['B8','B9','B9-S']:
            d=model(scene,version)
            models[version+'_'+scene]=d
            index[d['run']]={k:dict(n=len(a)) for k,a in d['lost'].items()}
    data['models']=models
    page=(ROOT/'scripts/b9_page.html').read_text(encoding='utf8')
    for mark,f in [('__THEME__','b9.css'),('__CORRECTION__','b9-correction.js'),('__LOGIC__','b9.js')]:
        page=page.replace(mark,(P/f).read_text(encoding='utf8'))
    page=page.replace('__RESULTS__',pack(data))
    (P/'b9-recovery.js').write_text('window.B9_RECOVERY='+pack(index)+';\n',encoding='utf8')
    for p in [P/'b9.html',ROOT.parent/TITLE]:
        p.write_bytes(page.encode('utf8'))
        print('EXPORTED',p,p.stat().st_size,flush=True)
if __name__=='__main__':build()
