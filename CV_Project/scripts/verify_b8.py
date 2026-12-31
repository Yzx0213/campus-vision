"""Read-only release acceptance: cross-check the frozen files, counts, decoded videos and UI data."""
from pathlib import Path
from collections import Counter
import json,csv,hashlib,re,sys
from b8_display import ROOT,B,E,rows,load,TITLE,token,PAIRS
import cv2
import numpy as np
cv2.setNumThreads(1)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    for path in (E/'lock.json',B/'tracking_lock.json',B/'route_lock.json'):
        doc=load(path)
        for name,h in doc['sha'].items():assert sha(ROOT/name)==h,name
    print('PASS hashes: frozen B7, B8 tracker and B8 route')
    for c in [12,15,23,24]:
        source=set()
        for sub in ['val','test','fresh','hold','transfer']:
            tr=load(B/f'tracks/{sub}_{c}.json')
            count=tr['stats']['processed_frames']
            assert sum(len(t['observations']) for t in tr['tracklets'])==next(int(q['pred']) for q in rows('mot') if q['part']==sub and q['method']=='B8' and int(q['cam'])==c)
            d=E/f"pred/{sub}/m_960_65_{c}.npz" if sub in ['val','test','fresh'] else B/f'detections/{sub}_{c}.npz'
            with np.load(d,allow_pickle=False) as cache:
                ids=cache['ids'].tolist();a=cache['boxes']
                assert len(ids)==count and not(set(ids)&source)
                source.update(ids)
                x=a[(a[:,5]>=.05)&((a[:,3]-a[:,1])>=2)&((a[:,4]-a[:,2])>=2)]
                assert hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()==tr['stats']['input_sha256']
                assert str(cache['sha'])==sha(ROOT/'weights/campus_b7m.pt')
            assert not source.intersection(range(20,960)) and not source.intersection(range(4480,6720))
            for t in tr['tracklets']:
                seq=[o['frame_idx'] for o in t['observations']]
                assert sorted(set(seq))==seq and all(ids[o['frame_idx']]==o['source_frame'] for o in t['observations'])
        assert not source.intersection(range(1200,1800) if c<20 else range(3000,3600))
    print('PASS disjoint four-camera windows, matched detector and observation provenance')
    for r in rows('mot_summary'):
        part,method=r['part'],r['method']
        chunk=[q for q in rows('mot') if q['part']==part and q['method']==method]
        assert len(chunk)==4
        for k in ['GT','FN','FP','FM','IDSW']:assert int(r[k])==sum(int(t[k]) for t in chunk)
        for k in ['IDF1','MOTA','recall','precision']:assert abs(float(r[k])-sum(float(t[k]) for t in chunk)/4)<1.e-7
        assert abs(float(r['id_rate'])-1000*int(r['IDSW'])/(int(r['GT'])-int(r['FN'])))<=.000051
    assert len(rows('blocks'))==32 and len(rows('blocks_per_camera'))==128
    for r in rows('blocks'):
        sub=[q for q in rows('blocks_per_camera') if all(r[k]==q[k] for k in ['part','method','seconds'])]
        for k in ['windows','clean','clean_measured','missed','same80']:assert int(r[k])==sum(int(x[k]) for x in sub)
    assert len(rows('retrieval'))==60
    for r in rows('retrieval'):
        group=[q for q in rows('retrieval') if all(r[k]==q[k] for k in ['split','scene','tracker'])]
        assert len(group)==3 and all(r[k]==q[k] for k in ['shared','queries','gallery_ab','gallery_ba'] for q in group)
        if int(r['queries'])==0:assert not r['rank1'] and not r['reid_map']
        else:assert abs(.5*(float(r['ab'])+float(r['ba']))-float(r['rank1']))<=.000051
    print('PASS recomputed four-view tracking summaries, continuity blocks and paired retrieval sizes')
    for scene,cams in PAIRS.items():
        run=ROOT/f'outputs/scout_{scene}_b8'
        summary=load(run/'run_summary.json')
        assert summary['blur_head'] and not summary['retain_raw_crops']
        assert (run/'analytics/analytics_summary.json').is_file()
        assert not (run/'phase2_association/crops').exists()
        globalids=load(run/'phase2_association/global_identities.json')
        expected=load(B/f'candidates/test_{scene}_B8.json')
        assert load(run/'phase2_association/b8_search.json')==expected
        pairs={frozenset([item['src_key'],item['dst_key']]) for item in globalids['links']}
        assert pairs=={frozenset([item['a'],item['b']]) for item in expected['mutual'] if item['accept']}
        if scene=='corridor':assert not pairs
        keys=set()
        for c in cams:
            doc=load(run/f'phase1_tracking/tracks_cam_{c}.json')
            src=load(B/f'tracks/test_{c}.json')
            assert len(src['tracklets'])==len(doc['tracklets'])
            for t,u in zip(src['tracklets'],doc['tracklets']):
                assert len(t['observations'])==len(u['observations']) and t['local_track_id']==u['local_track_id']
                for first,second in zip(t['observations'],u['observations']):
                    for k in ['frame_idx','source_frame','bbox_xyxy','conf']:assert first[k]==second[k]
                keys.add(u['tracklet_key'])
            for prefix in ['phase1_tracking/tracked','phase2_association/global']:
                cap=cv2.VideoCapture(str(run/f'{prefix}_cam_{c}.mp4'))
                assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==1200 and cap.get(cv2.CAP_PROP_FPS)==10
                for i in [0,599,1199]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                    ok,img=cap.read()
                    assert ok and img.shape==(1080,1920,3)
                cap.release()
        assert set(globalids['tracklet_to_anon'])==keys
        assert len(keys)==summary['total_tracklets']
        print('PASS replay',scene,len(keys),'tracks',len(pairs),'automatic predictions, 4 videos x 1200 frames')
    html=ROOT.parent/TITLE
    assert sha(html)==sha(ROOT/'web/static/b8.html')
    payload=json.loads(html.read_text(encoding='utf8').split('<script id="payload" type="application/json">')[1].split('</script>')[0])
    assert payload['token']==token()
    assert len(payload['cross'])==60
    for name in ['gt_id','person_id','world_xyz','source_path']:assert name not in html.read_text(encoding='utf8')
    print('PASS offline and served pages identical, individual ground-truth identifiers excluded')
if __name__=='__main__':
    check()
    print('B8 RELEASE CHECK PASSED')