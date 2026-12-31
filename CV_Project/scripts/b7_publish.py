"""Publish aggregates only after real playback, numerical parity and split checks."""
from pathlib import Path
import csv,hashlib,json,sys,os
from b7_common import *
from b7_review import score_review_csv
from web.b7_metrics import fixed_results

def main():
    lock=check_lock()
    checks={}
    new=ROOT.parent/'evaluation/anonymous_review'
    blank=score_review_csv(new/'b7_review_sheet.csv',mapping_path=new/'PRIVATE_KEY_DO_NOT_OPEN/review_mapping.json')
    assert blank['overall']['reviewed_coverage']==0.0 and blank['overall']['predicted_edge_precision'] is None
    dump(ROOT.parent/'evaluation/blank_check.json',blank)
    source=load(E/'split.json')
    for cam in CAMS:
        d=source['ids'][str(cam)]
        assert len(set(d['train']))==398
        assert not set(d['train'])&(set(d['test'])|set(d['fresh'])|set(d['val']))
    count=0;edges=0;vid=[]
    for scene,nums in PAIRS.items():
        r=ROOT/f'outputs/scout_{scene}_b7'
        s=load(r/'run_summary.json')
        assert s['blur_head'] and not s['retain_raw_crops'] and not list(r.rglob('crops'))
        assert s['geometry_enabled']==(scene=='plaza')
        assert s['detector_weights_sha256']==lock['sha']['weights/'+lock['model']]
        assert s['config_sha256']==lock['sha']['configs/b7_'+scene+'.yaml']
        assert s['total_links']==len(rows(r/'phase2_association/cross_camera_matches.csv'))
        edges+=s['total_links']
        verification=load(E/f'check_{scene}.json')['B7']['observation_check']
        fps=[]
        for c in nums:
            obs=verification[f'cam_{c}']
            assert obs['different']==0 and obs['same_mot'] and obs['count']==obs['independent_count']
            count+=obs['count'];fps.append(obs['phase1_fps'])
            for sub,pre in [('phase1_tracking','tracked'),('phase2_association','global')]:
                path=r/sub/f'{pre}_cam_{c}.mp4'
                cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
                try:
                    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT)==1200 and abs(cap.get(cv2.CAP_PROP_FPS)-10)<.001,path
                    for pos in [0,599,1199]:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,pos)
                        ok,im=cap.read()
                        assert ok and im.shape[:2]==(1080,1920)
                    vid.append(dict(scene=scene,file=path.name,samples=[0,599,1199],frames=1200,fps=10))
                finally:cap.release()
        checks[scene]=dict(tracking_fps=fps,elapsed=s['total_elapsed_sec'],geometry=s['geometry_enabled'],links=s['total_links'])
    sheet=rows(new/'b7_review_sheet.csv')
    assert len(sheet)==edges and not any(r['judgment'] for r in sheet)
    assert len(vid)==8
    result=dict(versions=['B5','B6','B7'],production_observations=count,unlabeled_predictions=edges,replay=checks,videos=vid)
    dump(E/'acceptance.json',result)
    names=['lock.json','summary.csv','all_cameras.csv','reid.csv','acceptance.json','display_test.csv','paired_intervals.csv','occupancy.csv']
    # Validate supplementary studies before making them visible on the evidence page.
    for locked in ('time_lock.json','offline/selection.json'):
        for f,h in load(E/locked)['sha'].items():assert sha(ROOT/f)==h,f
    alt=rows(E/'time_search.csv')
    density=rows(E/'roi_counts.csv')
    prim=rows(E/'summary.csv')
    for split in ['test','fresh']:
        for version in ('B6','B7'):
            for scene in PAIRS:
                subset=[q for q in alt if (q['split'],q['version'],q['scene'])==(split,version,scene)]
                assert set(float(v['weight']) for v in subset)=={0.,load(E/'time_lock.json')['weight']}
                assert len({tuple(v[n] for n in ('shared','queries_ab','queries_ba','gallery_ab','gallery_ba')) for v in subset})==1
    counts=[]
    for r in rows(E/'display_test.csv'):
        def relevant(q):return (q['split'],q['version'])==(r['split'],r['version'])
        matched=[q for q in density if relevant(q)]
        main=next(q for q in prim if relevant(q) and q['scene']=='all')
        assert len(matched)==8 and sum(int(q['frames']) for q in matched)==9600
        assert float(r['threshold'])==load(E/'display_choice.json')[r['version']]
        counts.append(dict(**r,roi_mae=mean(matched,'mae'),switch_rate=1000*int(main['IDSW'])/(int(main['GT'])-int(main['FN']))))
    write_csv(E/'supplement.csv',counts)
    names.extend(['time_lock.json','time_search.csv','roi_counts.csv','roi_examples.csv','size_bins.csv',
                  'offline/results.csv','offline/ablation.csv','offline/selection.json','supplement.csv','detection_counts.csv'])
    geo=rows(E/'geometry_search.csv')
    combined=[]
    for split in ('test','fresh'):
        previous=[q for q in alt if (q['split'],q['scene'],q['version'])==(split,'plaza','B7')]
        p={q['score']:q for q in geo if q['split']==split}
        assert set(p)=={'appearance','time','time_geometry'}
        assert len({(r['shared'],r['queries'],r['total_pairs']) for r in p.values()})==1
        for q in previous:
            r=p['time' if float(q['weight']) else 'appearance']
            for field in ('queries','shared','rank1','rank5','reid_map'):
                assert float(q[field])==float(r[field]),(q,r)
        raw,time,full=[p[k] for k in ('appearance','time','time_geometry')]
        combined.append(dict(split=split,queries=raw['queries'],shared=raw['shared'],appearance=raw['rank1'],
            timed=time['rank1'],geometry=full['rank1'],map_raw=raw['reid_map'],map_time=time['reid_map'],map_geo=full['reid_map']))
    write_csv(E/'plaza_ablation.csv',combined)
    names.extend(['geometry_search.csv','geometry_protocol.json','plaza_ablation.csv'])
    dump(E/'published.json',dict(digests={name:sha(E/name) for name in names}))
    assert fixed_results(ROOT)['available']
    print('PUBLISHED',count,edges,len(vid))
if __name__=='__main__':main()
