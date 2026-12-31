"""B9 offline replay and web export. Inputs are unlabelled predictions and source frame metadata."""
from b9_retrieval import *
from b9_render import render
from b9_inference import check_mot
import b9_stable_search as stable_search
from src.association.recovery import suggestions
from src.association.route_groups import group_tracks
from src.association.cross_camera import export_association_results
from src.analytics.metrics_analytics import analyze_run
import time
import argparse

def save_tracking(p,tracks,stats):
    cam=stats['camera_id']
    dump(p/f'tracks_{cam}.json',dict(stats=stats,tracklets=[t.to_dict() for t in tracks]))
    with (p/f'tracks_{cam}.csv').open('w',encoding='utf8',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(('camera_id','frame_idx','timestamp_sec','local_track_id','x1','y1','x2','y2','conf'))
        for t in tracks:
            for o in t.observations:w.writerow([cam,o.frame_idx,f'{o.timestamp_sec:.4f}',t.local_track_id,*o.bbox_xyxy,o.conf])

def make_summary(scene,out,stats,result,exports,elapsed,source,config,shared_time=None,*,conservative=False):
    route=verify_search()[scene]
    dataset=dict(name='SCOUT_seq2_'+scene+'_cam'+'_'.join(map(str,PAIRS[scene])),root=str(source),
        sequence='sequence_2',split='test' if shared_time is not None else 'custom',fps=10,resolution=[1920,1080],shared_t0_sec=shared_time)
    keys=[s['camera_id'] for s in stats];num=sum(s['tracklets_count'] for s in stats)
    summary=dict(dataset=dataset,runtime_devices={'detector':'cuda:0','reid':'cuda:0'},detector_sizes=[960],
        detector_model=M['model'],detector_weights_sha256=M['sha']['weights/'+M['model']],calibrated_cameras=[],
        calibration_note='B9-S global guarded policy' if conservative else 'B9 offline bidirectional support and position calibration',calibration_sha256=sha(N/'trust.json'),
        config_sha256=sha(N/'lock_search.json'),base_config=str(N/'lock_search.json'),cameras_config=str(ROOT/'configs'/SPECS[scene]),
        output_dir=str(out),use_real_timestamps=shared_time is not None,blur_head=True,retain_raw_crops=False,pooling='quality_weighted',
        flip_tta=False,similarity_threshold=route['gates']['min_affinity'],assignment_mode='mutual_with_gates' if route['auto'] else 'review_only',
        temporal_prior_weight=route['weights'].get('time',0.),temporal_priors_count=2,enable_same_cam_stitching=True,
        transitive_consistency_check=False,geometry_enabled=True,geometry_mode='synchronous_ground' if scene=='plaza' else 'portal_travel',
        association_scheme='b9s' if conservative else 'b9',b9_route=route,b9_tracking=config,elapsed_scope='export and video rendering only',
        total_elapsed_sec=round(elapsed,3),peak_vram_mb=None,cameras=stats,raw_tracklets_count=num,total_tracklets=num,
        total_identities=len(result['identities']),cross_camera_identities=len(result['links']),total_links=len(result['links']),
        exported_files=exports,global_videos={k:str(out/f'phase2_association/global_{k}.mp4') for k in keys})
    dump(out/'run_summary.json',summary)
    result=analyze_run(out)
    summary.update(analytics_summary_path=str(out/'analytics/analytics_summary.json'),
        analytics_files={**result.get('data_files',{}),'charts':result.get('charts',{})})
    dump(out/'run_summary.json',summary)
    print('EXPORTED',scene,out,num,summary['total_links'],flush=True)

def export(scene,out,source,ids,arrays,raw,tr,emb,*,test=False,conservative=False):
    start=time.monotonic()
    p1=out/'phase1_tracking';p2=out/'phase2_association'
    p1.mkdir(exist_ok=True,parents=True);p2.mkdir(exist_ok=True,parents=True)
    settings=verify_search()[scene]
    config=stable_search.st.verify_policy() if conservative else check_mot()
    bk=Bank(scene,tr,emb,load(B/'priors.json'),reference(scene))
    props=proposals(bk,settings)
    if test:
        dest=(stable_search.S/f'candidates/test_{scene}_B9-S.json') if conservative else (N/f'candidates/test_{scene}_B9.json')
        assert props==load(dest)
    dump(p2/'b9_search.json',props)
    recovery={}
    for group in tr.values():recovery.update(suggestions(group,emb))
    dump(p2/'b9_recover.json',recovery)
    meta={};shared=None
    if test:
        meta7=load(ROOT/f'outputs/scout_{scene}_b7/run_summary.json')
        shared=meta7['dataset']['shared_t0_sec']
        meta={s['camera_id']:s for s in meta7['cameras']}
    for k,group in tr.items():
        if test:assert ids==meta[k]['source_frame_ids']
        for t in group:
            if test:
                for o in t.observations:
                    o.timestamp_sec=meta[k]['frame_timestamps_sec'][o.frame_idx]
                    o.timestamp_valid=meta[k]['frame_timestamp_valid'][o.frame_idx]
            t.quality_score=float(np.mean([o.conf for o in t.observations]))
    for pair in props['mutual']:
        pair['timing']=props['top5'][pair['a']][0]['timing']
    result=group_tracks(tr,{k:v[:512] for k,v in emb.items()},props['mutual'])
    global_ids=result['tracklet_to_anon']
    dual={k for gid in result['identities'] if len(gid.cameras)>1 for k in gid.tracklet_keys}
    all_tracks=sum(tr.values(),[])
    exports=export_association_results(result,all_tracks,p2)
    stats=[]
    # Keep thumbnails for the two B9 variants in separate directories.
    proofs=CACHE/('proofs_s' if conservative else 'proofs') if test else out/'redacted'
    for c in PAIRS[scene]:
        key=f'cam_{c}';tracks=tr[key]
        groups={'B9':raw[c]}
        if test:groups['B8']=get_tracks(c,'test','B8')
        if test:groups['B7']=load(track_reference(c,'test'))['tracklets']
        mark=time.monotonic()
        names=[p1/f'tracked_{key}.mp4',p2/f'global_{key}.mp4']
        stamp=out/f'.{key}.render.json'
        manifest=dict(algorithm=sha(ROOT/'scripts/b9_render.py'),input=matrix_hash(arrays[c]),ids=ids,
            tracks=hashlib.sha256(json.dumps(groups,sort_keys=True).encode()).hexdigest(),global_ids=global_ids)
        if not (test and stamp.exists() and load(stamp)['signature']==manifest and all(q.exists() for q in names) and any((proofs/'B9').glob(f'{c}_*.jpg'))):
            render(c,groups,arrays[c],lambda i:read_frame(source,c,ids[i]),ids,global_ids,dual,out,proofs)
            dump(stamp,dict(signature=manifest,seconds=round(time.monotonic()-mark,3)))
        seconds=load(stamp)['seconds']
        info=dict(camera_id=key,label=meta.get(key,{}).get('label',key),source_path=str(source/f'images/sequence_2/{key}'),source_mode='frames_dir',
            width=1920,height=1080,fps=10.,start_frame=ids[0],end_frame=ids[-1],source_frame_offset=ids[0],source_frame_ids=ids,
            processed_frames=len(ids),corrupt_frames_skipped=0,total_detections=len(arrays[c]),tracklets_count=len(tracks),
            elapsed_sec=seconds,processing_fps=round(len(ids)/max(.001,seconds),3),elapsed_scope='rendering only',
            frame_timestamps_sec=meta.get(key,{}).get('frame_timestamps_sec',[i*.1 for i in range(len(ids))]),
            frame_timestamp_valid=meta.get(key,{}).get('frame_timestamp_valid',[True]*len(ids)),timestamp_stats=meta.get(key,{}).get('timestamp_stats',{}),
            video_path=str(names[0]),json_path=str(p1/f'tracks_{key}.json'),csv_path=str(p1/f'tracks_{key}.csv'))
        save_tracking(p1,tracks,info)
        stats.append(info)
    for t in all_tracks:
        c=int(t.camera_id.split('_')[1])
        imgs=sorted((proofs/'B9').glob(f'{c}_{t.local_track_id}_*.jpg'))
        if imgs:t.best_crop_path=str(imgs[len(imgs)//2])
    exports=export_association_results(result,all_tracks,p2)
    make_summary(scene,out,stats,result,exports,time.monotonic()-start,source,config,shared,conservative=conservative)

def replay(scene,source=D,destination=None,conservative=False):
    suffix='b9s' if conservative else 'b9'
    out=(ROOT/'outputs' if destination is None else Path(destination))/f'scout_{scene}_{suffix}'
    if (out/'run_summary.json').exists():raise FileExistsError(out)
    cams=PAIRS[scene];ids=seq(cams[0],'test')
    assert ids==seq(cams[1],'test')
    a={c:dets(c,'test') for c in cams}
    if conservative:
        raw={c:load(stable_search.st.source(c,'test'))['tracklets'] for c in cams}
        tr,emb=stable_search.info(scene,'test')
    else:
        raw={c:get_tracks(c,'test','B9') for c in cams}
        tr,emb=scene_data(scene,'test','B9')
    export(scene,out,source,ids,a,raw,tr,emb,test=True,conservative=conservative)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=D)
    p.add_argument('--stable',action='store_true')
    p.add_argument('--destination',type=Path,help='Optional independent replay directory. Existing completed runs are protected.')
    p.add_argument('--scenes',nargs='+',default=['plaza','corridor'],choices=PAIRS)
    args=p.parse_args()
    for scene in args.scenes:replay(scene,args.source,args.destination,args.stable)