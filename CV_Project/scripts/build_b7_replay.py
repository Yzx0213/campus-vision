"""Verify the frozen detector and run the real camera application on the B7 test windows."""
from __future__ import annotations
from b7_common import *
from b6_reid import _load_tracklets_from_json,_attach_embeddings_from_npz,matrix,fixed_query_rank
from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval,map_tracklets_to_gt
from src.evaluation.mot_metrics import evaluate_single_cam_mot
import argparse

def output(scene,version):return ROOT/f'outputs/scout_{scene}_{version.lower()}'
def retrieval(scene,version):
    dir=output(scene,version)
    tr={};g={};obs={}
    for c in PAIRS[scene]:
        k=f'cam_{c}'
        p=dir/f'phase1_tracking/tracks_{k}.json'
        d=load(p);ids=frame_list(c,'test')
        assert d['stats']['source_frame_ids']==ids
        tr[k]=_load_tracklets_from_json(p)
        g[k]=gt(c,ids)
        if version=='B7':
            ref=load(E/f'test/B7_{k}_score.json')
            alt=evaluate_single_cam_mot(p,g[k],num_frames=1200)
            same=all(ref['mot'][f]==alt[f] for f in ('IDF1','MOTA','FP','FN','IDSW','FM'))
            a=matrix(d);b=matrix(load(E/f'test/B7_{k}.json'))
            delta=len(a.keys()^b.keys())+sum(a[key]!=b[key] for key in a.keys()&b.keys())
            obs[k]={'count':len(a),'independent_count':len(b),'different':delta,'same_mot':same,'production_mot':alt,'phase1_fps':float(d['stats']['processing_fps'])}
            print('CHECK',k,len(a),delta,same,flush=True)
    tracks=sum(tr.values(),[])
    feat=_attach_embeddings_from_npz(tracks,dir/'phase2_association/raw_tracklet_embeddings.npz')
    mapping=map_tracklets_to_gt(tr,g,iou_thresh=.5,min_match_ratio=.30)
    cams=list(tr)
    mapped=[{mapping.get(t.tracklet_key) for t in tr[k] if t.tracklet_key in feat and mapping.get(t.tracklet_key) is not None} for k in cams]
    shared=set.intersection(*mapped)
    base=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=feat,cam_a=cams[0],cam_b=cams[1],direction='both')
    macro=base['macro_avg']
    assert len(shared)==base['shared_eval_ids']
    row=dict(scene=scene,version=version,tracks=len(tracks),skipped=len(tracks)-len(feat),shared=len(shared),queries=int(macro['num_queries']),rank1=macro['Rank-1'],rank5=macro['Rank-5'],reid_map=macro['mAP'])
    print('RETRIEVAL',row,flush=True)
    if version=='B6':
        old=next(r for r in rows(OLD/'reid.csv') if r['scene']==scene and r['version']=='B6')
        for field in ('rank1','rank5','reid_map','shared','queries'):
            assert float(old[field])==row[field],field
    return (row,obs,base),(tr,mapping,feat,cams,shared)
def verify(scene):
    both=[retrieval(scene,v) for v in ('B6','B7')]
    common=both[0][1][-1]&both[1][1][-1]
    report={}
    for (row,ob,score),(tr,mapping,feat,cams,_) in both:
        details=fixed_query_rank(tr,mapping,feat,cams,common) if common else []
        row.update(common_ids=len(common),common_queries=sum(n['queries'] for n in details),common_rank1=round(.5*sum(n['top1']/n['queries'] for n in details),6) if common else None)
        report[row['version']]=dict(row=row,observation_check=ob,retrieval=score,common=details)
    dump(E/f'check_{scene}.json',report)
    if not all(not d['different'] and d['same_mot'] for d in report['B7']['observation_check'].values()):
        raise RuntimeError('Observation differences. Review both outputs before publication.')
    if all((E/f'check_{s}.json').exists() for s in PAIRS):
        docs=[load(E/f'check_{s}.json') for s in PAIRS]
        assert all(all(w['different']==0 and w['same_mot'] for w in doc['B7']['observation_check'].values()) for doc in docs)
        write_csv(E/'reid.csv',[d[k]['row'] for d in docs for k in ('B6','B7')])
def build(scene,verify_only):
    lock=check_lock()
    target=output(scene,'B7')
    cfg=ROOT/f'configs/b7_{scene}.yaml'
    if not verify_only:
        from src.pipeline import run_pipeline
        if target.exists():raise FileExistsError(target)
        cv2.setNumThreads(2)
        run_pipeline(cfg,ROOT/'configs'/SPECS[scene],target,blur_head=True,retain_raw_crops=False,save_video=True,use_real_timestamps=True)
    summary=load(target/'run_summary.json')
    assert summary['config_sha256']==sha(cfg)
    assert summary['detector_weights_sha256']==lock['sha']['weights/'+lock['model']]
    assert summary['blur_head'] and not summary['retain_raw_crops']
    assert summary['geometry_enabled']==(scene=='plaza') and not summary['calibrated_cameras']
    assert all(r['processed_frames']==1200 for r in summary['cameras'])
    print('REPLAY',scene,summary['total_links'],summary['total_elapsed_sec'],flush=True)
    verify(scene)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scene',default='both',choices=['corridor','plaza','both'])
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    for scene in (['plaza','corridor'] if a.scene=='both' else [a.scene]):build(scene,a.verify_only)
