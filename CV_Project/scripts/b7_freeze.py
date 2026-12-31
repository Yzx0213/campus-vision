"""Use exactly paired validation crops to choose OSNet flip augmentation, then freeze."""
from __future__ import annotations
from b7_common import *
from collections import defaultdict
from src.data_manager.schemas import Tracklet,TrackObservation
from src.reid.osnet_extractor import OSNetExtractor,compute_crop_quality,pool_tracklet_embeddings,_sample_observation_indices
from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval
from copy import deepcopy

def comparison(net,c,source,*,split='val',root=D,need_flip=True):
    cam=f'cam_{c}';schedule=defaultdict(list)
    tracks=[]
    ids=frame_list(c,split)
    for d in load(source)['tracklets']:
        obs=[]
        for row in d['observations']:
            i=row['frame_idx']
            assert ids[i]==row['source_frame']
            obs.append(TrackObservation(frame_idx=i,source_frame=ids[i],timestamp_sec=i/10,bbox_xyxy=tuple(row['bbox_xyxy']),conf=row['conf']))
        t=Tracklet(camera_id=cam,local_track_id=d['local_track_id'],observations=obs)
        tracks.append(t)
        for j in _sample_observation_indices(len(obs),16):
            schedule[obs[j].frame_idx].append((t.tracklet_key,obs[j]))
    buckets=defaultdict(list)
    crops=[];keys=[]
    def flush():
        if not crops:return
        orig=net.extract_crops(crops,flip_tta=False)
        if need_flip:
            flip=net.extract_crops([cv2.flip(crop,1) for crop in crops],flip_tta=False)
            ve=orig+flip;ve/=np.maximum(1e-12,np.linalg.norm(ve,axis=1,keepdims=True))
        else:
            ve=orig
        for (key,quality),u,v in zip(keys,orig,ve):buckets[key].append((quality,u,v))
        keys.clear();crops.clear()
    for i in sorted(schedule):
        frame=read_frame(root,c,ids[i])
        for key,o in schedule[i]:
            x,y,r,b=map(round,o.bbox_xyxy)
            if r-x<16 or b-y<32:continue
            crop=frame[y:b,x:r].copy()
            q=compute_crop_quality(crop_bgr=crop,bbox_xyxy=(x,y,r,b),frame_wh=(1920,1080),det_conf=float(o.conf))
            crops.append(crop);keys.append((key,q))
            if len(keys)==64:flush()
    flush()
    embeddings=[{},{}]
    for key,items in buckets.items():
        q,a,b=zip(*items)
        for j,v in enumerate([a,b] if need_flip else [a]):
            embeddings[j][key]=pool_tracklet_embeddings(np.stack(v),qualities=q,mode='quality_weighted')
    print('validated features',cam,len(tracks),len(buckets),flush=True)
    return tracks,embeddings
def select_tta(base):
    cfg=base['reid']
    path=ROOT/'weights'/cfg['weights']
    model=OSNetExtractor(weights_path=path,arch=cfg['arch'],input_size=tuple(cfg['input_size']),batch_size=64,device='cuda:0')
    sel=load(E/'tracker.json')['choice']
    summary=[]
    for scene,nums in PAIRS.items():
        tr={};g={};feats=[{},{}]
        for c in nums:
            k=f'cam_{c}'
            tr[k],em=comparison(model,c,E/f'val_tracks/{sel}_{c}.json')
            g[k]=gt(c,frame_list(c,'val'))
            for j in (0,1):feats[j].update(em[j])
        assert set(feats[0])==set(feats[1])
        cams=list(tr)
        for j in (0,1):
            result=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=feats[j],cam_a=cams[0],cam_b=cams[1],direction='both')
            m=result['macro_avg']
            eligible=result['shared_eval_ids']>=3 and m['num_queries']>=8
            r=dict(scene=scene,tta=j,shared=result['shared_eval_ids'],queries=m['num_queries'],rank1=m['Rank-1'],rank5=m['Rank-5'],reid_map=m['mAP'],score=.5*(m['Rank-1']+m['mAP']),eligible=eligible)
            summary.append(r)
            print(r,flush=True)
        assert summary[-1]['queries']==summary[-2]['queries']
    write_csv(E/'reid_val.csv',summary)
    included=[r for r in summary if r['eligible']]
    if not included:return False
    means=[mean([r for r in included if r['tta']==j],'score') for j in (0,1)]
    return bool(means[1]>means[0]+.005)
def main():
    finish_guard()
    choice=load(E/'detector.json')
    family,size,iou=choice['tag'].split('_')
    model=WEIGHT[family]
    mpath=ROOT/'weights'/model
    assert sha(mpath)==load(E/f'training_{family}.json')['sha']
    tr=load(E/'tracker.json')
    base=yaml_load(ROOT/'configs/base_config.yaml')
    from b7_display import select_on_val
    select_on_val()
    flip=select_tta(base)
    base['detector'].update(model=model,weights_path='${PROJECT_ROOT}/weights/'+model,imgsz=int(size),iou=int(iou)/100,conf=.05,classes=[0])
    assert not base['detector'].get('box_calibration')
    base['tracker'].update(tr['params'])
    base['reid'].update(flip_tta=flip,pooling='quality_weighted',max_crops_per_tracklet=16)
    base['privacy'].update(blur_head=True,retain_raw_crops=False)
    manifest=ROOT/'weights/MANIFEST.json'
    d=load(manifest)
    d['models']['detector_b7']=dict(filename=model,local_path='weights/'+model,role='fine_tuned_pedestrian_detector',arch='yolov8'+family,license='AGPL-3.0 (Ultralytics base); SCOUT academic use only',provenance='experiments/b7/training_'+family+'.json',sha256=sha(mpath),size_bytes=mpath.stat().st_size)
    dump(manifest,d)
    paths=[mpath,ROOT/'weights'/base['reid']['weights'],E/'protocol.json',E/'split.json',E/'detector.json',E/'tracker.json',E/'reid_val.csv',E/'display_choice.json']
    for scene in PAIRS:
        b=deepcopy(base)
        if scene=='plaza':
            prior=yaml_load(ROOT/'experiments/geo_stage1/configs/base_plaza_a3.yaml')
            b['association']=prior['association']
            b['geometry']=prior['geometry']
            paths.append(ROOT/'experiments/geo_stage0/val_plaza/val_geometry_params.json')
        path=ROOT/f'configs/b7_{scene}.yaml'
        path.write_text(yaml.safe_dump(b,allow_unicode=True,sort_keys=False),encoding='utf8')
        paths.extend([path,ROOT/'configs'/SPECS[scene]])
    from datetime import datetime
    lock=dict(at=datetime.now().astimezone().isoformat(),tag=choice['tag'],model=model,tracker=tr['choice'],flip_tta=flip,sha={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    dump(E/'lock.json',lock)
    print('FROZEN',lock['at'],lock['tag'],tr['choice'],flip,flush=True)
if __name__=='__main__':main()
