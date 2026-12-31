"""Diagnostic only. Reconstruct ByteTrack detection indices. Keep identical tracks,
GT mapping, galleries, timestamps and crops per track across all three box choices.
Do not change the frozen detector or association settings. Never persist image crops.
"""
from b6_select import *
from b6_tracker_selection import ByteTrackTracker,Detection
from b6_reid import _load_tracklets_from_json, evaluate_e2e_reid_retrieval
from src.data_manager.video_loader import load_cameras_config
from src.reid.osnet_extractor import OSNetExtractor,extract_tracklet_features,_sample_observation_indices
from dataclasses import replace
from build_b6_replay import SPECS
import yaml,cv2

NAMES=('tracked','matched_calibrated','matched_raw')
def usable(box):
    l,u,r,b=map(round,box)
    return min(1920,r)-max(0,l)>=16 and min(1080,b)-max(0,u)>=32

def replay(c,coef,lock):
    cache=np.load(E/f'cache/test/m960_{c}.npz')
    assert str(cache['sha'])==lock['sha256']
    raw=cache['boxes'].copy()
    pred=dict_boxes(raw)
    raw[:,1:5]=correct(raw[:,1:5],coef)
    cal=dict_boxes(raw)
    t=ByteTrackTracker(**lock['tracker_params'])
    table={}
    for i in range(1200):
        det=[Detection(box,conf) for box,conf in cal.get(i,[]) if conf>=.05]
        tight=[box for box,conf in pred.get(i,[]) if conf>=.05]
        rows=t._tracker.update(t._detections_to_adapter(det),img=None)
        used=set()
        for row in rows:
            assert len(row)==8
            j=int(row[7])
            assert j not in used and 0<=j<len(det)
            used.add(j)
            assert abs(det[j].conf-float(row[5]))<.00001
            box=np.asarray(row[:4],dtype=float)
            box[:2]=np.clip(box[:2],0,[1919,1079])
            box[2:]=np.clip(box[2:],box[:2]+1,[1920,1080])
            table[int(row[4]),i]=(tuple(box),det[j].bbox_xyxy,tight[j])
    return table,cache['ids'].tolist()

def run():
    cv2.setNumThreads(2)
    lock=json.loads((E/'frozen.json').read_bytes())
    p=ROOT/'configs/b6_selected.yaml'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==lock['config_sha256']
    cfg=yaml.safe_load(p.read_bytes())
    re=cfg['reid']
    net=OSNetExtractor(weights_path=ROOT/'weights'/re['weights'],arch=re['arch'],input_size=tuple(re['input_size']),batch_size=re['batch_size'],device=re['device'])
    results=[]
    for scene,(filename,nums) in SPECS.items():
        _,specs,_=load_cameras_config(ROOT/'configs'/filename)
        cams=[s.camera_id for s in specs]
        features={k:{} for k in NAMES}
        tr={};g={};ns=0;kept=0;obs_count=0
        for spec,c in zip(specs,nums):
            k=spec.camera_id
            assert k==f'cam_{c}'
            orig=_load_tracklets_from_json(ROOT/f'outputs/scout_{scene}_b6/phase1_tracking/tracks_{k}.json')
            tab,ids=replay(c,cfg['detector']['box_calibration'][k],lock)
            g[k]=gt(c,ids)
            bundle=[];keys=[];tr[k]=[]
            for t in orig:
                for o in t.observations:
                    boxes=tab[t.local_track_id,o.frame_idx]
                    assert np.max(np.abs(np.asarray(o.bbox_xyxy)-boxes[0]))<.0051
                    obs_count+=1
                subset=[[] for _ in NAMES]
                for idx in _sample_observation_indices(len(t.observations),16):
                    obs=t.observations[idx]
                    boxes=tab[t.local_track_id,obs.frame_idx]
                    ns+=1
                    if all(usable(b) for b in boxes):
                        kept+=1
                        for i,b in enumerate(boxes):subset[i].append(replace(obs,bbox_xyxy=tuple(b)))
                if not subset[0]:continue
                tr[k].append(t)
                for mode,sub in zip(NAMES,subset):
                    bundle.append(replace(t,local_track_id=len(bundle)+1,observations=sub))
                    keys.append((mode,t.tracklet_key))
            print('matched',k,len(orig),len(tr[k]),'observations',obs_count,flush=True)
            feats=extract_tracklet_features(spec,bundle,net,retain_raw_crops=False,blur_head=True,pooling=re['pooling'],max_crops_per_tracklet=16,flip_tta=False,use_real_timestamps=True)
            assert len(feats)==len(bundle)
            for (mode,key),t in zip(keys,bundle):features[mode][key]=feats[t.tracklet_key]
        assert all(set(features[k])==set(features['tracked']) for k in NAMES)
        for mode in NAMES:
            score=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=features[mode],cam_a=cams[0],cam_b=cams[1],direction='both')
            m=score['macro_avg']
            r=dict(scene=scene,box=mode,verified_observations=obs_count,eligible_tracks=len(features[mode]),sampled=ns,common_crops=kept,shared=score['shared_eval_ids'],queries=m['num_queries'],rank1=m['Rank-1'],rank5=m['Rank-5'],reid_map=m['mAP'])
            results.append(r);print(r,flush=True)
        assert len({(row['shared'],row['queries']) for row in results[-3:]})==1
        write_csv(E/'crop_ablation.csv',results)
if __name__=='__main__':run()
