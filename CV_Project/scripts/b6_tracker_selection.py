"""Fit on offsets 0..599, select ByteTrack operating point on offsets 600..1199, then freeze."""
from b6_select import CAMS,E,D,ROOT,write_csv,np,json,csv,gt,dict_boxes,calc_pair,correct,ap,time,hashlib
from b6_paths import CONFIG
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import yaml,os
from src.utils.env_setup import configure_f_drive_env
configure_f_drive_env(ROOT)
from src.data_manager.schemas import Detection
from src.tracking.bytetrack_tracker import ByteTrackTracker
from src.evaluation.mot_metrics import evaluate_single_cam_mot
# All settings fixed before test. Never choose the winning tracker on a test split.
SEARCH={
'ref':(.50,.10,.60,30,.80,True),
'sensitive':(.35,.10,.45,30,.80,True),
'recall':(.25,.08,.35,30,.80,True),
'short':(.35,.10,.45,15,.85,True),
'unfused':(.40,.10,.50,30,.80,False),
'cautious':(.55,.10,.65,30,.85,True),
'low':(.20,.06,.25,20,.85,True)}
def parameters(name):
    return dict(zip(('track_high_thresh','track_low_thresh','new_track_thresh','track_buffer','match_thresh','fuse_score'),SEARCH[name]),min_track_frames=3)

def track(p,raw_ids,c,prm,target):
    t=ByteTrackTracker(**prm)
    tracks=defaultdict(list)
    for i,f in enumerate(raw_ids):
        det=[Detection(box,conf) for box,conf in p.get(i,[]) if conf>=.05]
        for tid,(x1,y1,x2,y2),conf in t.update(det):
            x1,y1=np.clip(x1,0,1919),np.clip(y1,0,1079)
            x2,y2=np.clip(x2,x1+1,1920),np.clip(y2,y1+1,1080)
            tracks[tid].append(dict(frame_idx=i,source_frame=f,bbox_xyxy=[round(float(v),2) for v in (x1,y1,x2,y2)],conf=round(float(conf),4)))
    rec=[dict(local_track_id=k,observations=v) for k,v in sorted(tracks.items()) if len(v)>=prm['min_track_frames']]
    target.write_text(json.dumps(dict(stats=dict(camera_id=f'cam_{c}',processed_frames=len(raw_ids)),tracklets=rec)),encoding='utf8')
def run():
    if (E/'frozen.json').exists():raise FileExistsError('Selection frozen. Set CAMPUS_B6_RUN_ID for a new run.')
    path=E/'selected_detector.json'
    choice=json.loads(path.read_bytes())['choice']
    tag=choice['tag']
    if tag!='m960' or choice['stage']!='cal':
        raise ValueError('New selection differs from B6. Review the tracker and calibration scope before testing.')
    params={};diagnoses={}; res=[];dets=[]
    detsha=hashlib.sha256((ROOT/f'weights/yolov8{tag[0]}.pt').read_bytes()).hexdigest()
    out=E/'cache/mot_val'
    out.mkdir(parents=True,exist_ok=True)
    for c in CAMS:
        val=E/f'cache/val/{tag}_{c}.npz'
        deadline=time.monotonic()+1200
        while not val.exists():
            if time.monotonic()>deadline:raise TimeoutError(val)
            time.sleep(2)
        z=np.load(val)
        start=1200 if c<20 else 3000
        assert z['ids'].tolist()==list(range(start,start+1200))
        assert str(z['sha'])==detsha
        ids=z['ids'].tolist()
        a=z['boxes']
        coeff,diag=calc_pair(a[a[:,0]<600],ids[:600],c)
        diagnoses[f'cam_{c}']=diag
        arr=a[a[:,0]>=600].copy(); arr[:,0]-=600
        g=gt(c,ids[600:]);gc,gi=gt(c,ids[600:],'h50')
        dets.append(dict(cam=c,mode='raw',**ap(arr,gc,gi)))
        if choice['stage']=='cal':
            params[f'cam_{c}']=coeff
            arr[:,1:5]=correct(arr[:,1:5],coeff)
            dets.append(dict(cam=c,mode='cal',**ap(arr,gc,gi)))
        preds=dict_boxes(arr)
        print('validation',c,diag,dets[-1],flush=True)
        for n in SEARCH:
            target=out/f'{tag}_{n}_{c}.json'
            track(preds,ids[600:],c,parameters(n),target)
            scores=evaluate_single_cam_mot(target,g,num_frames=600)
            res.append(dict(name=n,**scores))
            print(n,c,scores['MOTA'],scores['IDF1'],flush=True)
        write_csv(E/'val_mot_candidates.csv',res)
        write_csv(E/'val_ap_holdout.csv',dets)
    rank=[]
    for n in SEARCH:
        rr=[x for x in res if x['name']==n]
        fields={q:round(float(np.mean([d[q] for d in rr])),7) for q in ('IDF1','MOTA','precision','recall')}
        rank.append(dict(name=n,score=round(.5*(fields['IDF1']+fields['MOTA']),7),**fields,**parameters(n)))
    rank.sort(key=lambda r:-r['score'])
    write_csv(E/'val_mot_ranking.csv',rank)
    n=rank[0]['name']
    cfg=yaml.safe_load((ROOT/'configs/base_config.yaml').read_text(encoding='utf8'))
    cfg['detector'].update(model=f'yolov8{tag[0]}.pt',weights_path='${PROJECT_ROOT}/weights/yolov8'+tag[0]+'.pt',imgsz=int(tag[1:]),conf=.05,box_calibration=params)
    cfg['tracker'].update(parameters(n))
    cfg['privacy'].update(blur_head=True,retain_raw_crops=False)
    config=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode('utf8')
    config_path=CONFIG
    freeze_path=E/'frozen.json'
    if freeze_path.exists():
        if not config_path.is_file() or config_path.read_bytes()!=config:raise ValueError('Refusing to alter locked selection')
        print('Identical selection confirmed');return
    config_path.write_bytes(config)
    lock=dict(tag=tag,sha256=detsha,detector_stage=choice['stage'],tracker=n,tracker_params=parameters(n),fit=diagnoses,calibration='first 600 Val frames per camera',tracker_selection='last 600 Val frames per camera; max mean (IDF1 + MOTA) / 2 over cameras',config_sha256=hashlib.sha256(config).hexdigest(),frozen_at=datetime.now().astimezone().isoformat(),test_access_for_tuning=False)
    freeze_path.write_text(json.dumps(lock,indent=2))
    print('FROZEN',lock,flush=True)
if __name__=='__main__':run()
