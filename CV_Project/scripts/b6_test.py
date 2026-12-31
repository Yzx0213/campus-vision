"""Score held-out cached detections and reproduce the sequential tracker. No test fitting."""
from b6_select import CAMS,E,D,ROOT,write_csv,np,json,csv,gt,dict_boxes,correct,ap,time,hashlib
from b6_paths import CONFIG
import yaml
from b6_tracker_selection import track,evaluate_single_cam_mot
from src.evaluation.det_metrics import evaluate_detection_map
def main():
    if (E/'test_scenarios.csv').exists():raise FileExistsError('Results frozen. Use a fresh CAMPUS_B6_RUN_ID.')
    lock=json.loads((E/'frozen.json').read_bytes())
    cfg=CONFIG.read_bytes()
    assert hashlib.sha256(cfg).hexdigest()==lock['config_sha256']
    data=yaml.safe_load(cfg)
    tag=lock['tag']
    out=E/'test'; out.mkdir(exist_ok=True)
    res=[];det=[];rows=[]
    prev=json.loads((ROOT/'experiments/post_fix_baseline/b5_metrics.json').read_bytes())['scenarios']
    for c in CAMS:
        a=E/f'cache/test/{tag}_{c}.npz'
        deadline=time.time()+1800
        while not a.exists():
            if time.time()>deadline:raise TimeoutError(a)
            time.sleep(2)
        z=np.load(a)
        ids=z['ids'].tolist()
        start=7200 if c<20 else 8400
        assert ids==list(range(start,start+1200)) and str(z['sha'])==lock['sha256'] and int(z['batch'])==1
        k=f'cam_{c}'; sc='corridor' if c<20 else 'plaza'
        before=prev[sc]
        g=gt(c,ids); gc,gi=gt(c,ids,'h50')
        assert sum(map(len,g.values()))==before['detection'][k]['all_gt']['total_gt_boxes']
        arr=z['boxes'].copy()
        def log(stage,detm,mot):
            rec=dict(stage=stage,scene=sc,cam=k,AP50=detm['mAP@0.5'],det_P=detm['precision@0.5'],det_R=detm['recall@0.5'],det_F1=detm['f1@0.5'],IDF1=mot['IDF1'],MOTA=mot['MOTA'],track_R=mot['recall'],track_P=mot['precision'],FN=mot['FN'],FP=mot['FP'],IDSW=mot['IDSW'],FM=mot['FM'])
            rows.append(rec)
            print(k,stage,'AP50/IDF1/MOTA/FN',rec['AP50'],rec['IDF1'],rec['MOTA'],rec['FN'],flush=True)
        log('B5',before['detection'][k]['clear_gt_h50_with_ignore'],before['mot_all_gt'][k])
        coeff=data['detector']['box_calibration'][k]
        astart=time.monotonic()
        for mode in ['model','calibration','B6']:
            if mode=='calibration':arr[:,1:5]=correct(arr[:,1:5],coeff)
            if mode!='B6':
                detm=ap(arr,gc,gi)
                det.append(dict(camera=k,mode=mode,**detm))
                pred=dict_boxes(arr)
            target=out/f'{mode}_{k}.json'
            trk=lock['tracker_params'] if mode=='B6' else dict(track_high_thresh=.5,track_low_thresh=.10,new_track_thresh=.60,track_buffer=30,match_thresh=.80,fuse_score=True,min_track_frames=3)
            track(pred,ids,c,trk,target)
            mot=evaluate_single_cam_mot(target,g,num_frames=1200)
            assert mot['num_frames']==1200
            log(mode,detm,mot)
            res.append(dict(mode=mode,**mot))
        (out/f'{k}_test.json').write_text(json.dumps(dict(sha256=lock['config_sha256'],camera=k,split='test',first=ids[0],last=ids[-1],mot=res[-3:],det=det[-2:],inference_sec=float(z['seconds']),peak_gpu_mib=float(z['peak']),metrics_sec=time.monotonic()-astart),indent=2))
        write_csv(E/'test_metrics.csv',rows)
        write_csv(E/'test_detection.csv',det)
    s=[]
    for sc in ('corridor','plaza','all'):
        for stage in ['B5','model','calibration','B6']:
            rr=[v for v in rows if (sc=='all' or v['scene']==sc) and v['stage']==stage]
            s.append(dict(scene=sc,stage=stage,**{key:round(float(np.mean([u[key] for u in rr])),7) for key in ['AP50','det_P','det_R','det_F1','IDF1','MOTA','track_R','track_P']},**{key:sum(u[key] for u in rr) for key in ['FN','FP','IDSW','FM']}))
    write_csv(E/'test_scenarios.csv',s)
    print('DONE',s[-1],flush=True)
if __name__=='__main__':main()
