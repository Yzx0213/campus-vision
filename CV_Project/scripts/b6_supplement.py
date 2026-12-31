"""Additional fixed checks on the frozen test split, no selection or fitting."""
from b6_select import CAMS,E,D,ROOT,write_csv,np,json,csv,gt,dict_boxes,correct,ap,time,hashlib
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.det_metrics import evaluate_detection_map
from b6_paths import CONFIG
import yaml
def run():
    cfg=CONFIG.read_bytes()
    lock=json.loads((E/'frozen.json').read_bytes())
    if hashlib.sha256(cfg).hexdigest()!=lock['config_sha256']:raise ValueError('configuration mismatch')
    cal=yaml.safe_load(cfg)['detector']['box_calibration']
    tag=lock['tag']
    old=json.loads((ROOT/'experiments/post_fix_baseline/b5_metrics.json').read_bytes())['scenarios']
    rows=[]; diag=[]
    with (E/'test_metrics.csv').open(encoding='utf-8-sig') as f:
        ref={(r['cam'],r['stage']):r for r in csv.DictReader(f)}
    for c in CAMS:
        k=f'cam_{c}';sc='corridor' if c<20 else 'plaza'
        p=np.load(E/f'cache/test/{tag}_{c}.npz')
        ids=p['ids'].tolist()
        assert list(range(ids[0],ids[0]+1200))==ids and ids[0]==(7200 if c<20 else 8400)
        g=gt(c,ids);gc,ig=gt(c,ids,'h50'); n=sum(map(len,g.values()))
        a=p['boxes'].copy()
        corrected=correct(a[:,1:5],cal[k])
        sel=a[:,5]>=.05
        before=a[sel,1:5]; after=corrected[sel]
        dy=after[:,3]-before[:,3]
        diag.append(dict(cam=k,n=len(dy),median_width_factor=float(np.median((after[:,2]-after[:,0])/(before[:,2]-before[:,0]))),median_height_factor=float(np.median((after[:,3]-after[:,1])/(before[:,3]-before[:,1]))),median_bottom_shift=float(np.median(dy)),p90_abs_bottom_shift=float(np.percentile(np.abs(dy),90))))
        for stage in ['B5','model','calibration','B6']:
            if stage=='B5':
                det=old[sc]['detection'][k]['clear_gt_h50_with_ignore']
                mot=old[sc]['mot_clear_gt_h50_ignore'][k]
            else:
                if stage!='B6':
                    if stage=='calibration':a[:,1:5]=corrected
                    det=evaluate_detection_map(dict_boxes(a),gc,op_conf_thresh=.05,ignore_by_frame=ig)
                mot=evaluate_single_cam_mot(E/f'test/{stage}_{k}.json',gc,num_frames=1200,ignore_by_frame=ig)
            r=ref[(k,stage)]
            assert float(r['AP50'])==det['mAP@0.5']
            rows.append(dict(camera=k,scene=sc,stage=stage,AP50=det['mAP@0.5'],AP50_95=det['mAP@0.5:0.95'],MOTA_h50=mot['MOTA'],IDF1_h50=mot['IDF1'],MOTA_all=float(r['MOTA']),IDF1_all=float(r['IDF1']),gt_all=n,gt_h50=det['total_gt_boxes'],FN=int(r['FN']),FP=int(r['FP']),IDSW=int(r['IDSW'])))
            print(stage,k,rows[-1]['AP50_95'],mot['IDF1'],flush=True)
        write_csv(E/'supplement_per_camera.csv',rows)
        write_csv(E/'calibration_scale_audit.csv',diag)
    agg=[]
    for scene in ('corridor','plaza','all'):
        for stage in ('B5','model','calibration','B6'):
            rr=[q for q in rows if q['stage']==stage and (scene=='all' or q['scene']==scene)]
            avg={k+'_macro':round(float(np.mean([z[k] for z in rr])),7) for k in ('AP50','AP50_95','MOTA_all','IDF1_all','MOTA_h50','IDF1_h50')}
            n=sum(z['gt_all'] for z in rr)
            micro=1-sum(z[k] for z in rr for k in ('FN','FP','IDSW'))/n
            agg.append(dict(scene=scene,stage=stage,**avg,GT_all=n,MOTA_all_micro=round(micro,8)))
    write_csv(E/'supplement.csv',agg)
    print('DONE',agg[-1])
if __name__=='__main__':run()
