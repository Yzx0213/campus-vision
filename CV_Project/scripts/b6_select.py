"""Evaluate a validation-only candidate grid, using disjoint calibration and validation halves."""
import sys,os,json,csv,time,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.detection.box_calibration import fit_boxes,correct
from src.evaluation.scout_gt import load_scout_mot_gt,load_scout_mot_gt_with_ignore,compute_iou_xyxy
from src.evaluation.det_metrics import evaluate_detection_map
D=ROOT/'Datasets/SCOUT/scout'
from b6_paths import E,CONFIG
CAMS=(12,15,23,24)
TAGS=['s640','s960','s1280','m640','m960','m1280','l640','l960','l1280','sahi']
def write_csv(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def gt(c,ids,mode='all'):
    path=D/f'annotations/mot_format/sequence_2/cam_{c}.txt'
    if mode=='all':return load_scout_mot_gt(path,source_frame_ids=ids)
    return load_scout_mot_gt_with_ignore(path,source_frame_ids=ids,ignore_below_h=50.)
def dict_boxes(arr):
    groups=defaultdict(list)
    for i,l,t,r,b,conf in arr.tolist():
        groups[int(i)].append(((l,t,r,b),conf))
    return dict(groups)
def pairs(pred,g,limit=0.20):
    rows=[]
    for i,b in pred.items():
        used=set()
        for box,score in sorted(b,key=lambda t:-t[1]):
            if score<.35:break
            cands=[(compute_iou_xyxy(box,ob['bbox_xyxy']),j,ob['bbox_xyxy']) for j,ob in enumerate(g.get(i,[])) if j not in used]
            if not cands:continue
            iou,j,bb=max(cands)
            if iou<limit:continue
            used.add(j);rows.append([*box,*bb,iou])
    return np.asarray(rows,dtype=np.float64).reshape(-1,9)
def calc_pair(arr,ids,c):
    g=gt(c,ids)
    pairs0=pairs(dict_boxes(arr),g)
    coef=fit_boxes(pairs0[:,:4],pairs0[:,4:8])
    return coef,dict(n_cal=len(pairs0),median_w=float(np.median((pairs0[:,6]-pairs0[:,4])/(pairs0[:,2]-pairs0[:,0]))),median_h=float(np.median((pairs0[:,7]-pairs0[:,5])/(pairs0[:,3]-pairs0[:,1]))))
def ap(arr,g,ignore,op=.05,full=False):
    z=evaluate_detection_map(dict_boxes(arr),g,op_conf_thresh=op,iou_thresholds=None if full else [.50],ignore_by_frame=ignore)
    return {k:z[k]for k in ['mAP@0.5','precision@0.5','recall@0.5','f1@0.5','tp@0.5','fp@0.5','fn@0.5','total_gt_boxes']+(['mAP@0.5:0.95'] if full else [])}
def screen(tag):
    rows=[]; params={}
    for c in CAMS:
        data=np.load(E/f'cache/screen/{tag}_{c}.npz')
        arr=data['boxes']; ids=data['ids'].tolist()
        start=1200 if c<20 else 3000
        assert all(0<=i-start<600 for i in ids[:96]) and all(600<=i-start<1200 for i in ids[96:])
        coef,diag=calc_pair(arr[arr[:,0]<96],ids[:96],c)
        params[f'cam_{c}']=coef
        g,ig=gt(c,ids[96:],'h50')
        evalarr=arr[arr[:,0]>=96].copy()
        evalarr[:,0]-=96
        for mode in ('raw','cal'):
            if mode=='cal':evalarr[:,1:5]=correct(evalarr[:,1:5],coef)
            row=dict(model=tag,stage=mode,cam=c,**ap(evalarr,g,ig),**diag,seconds=float(data['seconds']),batch=int(data['batch']),peak_MiB=float(data['peak']))
            rows.append(row)
    (E/f'screen_{tag}.json').write_text(json.dumps(dict(rows=rows,params=params),indent=2))
    return rows
def summary():
    if (E/'frozen.json').exists():raise FileExistsError('Selection frozen. Set CAMPUS_B6_RUN_ID for a new run.')
    results=[]; rank=[]
    for tag in TAGS:
        p=E/f'screen_{tag}.json'
        if not p.exists():continue
        rr=json.loads(p.read_bytes())['rows']; results.extend(rr)
        for stage in ('raw','cal'):
            t=[r for r in rr if r['stage']==stage]
            score=float(np.mean([q['mAP@0.5'] for q in t]))
            rank.append(dict(tag=tag,stage=stage,ap=round(score,7),corridor=np.mean([q['mAP@0.5'] for q in t[:2]]),plaza=np.mean([q['mAP@0.5'] for q in t[2:]]),seconds=round(sum(q['seconds'] for q in t),2),maxMB=round(max(q['peak_MiB'] for q in t),2)))
    write_csv(E/'val_screen_detail.csv',results)
    write_csv(E/'val_screen_ranking.csv',sorted(rank,key=lambda r:-r['ap']))
    if len(rank)==2*len(TAGS):
        # Within 0.5 AP point, prefer a model requiring fewer inference ops.
        best=max(q['ap'] for q in rank)
        speed_order=['s640','s960','m640','s1280','l640','m960','m1280','l960','sahi','l1280']
        choice=min((q for q in rank if q['ap']>=best-.005),key=lambda q:(speed_order.index(q['tag']),-q['ap']))
        cfg={'choice':choice,'criterion':'mean h50 AP@0.5 over 4 cameras, within 0.5 percentage point use fixed complexity preference','order':speed_order,'split':'SCOUT sequence_2 validation only; fit on offsets 0:48 & 384:432, evaluate on 768:816 & 1152:1200 (end exclusive)'}
        (E/'selected_detector.json').write_text(json.dumps(cfg,indent=2))
        print('choice',choice)
if __name__=='__main__':
    if (E/'frozen.json').exists():raise FileExistsError('Selection frozen. Set CAMPUS_B6_RUN_ID for a new run.')
    deadline=time.time()+1800
    while True:
        todo=[]
        for tag in TAGS:
            if (E/f'screen_{tag}.json').exists():continue
            if not all((E/f'cache/screen/{tag}_{c}.npz').is_file() for c in CAMS):todo.append(tag);continue
            rr=screen(tag)
            print(tag,*[round(np.mean([r['mAP@0.5'] for r in rr if r['stage']==m]),4) for m in ['raw','cal']],flush=True)
            summary()
        if not todo:summary();break
        if time.time()>deadline:raise TimeoutError(todo)
        time.sleep(3)
