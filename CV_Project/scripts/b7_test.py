"""Numerical B7 benchmark. Old time windows plus a prospectively reserved, later window."""
from __future__ import annotations
from b7_common import *
from b6_tracker_selection import track
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.det_metrics import evaluate_detection_map
import argparse
METRICS=['AP50','AP50_95','precision','recall','F1','IDF1','MOTA','track_P','track_R']
COUNTS=['GT','FN','FP','IDSW','FM']
def previous():
    arr=[]
    supp={(r['stage'],r['camera']):r for r in rows(OLD/'supplement_per_camera.csv')}
    for r in rows(OLD/'test_metrics.csv'):
        if r['stage'] not in ('B5','B6'):continue
        ext=supp[(r['stage'],r['cam'])]
        rec=dict(split='test',scene=r['scene'],cam=r['cam'],version=r['stage'],AP50=float(r['AP50']),AP50_95=float(ext['AP50_95']),precision=float(r['det_P']),recall=float(r['det_R']),F1=float(r['det_F1']),IDF1=float(r['IDF1']),MOTA=float(r['MOTA']),track_P=float(r['track_P']),track_R=float(r['track_R']),GT=int(ext['gt_all']))
        rec.update({k:int(r[k]) for k in COUNTS[1:]})
        arr.append(rec)
    return arr
def calc(split,scene,c,version,arr,ids,params,path,baseline):
    g=gt(c,ids)
    clear,ig=gt(c,ids,'h50')
    target=path/f'{version}_cam_{c}.json'
    track(dict_boxes(arr),ids,c,params,target)
    mot=evaluate_single_cam_mot(target,g,num_frames=len(ids))
    assert mot['num_frames']==len(ids)
    d=ap(arr,clear,ig,full=True)
    count=sum(map(len,g.values()))
    if split=='test':
        prev=next(r for r in baseline if r['version']=='B6' and r['cam']==f'cam_{c}')
        assert count==prev['GT']
    r=dict(split=split,scene=scene,cam=f'cam_{c}',version=version,AP50=d['mAP@0.5'],AP50_95=d['mAP@0.5:0.95'],precision=d['precision@0.5'],recall=d['recall@0.5'],F1=d['f1@0.5'],IDF1=mot['IDF1'],MOTA=mot['MOTA'],track_P=mot['precision'],track_R=mot['recall'],GT=count)
    r.update({k:int(mot[k]) for k in COUNTS[1:]})
    dump(path/f'{version}_cam_{c}_score.json',dict(row=r,mot=mot,det=d))
    print(split,version,c,r['AP50'],r['AP50_95'],r['IDF1'],r['MOTA'],flush=True)
    return r
def summarize(data):
    result=[]
    for split in ('test','fresh'):
        for scene in ('corridor','plaza','all'):
            for version in ('B5','B6','B7'):
                ss=[r for r in data if r['split']==split and r['scene'] in (['corridor','plaza'] if scene=='all' else [scene]) and r['version']==version]
                if not ss:continue
                assert len(ss)==(4 if scene=='all' else 2)
                row=dict(split=split,scene=scene,version=version)
                row.update({k:mean(ss,k) for k in METRICS})
                row.update({k:sum(int(q[k]) for q in ss) for k in COUNTS})
                row['MOTA_pooled']=round(1-(row['FN']+row['FP']+row['IDSW'])/row['GT'],8)
                row['recall_pooled']=round(1-row['FN']/row['GT'],8)
                result.append(row)
    return result
def main(source,parts):
    lock=check_lock()
    base=previous()
    b6=yaml_load(ROOT/'configs/b6_selected.yaml')
    for split in parts:
        path=E/split;path.mkdir(exist_ok=True,parents=True)
        vs=['B7'] if split=='test' else ['B6','B7']
        src=D if split=='test' else source
        for v in vs:
            cfg=b6 if v=='B6' else yaml_load(ROOT/'configs/b7_corridor.yaml')
            tag='b6' if v=='B6' else lock['tag']
            if v=='B6':
                model=detector('yolov8m.pt',960,.5)
                assert model.weights_sha256==load(OLD/'frozen.json')['sha256']
            else:model=candidate_detector(tag)
            for c in CAMS:
                # Single frame inference for replay parity. The new transfer comparison uses equal batch sizes of 4.
                cache(split,c,tag,model,src,batch=1 if split=='test' else 4)
            del model
            for name,nums in PAIRS.items():
                for c in nums:
                    a=get_prediction(split,tag,c)
                    if v=='B6':a[:,1:5]=correct(a[:,1:5],cfg['detector']['box_calibration'][f'cam_{c}'])
                    ids=frame_list(c,split)
                    prm={k:w for k,w in cfg['tracker'].items() if k!='method'}
                    calc(split,name,c,v,a,ids,prm,path,base)
        part=([*base] if split=='test' else [])+[load(path/f'{v}_cam_{c}_score.json')['row'] for v in vs for c in CAMS]
        write_csv(E/f'{split}_camera.csv',part)
        result=summarize(part)
        write_csv(E/f'{split}_summary.csv',result)
        print('RESULT',result[-1],flush=True)
    if all((E/f'{s}_camera.csv').exists() for s in ['test','fresh']):
        full=rows(E/'test_camera.csv')+rows(E/'fresh_camera.csv')
        write_csv(E/'all_cameras.csv',full)
        write_csv(E/'summary.csv',summarize(full))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--split',choices=('test','fresh','both'),default='both')
    opt=p.parse_args()
    main(opt.source,['test','fresh'] if opt.split=='both' else [opt.split])
