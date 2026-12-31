"""Read-only verification of frozen B7 results using saved predictions and authorized GT."""
from b7_common import *
from b7_test import summarize
from b7_crosscheck import check
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from collections import defaultdict
import argparse

def validate(recompute):
    lock=check_lock()
    d=load(E/'split.json')
    for cam in CAMS:
        for part in ('train','val','test','fresh'):
            assert d['ids'][str(cam)][part]==frame_ids(cam,part)
        sets=[set(frame_ids(cam,'train'))]
        for part in ('val','test','fresh'):
            assert not set(frame_list(cam,part)) & set.union(*sets)
            sets.append(set(frame_list(cam,part)))
    print('Verified split indices and frozen files',len(lock['sha']))
    marker=load(E/'published.json')
    for f,h in marker['digests'].items():
        assert sha(E/f)==h,f
    data=rows(E/'all_cameras.csv')
    assert len(data)==20
    result=summarize(data)
    published=rows(E/'summary.csv')
    assert len(result)==len(published)==15
    for r,u in zip(result,published):
        for k,v in r.items():
            if isinstance(v,str):assert u[k]==v
            else:assert abs(v-float(u[k]))<1e-8,(k,v,u[k])
    print('Verified all tables and',len(marker['digests']),'published artifacts')
    for f in (E/'time_lock.json',E/'offline/selection.json'):
        if f.exists():
            for k,h in load(f)['sha'].items():assert sha(ROOT/k)==h,k
    for scene in PAIRS:
        d=load(E/f'check_{scene}.json')['B7']['observation_check']
        assert all(not z['different'] and z['same_mot'] for z in d.values())
    if not recompute:return
    for part in ('val','test','fresh'):check(part)
    for item in data:
        if item['version']=='B5':continue
        c=int(item['cam'].split('_')[-1])
        part=item['split']
        path=OLD if item['version']=='B6' and part=='test' else E
        ids=frame_list(c,part)
        f=path/part/("{version}_{cam}.json".format(**item))
        predicted=load(f)['tracklets']
        assert all(ids[o['frame_idx']]==o['source_frame'] for t in predicted for o in t['observations'])
        r=evaluate_single_cam_mot(f,gt(c,ids),num_frames=len(ids))
        for m in ('MOTA','IDF1','FN','FP','IDSW','FM'):
            assert float(item[m])==r[m],(part,c,m,item[m],r[m])
        print('Verified MOT',part,item['version'],c,flush=True)
    print('AP, recall, precision and MOT reconstruction complete')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true',help='Recompute metrics from detections and trajectories on CPU')
    validate(p.parse_args().full)
