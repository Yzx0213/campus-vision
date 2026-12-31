"""Freeze the tracker on validation, then run blind inference. Scoring is separate."""
from b8_tracker import *
from b8_calibrate import calibrate
from b8_features import path_for,one,setup_net
from datetime import datetime
PARTS=['val','test','fresh','hold','transfer']
TRFILES=['scripts/b8_common.py','scripts/b8_calibrate.py','scripts/b8_tracker.py','scripts/b8_finalists.py',
    'scripts/b8_dev.py','scripts/b8_features.py','scripts/b8_apply.py','src/tracking/continuous.py',
    'src/tracking/offline_refine.py','src/tracking/bytetrack_tracker.py','experiments/b8/cal2.json',
    'experiments/b8/design.json','experiments/b7/lock.json','experiments/b7/tracker.json']

def freeze():
    dest=B/'tracking_lock.json'
    if dest.exists():raise FileExistsError(dest)
    check_lock()
    configs={};ranking=[];files=TRFILES.copy()
    for name in ('screen_cal','screen_cal2','finalists'):
        folder=B/name
        files+=[(folder/n).relative_to(ROOT).as_posix() for n in ['val.csv','ranking.csv','options.json']]
        opts=load(folder/'options.json')
        for r in rows(folder/'ranking.csv'):
            if r['eligible']=='True':ranking.append((float(r['criterion']),name,r['method'],opts[r['method']]))
    score,folder,method,cfg=max(ranking,key=lambda r:r[0])
    assert folder!='screen_cal' and cfg['family']=='byte'
    print('LOCK',folder,method,score,cfg,flush=True)
    files+=['scripts/b6_tracker_selection.py','scripts/b7_common.py']
    lock=dict(at=now(),detector=M['model'],validation=folder,method=method,config=cfg,calibration='cal2',
        sha={s:sha(ROOT/s) for s in files})
    dump(dest,lock)
    return lock

def verify_tracking():
    check_lock()
    lock=load(B/'tracking_lock.json')
    for s,h in lock['sha'].items():
        if sha(ROOT/s)!=h:raise ValueError('Frozen component changed: '+s)
    return lock

def apply_boxes(a,ids,c,lock,model):
    if not len(a):return []
    p,z=calibrate(a,len(ids),c,model)
    return predict((a,p,z),ids,c,lock['config'],None)

def blind(parts,source,with_features=False):
    lock=verify_tracking()
    (B/'tracks').mkdir(exist_ok=True)
    net=setup_net() if with_features else None
    for s in parts:
        for c in CAMS:
            ids=ids_for(c,s)
            x=load_calibrated(c,s,lock['calibration'])
            out=predict(x,ids,c,lock['config'],None)
            if s=='val':
                target=load(B/lock['validation']/f"{lock['method']}_{c}.json")['tracklets']
                assert target==out,'Validation not reproducible'
            obj=dict(stats=dict(camera_id=f'cam_{c}',processed_frames=len(ids),b8_method=lock['method'],
                                input_sha256=matrix_hash(x[0]),lock_sha256=sha(B/'tracking_lock.json')),tracklets=out)
            path=path_for(c,s,'B8')
            if path.is_file():assert load(path)==obj
            else:dump(path,obj)
            print('TRACKS',s,c,len(out),flush=True)
            if net:one(c,s,'B8',net,source)
    print('BLIND COMPLETE',flush=True)

def evaluate(parts):
    lock=verify_tracking()
    details=[];summary=[]
    for s in parts:
        for c in CAMS:
            g=load_data(c,s)
            for version in ('B7','B8'):
                if version=='B7':tr=reference(c,s)
                else:
                    obj=load(path_for(c,s,version))
                    assert obj['stats']['input_sha256']==matrix_hash(detections(c,s))
                    assert obj['stats']['lock_sha256']==sha(B/'tracking_lock.json')
                    tr=obj['tracklets']
                with TemporaryDirectory(dir=TEMP) as tmp:
                    r=score_records(c,s,version,Path(tmp)/'score.json',tr,g)
                r['filled']=sum(bool(o.get('interpolated')) for t in tr for o in t['observations'])
                details.append(r)
        for a in aggregate([r for r in details if r['part']==s]):
            total=dict(part=s,**a)
            if s in ['test','fresh'] and a['method']=='B7':
                prev=next(r for r in rows(E/'summary.csv') if r['split']==s and r['scene']=='all' and r['version']=='B7')
                for k in ('GT','IDF1','MOTA','IDSW','FM','FN','FP'):assert abs(float(prev[k])-a[k])<.000001,k
            summary.append(total)
            print(total,flush=True)
        write_csv(B/'mot.csv',details)
        write_csv(B/'mot_summary.csv',summary)
    print('MOT COMPLETE')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--infer',action='store_true')
    p.add_argument('--features',action='store_true')
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--source',type=Path,default=D)
    p.add_argument('--parts',nargs='+',default=PARTS)
    a=p.parse_args()
    if a.freeze:freeze()
    if a.infer:blind(a.parts,a.source,a.features)
    if a.evaluate:evaluate(a.parts)