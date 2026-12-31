"""Secondary offline tracking experiment. Never changes B7 model lock, AP or production tracks."""
from __future__ import annotations
from b7_common import *
from src.tracking.offline_refine import temporal_features,score_features,train_calibration,refine
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from b6_tracker_selection import track
from datetime import datetime
from tempfile import TemporaryDirectory
import argparse
BASE=E/'offline'
CHOICES={
    'main':None,
    'repair':None,
    'cal_strict':(.65,.30,.74,.80,True),
    'cal_mid':(.54,.22,.64,.82,True),
    'cal_loose':(.44,.15,.53,.85,True),
    'cal_motion':(.52,.20,.62,.83,False),
    'cal_wide':(.38,.13,.48,.87,False)
}
def unpack(c,split,lock):
    isval=split in ('fit','val')
    name='val' if isval else split
    a=get_prediction(name,lock['tag'],c)
    ids=frame_list(c,name)
    window={'fit':slice(0,300),'val':slice(300,600)}.get(split,slice(0,1200))
    ids=ids[window]
    a=a[(a[:,0]>=window.start)&(a[:,0]<window.stop)&(a[:,5]>=.05)].copy()
    a[:,0]-=window.start
    return ids,a

def fit(lock):
    xx=[];yy=[]
    for c in CAMS:
        ids,a=unpack(c,'fit',lock)
        x,y=temporal_features(a,len(ids),c,gt(c,ids))
        xx.append(x);yy.append(y)
    model=train_calibration(np.vstack(xx),np.concatenate(yy))
    dump(BASE/'calibration.json',model)
    print('CALIBRATED',model['samples'],model['positives'],flush=True)
    return model

def predict(a,ids,c,choice,model,tmp):
    params=load(E/'tracker.json')['params'].copy()
    if CHOICES[choice] is not None:
        a=a.copy()
        f,_=temporal_features(a,len(ids),c)
        a[:,5]=score_features(f,model)
        params.update(dict(zip(('track_high_thresh','track_low_thresh','new_track_thresh','match_thresh','fuse_score'),CHOICES[choice])))
    track(dict_boxes(a),ids,c,params,tmp)
    det=load(tmp)
    changes=dict(links=0,insertions=0)
    if choice!='main':
        det['tracklets'],changes=refine(det['tracklets'])
    det['stats'].update(changes,choice=choice,source_ids=ids,offline=True)
    return det,changes

def score(c,split,choices,model,lock):
    ids,a=unpack(c,split,lock)
    folder=BASE/split;folder.mkdir(exist_ok=True)
    result=[]
    with TemporaryDirectory(dir=BASE) as tmp:
        target=Path(tmp)/'tracks.json'
        for choice in choices:
            # Create predictions before obtaining ground truth for scoring.
            det,changes=predict(a,ids,c,choice,model,target)
            path=folder/f'{choice}_{c}.json'
            dump(path,det)
            scores=evaluate_single_cam_mot(path,gt(c,ids),num_frames=len(ids))
            assert scores['num_frames']==len(ids)
            r=dict(split=split,cam=c,choice=choice,**scores,**changes)
            result.append(r)
            print(split,c,choice,r['IDF1'],r['MOTA'],r['IDSW'],r['FN'],r['FP'],flush=True)
    return result

def summary(split,data,choices):
    totals=[]
    for choice in choices:
        selected=[v for v in data if v['choice']==choice]
        assert len(selected)==4
        a={k:mean(selected,k) for k in ('IDF1','MOTA','precision','recall')}
        counts={k:sum(int(x[k]) for x in selected) for k in ('FN','FP','IDSW','FM','links','insertions')}
        totals.append(dict(split=split,choice=choice,**a,**counts,score=round(.5*(a['IDF1']+a['MOTA']),8)))
    write_csv(BASE/f'{split}_cameras.csv',data)
    write_csv(BASE/f'{split}_summary.csv',totals)
    print(split,[(r['choice'],r['IDF1'],r['MOTA'],r['IDSW']) for r in totals],flush=True)
    return totals
def main(stage):
    lock=check_lock()
    BASE.mkdir(exist_ok=True)
    key=BASE/'selection.json'
    if stage=='val':
        if key.exists():raise FileExistsError('Offline settings are frozen')
        model=fit(lock)
        data=sum([score(c,'val',CHOICES,model,lock) for c in CAMS],[])
        totals=summary('val',data,CHOICES)
        ref=totals[0]
        viable=[x for x in totals if x['IDF1']>=ref['IDF1']-.005 and x['MOTA']>=ref['MOTA']-.005 and x['IDSW']<=ref['IDSW']*1.10]
        best=max(r['score'] for r in viable)
        pick=min((r for r in viable if r['score']>=best-.003),key=lambda r:(r['IDSW'],-r['score']))
        paths=[Path(__file__),ROOT/'src/tracking/offline_refine.py',BASE/'calibration.json',BASE/'val_summary.csv',BASE/'plan.json',E/'lock.json']
        dump(key,dict(at=datetime.now().astimezone().isoformat(),selected=pick,sha={p.resolve().relative_to(ROOT).as_posix():sha(p) for p in paths}))
        print('OFFLINE FROZEN',pick,flush=True)
    else:
        cfg=load(key)
        for p,h in cfg['sha'].items():assert sha(ROOT/p)==h,p
        model=load(BASE/'calibration.json')
        choice=cfg['selected']['choice']
        for split in (['test','fresh'] if stage=='score' else [stage]):
            results=sum([score(c,split,[choice],model,lock) for c in CAMS],[])
            summary(split,results,[choice])
        if all((BASE/f'{k}_summary.csv').exists() for k in ['test','fresh']):
            write_csv(BASE/'results.csv',rows(BASE/'test_summary.csv')+rows(BASE/'fresh_summary.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['val','test','fresh','score'])
    main(p.parse_args().stage)
