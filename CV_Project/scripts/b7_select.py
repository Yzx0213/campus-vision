"""Select detector and tracker on Val. Do not run a test until b7_freeze has written its lock."""
from __future__ import annotations
from b7_common import *
import argparse,shutil
from collections import defaultdict

TRACK={
 'original':(.50,.10,.60,30,.80,True),
 'sensitive':(.35,.10,.45,30,.80,True),
 'recall':(.25,.07,.35,30,.80,True),
 'moderate':(.42,.08,.52,30,.82,True),
 'long':(.40,.08,.50,50,.85,True),
 'unfused':(.40,.08,.50,30,.80,False),
 'precise':(.60,.15,.70,25,.80,True),
 'balanced':(.48,.08,.53,30,.90,True),
 'relaxed':(.32,.08,.42,20,.90,False)
}
def params(name):
    return dict(zip(('track_high_thresh','track_low_thresh','new_track_thresh','track_buffer','match_thresh','fuse_score'),TRACK[name]),min_track_frames=3)

def materialize(family,source,history):
    finish_guard()
    from ultralytics.utils.torch_utils import strip_optimizer
    w=ROOT/'weights'/WEIGHT[family]
    if w.exists():
        if (E/f'training_{family}.json').exists() and load(E/f'training_{family}.json')['sha']==sha(w):return
        raise FileExistsError(w)
    assert source.is_file() and history.is_file()
    target=w.with_suffix('.tmp.pt')
    strip_optimizer(source,str(target))
    target.replace(w)
    shutil.copyfile(history,E/f'epochs_{family}.csv')
    dump(E/f'training_{family}.json',dict(family=family,sha=sha(w),base_sha=sha(ROOT/f'weights/yolov8{family}.pt'),source_sha=sha(source),epochs=len(rows(history)),source='best validation checkpoint on 320 frames'))
    print('export',w.name,sha(w),flush=True)

def screen(family):
    finish_guard()
    summary=[]
    gtval={c:gt(c,frame_list(c,'screen'),'h50') for c in CAMS}
    for size in ((768,960) if family=='s' else (960,1152)):
        for iou in (50,65):
            tag=f'{family}_{size}_{iou}'
            model=candidate_detector(tag)
            sub=[]
            for c in CAMS:
                a=cache('screen',c,tag,model,batch=4)
                scr=ap(a,*gtval[c],full=True)
                sub.append(dict(tag=tag,cam=c,**scr))
            del model
            summary.extend(sub)
            print('validation',tag,mean(sub,'mAP@0.5'),mean(sub,'mAP@0.5:0.95'),flush=True)
            write_csv(E/f'screen_{family}.csv',summary)

def choose(names):
    finish_guard()
    scores=[]
    for family in names:
        assert sha(ROOT/'weights'/WEIGHT[family])==load(E/f'training_{family}.json')['sha']
        rr=rows(E/f'screen_{family}.csv')
        assert len(rr)==16
        for tag in sorted(set(x['tag'] for x in rr)):
            sub=[x for x in rr if x['tag']==tag]
            assert sorted(int(q['cam']) for q in sub)==list(CAMS)
            m=mean(sub,'mAP@0.5');s=mean(sub,'mAP@0.5:0.95')
            cost=(1 if family=='s' else 2.75)*(int(tag.split('_')[1])/768)**2
            scores.append(dict(tag=tag,AP50=m,AP50_95=s,precision=mean(sub,'precision@0.5'),recall=mean(sub,'recall@0.5'),score=round(m*.75+s*.25,9),relative_cost=round(cost,3)))
    scores.sort(key=lambda x:-x['score'])
    selected=min([x for x in scores if x['score']>=scores[0]['score']-.005],key=lambda x:(x['relative_cost'],-x['score']))
    write_csv(E/'detector_ranking.csv',scores)
    dump(E/'detector.json',selected)
    print('selected',selected,flush=True)

def val_tracker():
    finish_guard()
    from b6_tracker_selection import track
    from src.evaluation.mot_metrics import evaluate_single_cam_mot
    tag=load(E/'detector.json')['tag']
    model=candidate_detector(tag)
    for c in CAMS:cache('val',c,tag,model,batch=4)
    del model
    out=E/'val_tracks';out.mkdir(parents=True,exist_ok=True)
    all_mot=[];dets=[]
    for c in CAMS:
        ids=frame_list(c,'val')
        arr=get_prediction('val',tag,c)
        g=gt(c,ids)
        clear,ignore=gt(c,ids,'h50')
        dets.append(dict(tag=tag,camera=c,**ap(arr,clear,ignore,full=True)))
        pred=dict_boxes(arr)
        for name in TRACK:
            target=out/f'{name}_{c}.json'
            track(pred,ids,c,params(name),target)
            sc=evaluate_single_cam_mot(target,g,num_frames=len(ids))
            all_mot.append(dict(candidate=name,camera=c,**sc))
            print(c,name,sc['MOTA'],sc['IDF1'],flush=True)
        write_csv(E/'track_sweep.csv',all_mot)
        write_csv(E/'detector_val.csv',dets)
    rank=[]
    for k in TRACK:
        q=[r for r in all_mot if r['candidate']==k]
        fields={f:mean(q,f) for f in ('IDF1','MOTA','precision','recall')}
        rank.append(dict(candidate=k,**fields,score=round(.5*(fields['IDF1']+fields['MOTA']),8),**params(k)))
    rank.sort(key=lambda x:-x['score'])
    write_csv(E/'tracker_ranking.csv',rank)
    dump(E/'tracker.json',dict(choice=rank[0]['candidate'],params=params(rank[0]['candidate'])))
    print('tracker',rank[0],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['screen','choose','track'])
    p.add_argument('--families',default='sm',choices=['s','m','sm'])
    p.add_argument('--source',type=Path)
    p.add_argument('--history',type=Path)
    opt=p.parse_args()
    if opt.stage=='screen':
        assert len(opt.families)==1
        if opt.source:materialize(opt.families,opt.source,opt.history)
        screen(opt.families)
    if opt.stage=='choose':choose(opt.families)
    if opt.stage=='track':val_tracker()
