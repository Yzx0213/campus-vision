"""Common-clipping sensitivity. The B7 published AP used a different height protocol.
This branch replays identical h>=50 and full-GT definitions with the same retained detections.
"""
from common101 import *
from src.evaluation.scout_gt import load_scout_mot_gt,load_scout_mot_gt_with_ignore
from src.evaluation.det_metrics import evaluate_detection_map
from collections import defaultdict
def run(name):
    rows=[]
    if name=='history':
        stages=['test'];pairs={k:PAIR[k] for k in KNOWN}
    elif name=='new':
        stages=FRESH;pairs=PAIR
        rec=load(R/'seal.json');must(D/'design/frozen.json',rec['policy']);assert len(rec['banks'])==16
    elif name=='extension':
        from expand101 import XTIME,XPAIR,enable
        stages=XTIME;pairs=XPAIR
        rec=load(R/'extension_seal.json');must(D/'design/extension_policy.json',rec['policy']);assert len(rec['reports'])==24
        enable()
    else:raise ValueError(name)
    for s in stages:
        for scene,cs in pairs.items():
            for c in cs:
                ann=DS/f'annotations/mot_format/sequence_{seq(s)}/cam_{c}.txt'
                dest=CACHE/f'height/{s}_{c}.json'
                p=CACHE/f'det/{s}_{c}.npz' if s!='test' else PRE/f'experiments/b7/pred/test/m_960_65_{c}.npz'
                sig=sha(p)+sha(ann)+sha(Path(__file__))
                if dest.exists() and load(dest)['key']==sig:rows.extend(load(dest)['rows']);continue
                if s!='test':must(p,load(CACHE/f'receipts/{s}_{c}.json')['det_file'])
                with np.load(p,allow_pickle=False) as h:
                    a=h['boxes'];assert list(h['ids'])==sample(s,c)
                a=a[(a[:,5]>=.05)&(a[:,3]-a[:,1]>=2)&(a[:,4]-a[:,2]>=2)]
                preds=defaultdict(list)
                for f,l,t,r,b,score in a.tolist():preds[int(f)].append(((l,t,r,b),score))
                ids=sample(s,c);g=load_scout_mot_gt(ann,source_frame_ids=ids)
                y,ig=load_scout_mot_gt_with_ignore(ann,source_frame_ids=ids,ignore_below_h=50)
                group=[]
                assert sum(map(len,g.values()))==sum(map(len,y.values()))+sum(map(len,ig.values()))
                for k,gt,ignored in [('all',g,None),('h50',y,ig)]:
                    result=evaluate_detection_map(preds,gt,op_conf_thresh=.35,iou_thresholds=[.50],ignore_by_frame=ignored)
                    row=dict(clip=s,scene=scene,camera=c,policy=k,det=len(a),gt=sum(map(len,gt.values())),AP50=result['mAP@0.5'],
                           tp=result['tp@0.5'],fp=result['fp@0.5'],fn=result['fn@0.5'])
                    group.append(row)
                save(dest,dict(key=sig,rows=group));rows+=group
                print(s,c,[r['AP50'] for r in group],flush=True)
    scores=[]
    group={k:[k] for k in pairs};group['overall']=list(pairs)
    if name=='new':group.update(known=list(KNOWN),unseen=['new34','new67'])
    for scene,sg in group.items():
        for policy in ['all','h50']:
            a=[r for r in rows if r['scene'] in sg and r['policy']==policy]
            r={k:sum(z[k] for z in a) for k in ['gt','tp','fp','fn']}
            scores.append(dict(scene=scene,policy=policy,blocks=len(a),AP50=round(float(np.mean([z['AP50'] for z in a])),6),**r))
    emit(R/(name+'_common_detection.csv'),rows);emit(R/(name+'_common_height.csv'),scores)
    print(name,scores[-2:],flush=True)
if __name__=='__main__':run(sys.argv[1])
