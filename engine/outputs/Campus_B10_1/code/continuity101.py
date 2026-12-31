"""Match the established B8 definition for a five-second run with one uninterrupted ID."""
from common101 import *
from stable101 import alternate
from collections import Counter,defaultdict
from src.evaluation.mot_metrics import mm,evaluate_single_cam_mot
from src.tracking.offline_refine import iou
def continuity(path,gt,n_frames,mot):
    raw=load(path)['tracklets']
    positions=defaultdict(list);filled=set();frames=defaultdict(list)
    for tr in raw:
        k=tr['local_track_id']
        for o in tr['observations']:
            f=int(o['frame_idx']);positions[f].append((k,o['bbox_xyxy']))
            if o.get('interpolated',False):filled.add((f,k))
    acc=mm.MOTAccumulator(auto_id=True)
    for i in range(n_frames):
        truth=gt.get(i,[]);det=positions[i]
        pids=[a['gt_id'] for a in truth];tids=[k for k,_ in det]
        for p in pids:frames[p].append(i)
        dist=1.-iou([a['bbox_xyxy'] for a in truth],[b for _,b in det]);dist[dist>.5]=np.nan
        acc.update(pids,tids,dist)
    ev=acc.events;items=ev[ev.Type.isin(['SWITCH','MATCH'])]
    results={(int(i),int(p)):int(h) for (i,_),p,h in zip(items.index,items.OId,items.HId)}
    n=sum(len(v) for v in gt.values())
    assert len(results)==n-mot['FN'] and int((items.Type=='SWITCH').sum())==mot['IDSW']
    count=Counter()
    for pid,idx in frames.items():
        for span in np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1):
            for start in range(0,len(span)-49,50):
                obs=[(f,results.get((f,pid))) for f in span[start:start+50]]
                votes=Counter(k for _,k in obs if k is not None)
                best=max(votes.values(),default=0)
                count['windows']+=1;count['continuous']+=int(best==50)
                count['measured']+=int(best==50 and not any(v in filled for v in obs))
                count['same80']+=int(best>=40);count['missed']+=int(best==0);count['changed']+=int(len(votes)>1)
    return {k:count[k] for k in ('windows','continuous','measured','same80','missed','changed')}
def block(s,scene,c,gt,seal):
    n=len(sample(s,c));dest=CACHE/f'continuity/{s}_{c}.json'
    data=seal[s,c];must(tracks_path(s,c),data['source']);must(alternate(s,c),data['sha256'])
    sig=data['source']+data['sha256']+sha(Path(__file__))+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
    if dest.exists() and load(dest)['sig']==sig:return load(dest)['rows']
    records=[]
    for method,path in [('B8',tracks_path(s,c)),('B9-S',alternate(s,c))]:
        metric=evaluate_single_cam_mot(path,gt,num_frames=n)
        record=continuity(path,gt,n,metric)
        records.append(dict(scene=scene,clip=s,cam=c,method=method,idf1=metric['IDF1'],mota=metric['MOTA'],
            switches=metric['IDSW'],missed_boxes=metric['FN'],false_boxes=metric['FP'],fragments=metric['FM'],**record))
    assert records[0]['windows']==records[1]['windows']
    save(dest,dict(rows=records,sig=sig))
    return records
def summary(rows):
    r={k:sum(q[k] for q in rows) for k in ['switches','missed_boxes','false_boxes','fragments','windows','continuous','measured','same80','missed','changed']}
    for k in ['idf1','mota']:r[k+'_macro']=round(float(np.mean([q[k] for q in rows])),6)
    for k in ['continuous','measured','same80','missed','changed']:
        r[k+'_rate']=round(r[k]/r['windows'],7) if r['windows'] else None
    return r
