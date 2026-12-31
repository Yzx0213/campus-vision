"""Grade the additional camera pairs. Pair labels require an intact extension seal."""
from transfer101 import *
from transfer_metrics101 import read_prediction,report
from src.evaluation.scout_gt import load_scout_mot_gt
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.det_metrics import evaluate_detection_map
from continuity101 import continuity
from collections import defaultdict,Counter
from functools import lru_cache
def verified():
    guard()
    stamp=load(XSEAL)
    must(XLOCK,stamp['policy']);must(CONFIG,stamp['primary']);must(XROOT/'extract_status.json',stamp['subset'])
    assert len(stamp['reports'])==24
    assert set((r['clip'],r['scene']) for r in stamp['reports'])==set((s,k) for s in XTIME for k in XPAIR)
    for row in stamp['reports']:
        s,scene=row['clip'],row['scene']
        must(path(s,scene),row['sha256'])
        for c in XPAIR[scene]:
            src=row['sources'][str(c)]
            must(tracks_path(s,c),src['tracks']);must(desc_path(s,c),src['descriptors'])
            must(CACHE/f'det/{s}_{c}.npz',src['det'])
    return stamp
@lru_cache(maxsize=4)
def ground_ext(s,c,seal):
    must(XSEAL,seal);stamp=load(XSEAL)
    assert stamp['policy']==sha(XLOCK) and len(stamp['reports'])==24
    assert s in XTIME and c in sum(XPAIR.values(),[])
    return load_scout_mot_gt(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt',source_frame_ids=sample(s,c))
def scopes():
    return {**{k:[k] for k in XPAIR},**XH['categories'],**{k:[s for s,v in XH['topology'].items() if v==k] for k in ['overlap','transit']},'overall':list(XPAIR)}
def retrieval():
    stamp=verified();seal=sha(XSEAL)
    end=[]
    def truth(rec,th):
        s,sc=rec['clip'],rec['scene']
        keys,orders,gates,aux=read_prediction(path(s,sc),rec)
        sources={};gt={};present=[]
        for i,c in enumerate(XPAIR[sc]):
            tag=f'cam_{c}';group=selected(s,c);assert list(group)==keys[i]
            sources[tag]=[dict(**{**t,'tracklet_key':k}) for k,t in group.items()]
            gt[tag]=ground_ext(s,c,seal)
            present.append({o['gt_id'] for persons in gt[tag].values() for o in persons})
        mapping=map_tracklets_to_gt(sources,gt,iou_thresh=.50,min_match_ratio=th)
        y=[np.array([mapping[k] if mapping.get(k) is not None else -1 for k in kl],int) for kl in keys]
        joint=set.intersection(*present);mapped=(set(y[0])&set(y[1]))-{-1}
        assert mapped<=joint
        for name in ('osnet','auto','landmark','time','routed','velocity','motion'):
            found=[]
            for side in range(2):
                a,b=y[side],y[1-side]
                good=set(a[(a>=0)&(b[orders[name][side][:,0]]==a)]) if len(b) else set()
                found.append(good)
            end.append(dict(clip=s,scene=sc,cutoff=th,method=name,gt_common=len(joint),mapped=len(mapped),
                either=len(found[0]|found[1]),both=len(found[0]&found[1])))
        return keys,y,orders,gates,aux
    output=report(XDIR,stamp['reports'],scopes(),truth,CONTRASTS)
    emit(XDIR/'person_blocks.csv',end)
    rows=[]
    for scene,groups in scopes().items():
        for th in (.30,.50):
            for m in sorted(set(q['method'] for q in end)):
                ff=[q for q in end if q['scene'] in groups and q['method']==m and q['cutoff']==th]
                rows.append(dict(scene=scene,cutoff=th,method=m,**{k:sum(q[k] for q in ff) for k in ['gt_common','mapped','either','both']}))
    emit(XDIR/'pipeline.csv',rows)
def detection():
    stamp=verified();seal=sha(XSEAL);rows=[]
    for rec in stamp['reports']:
        s,sc=rec['clip'],rec['scene']
        for c in XPAIR[sc]:
            dest=XROOT/f'mot/{s}_{c}.json'
            token=seal+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
            if dest.exists() and load(dest)['token']==token:rows.append(load(dest)['row']);continue
            ids=sample(s,c);g=ground_ext(s,c,seal)
            with np.load(CACHE/f'det/{s}_{c}.npz',allow_pickle=False) as d:
                assert d['ids'].tolist()==ids;a=d['boxes']
            boxes=defaultdict(list)
            for f,l,t,r,b,score in a:boxes[int(f)].append(((l,t,r,b),score))
            info=load(CACHE/f'receipts/{s}_{c}.json')
            ap=evaluate_detection_map(boxes,g,op_conf_thresh=.35)
            path_=tracks_path(s,c)
            q=evaluate_single_cam_mot(path_,g,num_frames=len(ids))
            runs=continuity(path_,g,len(ids),q)
            row=dict(scene=sc,clip=s,cam=c,frames=len(ids),gt=sum(map(len,g.values())),tracks=info['tracks'],described=info['described'],
               ap50=ap['mAP@0.5'],ap5095=ap['mAP@0.5:0.95'],idf1=q['IDF1'],mota=q['MOTA'],switches=q['IDSW'],fragments=q['FM'],fn=q['FN'],fp=q['FP'],**runs)
            rows.append(row);save(dest,dict(token=token,row=row))
            print(s,c,row['idf1'],row['ap50'],flush=True)
    agg=[]
    for name,sg in scopes().items():
        ff=[q for q in rows if q['scene'] in sg]
        stats={k:sum(q[k] for q in ff) for k in ['frames','gt','tracks','described','switches','fragments','fn','fp','windows','continuous','measured','same80','missed','changed']}
        for k in ['idf1','mota','ap50','ap5095']:stats[k]=round(float(np.mean([q[k] for q in ff])),6)
        agg.append(dict(scene=name,**stats))
    assert len(rows)==48 and agg[-1]['frames']==36000
    emit(XDIR/'per_camera.csv',rows);emit(XDIR/'detection_mot.csv',agg)
    print(agg[-1],flush=True)
if __name__=='__main__':
    enable()
    if sys.argv[1:]==['--mot']:detection()
    elif not sys.argv[1:]:retrieval()
    else:raise SystemExit('Use no flags for retrieval, --mot for tracking')
