"""Post-hoc diagnostics on R. No ranking, threshold choice or prediction updates.
Per-GT opportunity counts are optimistic, not one-to-one TP counts. All exports
are aggregated by scene and side. The original IoU=.5 counts must match the seal.
"""
from collections import Counter, defaultdict
from common101 import *
from cohort101 import annotated,recipe
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from src.tracking.offline_refine import iou

def load_side(c,s,arm,row):
    dest=W/f'repeat/frames_out/{arm}/{s}_{c}'
    name=W/f"repeat/detections/{s}_{c}_{arm}{row['side']}.npz"
    must(name,row['boxes'])
    for part in ['tracks.json','osnet.npz']:must(dest/part,row['track'][part])
    with np.load(name,allow_pickle=False) as f:raw=f['boxes']
    with np.load(dest/'osnet.npz',allow_pickle=False) as f:allowed=set(f['keys'].tolist())
    kept=[dict(t,tracklet_key=key) for t in load(dest/'tracks.json')['tracklets']
          if (key:=groupkey(c,t['local_track_id'])) in allowed]
    assert len(kept)==len(allowed)
    return raw,kept

def single(truth,common,raw,kept):
    out=Counter(n=0,low=0,near=0,hit=0,border=0,border_hits=0,crowd=0,crowd_hits=0,
        tall=0,tall_hits=0,high_score_hits=0,track_possible=0,hit_no_track=0,
        any=0,ten=0,ten_near=0,track_any=0,track_ten=0)
    selected=raw[raw[:,5]>=.05]
    assert np.all(np.diff(selected[:,0])>=0)
    bounds=np.searchsorted(selected[:,0],np.arange(max(truth,default=0)+2))
    frames=defaultdict(list)
    for t in kept:
        for p in t['observations']:frames[p['frame_idx']].append(p['bbox_xyxy'])
    hits,close,seen=Counter(),Counter(),Counter()
    for i,people in truth.items():
        rows=[x for x in people if x['gt_id'] in common]
        if not rows:continue
        pred=selected[bounds[i]:bounds[i+1]]
        boxes=[x['bbox_xyxy'] for x in rows]
        empty=np.zeros(len(boxes))
        match=iou(pred[:,1:5],boxes) if len(pred) else None
        best=match.max(0) if len(pred) else empty
        strong=match[pred[:,5]>=.25].max(0) if np.any(pred[:,5]>=.25) else empty
        possible=iou(frames[i],boxes).max(0) if frames[i] else empty
        other=iou([x['bbox_xyxy'] for x in people],boxes)
        for j,r in enumerate(rows):
            p=r['gt_id'];x1,y1,x2,y2=boxes[j]
            good=bool(best[j]>=.50)
            out['n']+=1;out['hit' if good else ('near' if best[j]>=.20 else 'low')]+=1
            out['high_score_hits']+=int(strong[j]>=.50)
            out['track_possible']+=int(possible[j]>=.50)
            out['hit_no_track']+=int(good and possible[j]<.50)
            for k,yes in [('border',min(x1,y1,1920-x2,1080-y2)<=2),('tall',y2-y1>=50),
                          ('crowd',np.sum(other[:,j]>=.20)>1)]:
                if yes:out[k]+=1;out[k+'_hits']+=int(good)
            if good:hits[p]+=1
            if best[j]>=.20:close[p]+=1
            if possible[j]>=.50:seen[p]+=1
    out.update(any=len(hits),ten=sum(v>=10 for v in hits.values()),
        ten_near=sum(v>=10 for v in close.values()),track_any=len(seen),
        track_ten=sum(v>=10 for v in seen.values()))
    return out

def check():
    base=R/'repeat';h=recipe('repeat');sig=load(base/'seal.json')
    cameras={(x['clip'],x['camera'],x['arm']):x for x in sig['cameras']}
    sides=defaultdict(Counter);joint=defaultdict(Counter)
    for s,interval in h['test'].items():
        for scene,cams in h['pairs'].items():
            truth=[annotated(c,*interval) for c in cams]
            common=set.intersection(*[{v['gt_id'] for rows in g.values() for v in rows} for g in truth])
            for arm in ('old','far'):
                cache=[load_side(c,s,arm,cameras[s,c,arm]) for c in cams]
                for c,g,(raw,kept) in zip(cams,truth,cache):
                    sides[scene,c,arm].update(single(g,common,raw,kept))
                for thresh in (.3,.4,.5,.6):
                    for cut in (.3,.5):
                        ids=[]
                        for c,g,(_,kept) in zip(cams,truth,cache):
                            tag='cam_'+str(c)
                            assigned=map_tracklets_to_gt({tag:kept},{tag:g},iou_thresh=thresh,min_match_ratio=cut)
                            ids.append(common&set(assigned.values()))
                        a,b=ids
                        joint[scene,arm,thresh,cut].update(common=len(common),a=len(a),b=len(b),both=len(a&b))
        print('checked',s,flush=True)
    rows=[dict(scene=sc,camera=c,arm=arm,**z) for (sc,c,arm),z in sides.items()]
    sensitivity=[dict(scene=sc,arm=arm,iou=t,cutoff=cut,**z) for (sc,arm,t,cut),z in joint.items()]
    for ref in table(base/'funnel.csv'):
        sc,arm,cut=ref['scene'],ref['arm'],float(ref['cutoff'])
        j=joint[sc,arm,.5,cut]
        for a,b in [('common','present_joint'),('a','mapped_a'),('b','mapped_b'),('both','mapped_joint')]:
            assert j[a]==int(ref[b]),(sc,arm,a)
        for c,side in zip(h['pairs'][sc],'ab'):
            z=sides[sc,c,arm]
            assert z['any']==int(ref['box_'+side]) and z['ten']==int(ref['boxes10_'+side])
            assert z['hit']+z['near']+z['low']==z['n']
    for f,values in [('opportunities',rows),('iou_sensitivity',sensitivity)]:emit(base/(f+'.csv'),values)
    save(base/'diagnosis.json',dict(done=now(),description='Post-hoc. Best available overlap per common GT observation. Crowd = at least one other annotation with IoU >= .20. Border = within 2 px. Same sealed tracks, ranking untouched.',
        files={f:sha(base/f) for f in ('seal.json','funnel.csv','opportunities.csv','iou_sensitivity.csv')},code=sha(Path(__file__))))
if __name__=='__main__':check()
