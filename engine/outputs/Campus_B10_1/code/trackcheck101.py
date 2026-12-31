"""Detection and within-camera MOT, separate from retrieval. Uses the legacy metric functions."""
from common101 import *
from score101 import ground,allowed,labels
from predict101 import destination,CONFIG
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.det_metrics import evaluate_detection_map
from collections import defaultdict,Counter
import continuity101
def safe(n,d):return round(n/d,7) if d else None
def inspect_camera(s,scene,c):
    allowed(s)
    gt=ground(s,c);ids=sample(s,c);r=load(CACHE/f'receipts/{s}_{c}.json')
    path=CACHE/f'det/{s}_{c}.npz'
    must(path,r['det_file']);must(tracks_path(s,c),r['trk_file'])
    with np.load(path,allow_pickle=False) as f:
        assert list(f['ids'])==ids;det=f['boxes']
    preds=defaultdict(list)
    for i,l,t,u,v,conf in det:preds[int(i)].append(((l,t,u,v),conf))
    ap=evaluate_detection_map(preds,gt,op_conf_thresh=.35)
    m=evaluate_single_cam_mot(tracks_path(s,c),gt,num_frames=len(ids))
    total=sum(len(z) for z in gt.values())
    assert total==ap['total_gt_boxes']
    assert sum(len(x['observations']) for x in tracks(s,c).values())==total-m['FN']+m['FP']
    return dict(scene=scene,clip=s,camera=c,frames=len(ids),gt=total,boxes=len(det),mAP50=ap['mAP@0.5'],
        mAP5095=ap['mAP@0.5:0.95'],tp35=ap['tp@0.5'],fp35=ap['fp@0.5'],fn35=ap['fn@0.5'],
        idf1=m['IDF1'],mota=m['MOTA'],id_switches=m['IDSW'],gt_ids=m['num_gt_ids'],tracklets=m['num_pred_tracks'],
        misses=m['FN'],spurious=m['FP'],fragmentations=m['FM'])
def aggregate(rows):
    q={k:sum(x[k] for x in rows) for k in ('frames','gt','boxes','tp35','fp35','fn35','id_switches','gt_ids','tracklets','misses','spurious','fragmentations')}
    q.update({k+'_macro':round(float(np.mean([r[k] for r in rows])),6) for k in ('mAP50','mAP5095','idf1','mota')})
    q.update(blocks=len(rows),mota_micro=safe(q['gt']-q['misses']-q['spurious']-q['id_switches'],q['gt']),
         switch_rate_k=safe(1000*q['id_switches'],q['gt']-q['misses']),
         precision35=safe(q['tp35'],q['tp35']+q['fp35']),recall35=safe(q['tp35'],q['tp35']+q['fn35']))
    return q
def chain(s,scene,cams,record):
    allowed(s)
    must(destination(s,scene),record['sha256'])
    gt=[[o for obs in ground(s,c).values() for o in obs] for c in cams]
    def usable(d):
        return Counter(z['gt_id'] for z in d if z['bbox_xyxy'][3]-z['bbox_xyxy'][1]>=80)
    common=set(o['gt_id'] for o in gt[0])&set(o['gt_id'] for o in gt[1])
    nr=[usable(k) for k in gt]
    tall={p for p in common if min(n[p] for n in nr)>=24}
    with np.load(destination(s,scene),allow_pickle=False) as pred:
        for threshold in (.3,.5):
            keys,sides=labels(s,scene,threshold)
            assert keys==[pred['one'].tolist(),pred['two'].tolist()]
            joint=(set(sides[0])&set(sides[1]))-{-1}
            assert joint<=common
            for method in ('reference','proposed','quality_multi','uncalibrated','simple_motion'):
                first=set();both=[]
                for side in range(2):
                    a,b=sides[side],sides[1-side];w=pred[f'o{side}_{method}']
                    good=set(a[(a>=0)&(b[w[:,0]]==a)]) if len(b) else set()
                    first|=good;both.append(good)
                yield dict(clip=s,scene=scene,cutoff=threshold,method=method,gt_common=len(common),gt_tall=len(tall),
                    mapped=len(joint),mapped_tall=len(tall&joint),hit_either=len(first),hit_both=len(both[0]&both[1]),
                    hit_either_tall=len(first&tall),hit_both_tall=len(both[0]&both[1]&tall))
def main():
    seal=load(R/'seal.json');must(CONFIG,seal['policy'])
    must(R/'tracking_seal.json',seal['stable'])
    previous=load(R/'tracking_seal.json')
    archive={(p['clip'],p['cam']):p for p in previous['entries']}
    assert len(archive)==32
    sources={(x['clip'],x['scene']):x for x in seal['banks']}
    rows=[];stages=[];continuous=[];summary=[]
    for s,a,cs in clips('new'):
        for c in cs:
            marker=CACHE/f'evaluation/{s}_{c}.json'
            rec=sources[s,a]['sources'][str(c)];must(tracks_path(s,c),rec['tracks'])
            token=sha(Path(__file__))+sha(CACHE/f'receipts/{s}_{c}.json')+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
            if marker.is_file() and load(marker)['token']==token:row=load(marker)['row']
            else:
                row=inspect_camera(s,a,c);save(marker,dict(token=token,row=row))
            rows.append(row);print(s,c,row['idf1'],row['mAP50'],flush=True)
            tracks_=continuity101.block(s,a,c,ground(s,c),archive)
            assert tracks_[0]['idf1']==row['idf1'] and tracks_[0]['switches']==row['id_switches']
            continuous.extend(tracks_)
        stages.extend(chain(s,a,cs,sources[s,a]))
    result=[];agg=[]
    for name in [*PAIR,'known','unseen','overall']:
        groups=(KNOWN if name=='known' else [k for k in PAIR if k not in KNOWN] if name=='unseen' else list(PAIR) if name=='overall' else [name])
        block=[r for r in rows if r['scene'] in groups]
        result.append(dict(scene=name,**aggregate(block)))
        for method in ['B8','B9-S']:
            members=[x for x in continuous if x['scene'] in groups and x['method']==method]
            summary.append(dict(scene=name,method=method,**continuity101.summary(members)))
        for th in (.3,.5):
            for m in sorted(set(x['method'] for x in stages)):
                parts=[r for r in stages if r['scene'] in groups and r['cutoff']==th and r['method']==m]
                d={k:sum(r[k] for r in parts) for k in list(parts[0])[4:]}
                agg.append(dict(scene=name,cutoff=th,method=m,**d,trackable=safe(d['mapped'],d['gt_common']),
                    either=safe(d['hit_either'],d['gt_common']),both=safe(d['hit_both'],d['gt_common'])))
    emit(R/'new/per_camera.csv',rows);emit(R/'new/detection_mot.csv',result)
    emit(R/'new/person_blocks.csv',stages);emit(R/'new/pipeline.csv',agg)
    emit(R/'new/continuity_by_camera.csv',continuous);emit(R/'new/continuity.csv',summary)
if __name__=='__main__':main()
