"""Additional plaza retrieval experiment. Keep all gallery items and the published A3 parameters."""
from __future__ import annotations
from b7_common import *
from b7_time_search import features,setup_net,direction,evaluate
from src.evaluation.reid_metrics import map_tracklets_to_gt,_get_trk_key_and_emb,_aggregate_directional_cmc
from src.reid.temporal_retrieval import rerank
from src.association.geometry_cost import GeometryCostEvaluator
from src.data_manager.video_loader import load_cameras_config
import argparse

def setup_geometry():
    cfg=yaml_load(ROOT/'configs/b7_plaza.yaml')['geometry']
    _,specs,_=load_cameras_config(ROOT/'configs'/SPECS['plaza'])
    geo=GeometryCostEvaluator.from_config(cfg,specs=specs,project_root=ROOT)
    assert geo.config.lambda_g==.35
    return geo

def match_bonus(geo,tracks):
    # This function has access to predicted tracks only, no evaluation identities.
    a,b=tracks
    bonus=np.zeros((len(a),len(b)),dtype=float)
    support=0
    for group in tracks:
        for t in group:
            for ob in t.observations:
                ob.timestamp_sec=ob.frame_idx/10.
                ob.timestamp_valid=True
    for i,t in enumerate(a):
        for j,u in enumerate(b):
            if max(t.observations[0].frame_idx-u.observations[-1].frame_idx,u.observations[0].frame_idx-t.observations[-1].frame_idx)>4:continue
            result=geo.evaluate_pair(t,u,overlap=True)
            if result.s_geo is not None and result.w_rel>0:
                bonus[i,j]=geo.config.lambda_g*result.w_rel*result.s_geo
                support+=1
    assert np.isfinite(bonus).all() and (bonus>=0.).all() and (bonus<=.3500001).all()
    return bonus,support

def compare(split,data,geo):
    tr,emb,g=data
    timing=load(E/'time_lock.json')
    prior=timing['study']['plaza']['prior']
    weight=timing['weight']
    ref=evaluate(data,prior,[0,weight])
    cams=list(tr)
    keep=[[t for t in tr[k] if _get_trk_key_and_emb(t,emb)[1] is not None] for k in cams]
    bonus,support=match_bonus(geo,keep)
    labels=map_tracklets_to_gt(tr,g,iou_thresh=.50,min_match_ratio=.30)
    common=set.intersection(*({labels[t.tracklet_key] for t in v} for v in keep))-{None}
    assert len(common)==ref[0]['shared']
    intervals=lambda tt:[(t.observations[0].source_frame/10.,t.observations[-1].source_frame/10.) for t in tt]
    vec=lambda tt:np.stack([_get_trk_key_and_emb(t,emb)[1] for t in tt])
    directions=[[],[],[]]
    for side in (0,1):
        indices=[i for i,t in enumerate(keep[side]) if labels[t.tracklet_key] in common]
        qq=[keep[side][j] for j in indices]
        gg=keep[1-side]
        cosine=vec(qq)@vec(gg).T
        timed=rerank(cosine,intervals(qq),intervals(gg),weight=weight,prior=prior)
        combined=timed+(bonus if side==0 else bonus.T)[indices,:]
        true=[[labels[t.tracklet_key]==labels[u.tracklet_key] for u in gg] for t in qq]
        for scores,values in zip([cosine,timed,combined],directions):
            assert scores.shape==(len(qq),len(gg))
            values.append(direction(np.argsort(-scores,axis=1),true,len(gg)))
    results=[]
    for i,(name,ds) in enumerate(zip(['appearance','time','time_geometry'],directions)):
        x,_=_aggregate_directional_cmc(*ds)
        r=dict(split=split,version='B7',scene='plaza',score=name,shared=len(common),queries=x['num_queries'],rank1=x['Rank-1'],rank5=x['Rank-5'],reid_map=x['mAP'],supported_pairs=support,total_pairs=bonus.size)
        if i<2:
            for k in ('shared','queries','rank1','rank5','reid_map'):assert r[k]==ref[i][k],(k,r,ref[i])
        results.append(r)
        print(split,name,r['queries'],r['rank1'],r['reid_map'],support,flush=True)
    return results

def main(source):
    lock=check_lock()
    geo=setup_geometry()
    scores=compare('test',features('plaza','test','B7',None,D,lock),geo)
    net=setup_net()
    for split,path in [('val',D),('fresh',source)]:
        scores.extend(compare(split,features('plaza',split,'B7',net,path,lock),geo))
    write_csv(E/'geometry_search.csv',scores)
    print('GEOMETRY COMPLETE')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    main(p.parse_args().source)
