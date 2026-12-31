"""Secondary retrieval study, separate from OSNet scores and from the final accepted links."""
from __future__ import annotations
from b7_common import *
from collections import defaultdict
from datetime import datetime
from src.reid.temporal_retrieval import interval_gap,rerank
from src.evaluation.reid_metrics import (map_tracklets_to_gt,evaluate_e2e_reid_retrieval,
    _aggregate_directional_cmc,_get_trk_key_and_emb)
import argparse

WEIGHTS=(0.,.10,.20,.35)
def training_prior(scene):
    """Estimate only on the two training spans. The output contains no person identifiers."""
    gaps=[]
    for start,end in ((20,960),(4480,6720)):
        ids=list(range(start,end))
        intervals=[]
        for c in PAIRS[scene]:
            frames=defaultdict(list)
            for frame,people in gt(c,ids).items():
                for p in people:frames[p['gt_id']].append(frame/10.)
            intervals.append({k:(min(t),max(t)) for k,t in frames.items()})
        x,y=intervals
        for k in x.keys()&y.keys():
            gaps.append(float(interval_gap([x[k]],[y[k]])[0,0]))
    if not gaps:raise ValueError(scene)
    center=float(np.median(gaps))
    mad=float(np.median(np.abs(np.array(gaps)-center)))
    overlap=bool(yaml_load(ROOT/'configs'/SPECS[scene])['topology'][0]['overlap'])
    prior=dict(overlap=overlap,median_gap_sec=round(center,4),width_sec=round(max(2.,2*mad),4))
    return dict(prior=prior,shared_events=len(gaps),mad=round(mad,4))

def features(scene,split,version,net,root,lock):
    tr={};emb={};g={}
    if split=='test':
        from b6_reid import _load_tracklets_from_json,_attach_embeddings_from_npz
        proj=ROOT/f'outputs/scout_{scene}_{version.lower()}'
        for c in PAIRS[scene]:
            key=f'cam_{c}'
            tr[key]=_load_tracklets_from_json(proj/f'phase1_tracking/tracks_{key}.json')
        emb=_attach_embeddings_from_npz(sum(tr.values(),[]),proj/'phase2_association/raw_tracklet_embeddings.npz')
    else:
        from b7_freeze import comparison
        for c in PAIRS[scene]:
            key=f'cam_{c}'
            path=E/(f"val_tracks/{lock['tracker']}_{c}.json" if split=='val' else f"fresh/{version}_cam_{c}.json")
            tta=lock['flip_tta'] if version=='B7' else False
            tr[key],pair=comparison(net,c,path,split=split,root=root,need_flip=tta)
            emb.update(pair[int(tta)])
    for c in PAIRS[scene]:
        ids=frame_list(c,split)
        key=f'cam_{c}'
        assert all(o.source_frame==ids[o.frame_idx] for t in tr[key] for o in t.observations)
        g[key]=gt(c,ids)
    return tr,emb,g

def direction(order,labels,ng):
    ids=np.asarray(labels,dtype=bool)
    hits=np.take_along_axis(ids,order,axis=1)
    if not len(hits):return dict(num_queries=0,num_gallery=ng,**{'Rank-1':0.,'Rank-5':0.,'Rank-10':0.,'mAP':0.})
    assert hits.any(axis=1).all()
    precision=hits.cumsum(axis=1)/np.arange(1,ng+1)
    ap=(precision*hits).sum(axis=1)/hits.sum(axis=1)
    return dict(num_queries=len(hits),num_gallery=ng,mAP=round(float(ap.mean()),4),
        **{f'Rank-{k}':round(float(hits[:,:k].any(axis=1).mean()),4) for k in (1,5,10)})

def evaluate(data,prior,weights):
    tr,emb,g=data
    cams=list(tr)
    ground=map_tracklets_to_gt(tr,g,iou_thresh=.50,min_match_ratio=.30)
    ref=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=emb,cam_a=cams[0],cam_b=cams[1],direction='both')
    table={}
    for c in cams:
        records=[]
        for t in tr[c]:
            k,z=_get_trk_key_and_emb(t,emb)
            if z is not None:
                o=t.observations
                records.append((ground.get(k),z,(o[0].source_frame/10.,o[-1].source_frame/10.)))
        table[c]=records
    shared=set.intersection(*({v[0] for v in table[c] if v[0] is not None} for c in cams))
    assert len(shared)==ref['shared_eval_ids']
    dirs={w:[] for w in weights}
    for a,b in (cams,cams[::-1]):
        q=[v for v in table[a] if v[0] in shared]
        gallery=table[b]
        if not q:
            for w in weights:dirs[w].append(direction(np.empty((0,len(gallery)),int),np.empty((0,len(gallery)),bool),len(gallery)))
            continue
        # Only the evaluator sees the mapping to GT. Rank every gallery item, including unmatched tracks.
        sim=np.stack([v[1] for v in q])@np.stack([v[1] for v in gallery]).T
        truth=[[v[0]==u[0] for v in gallery] for u in q]
        for w in weights:
            scores=rerank(sim,[v[2] for v in q],[v[2] for v in gallery],weight=w,prior=prior)
            dirs[w].append(direction(np.argsort(-scores,axis=1),truth,len(gallery)))
    output=[]
    for w,results in dirs.items():
        x,_=_aggregate_directional_cmc(*results)
        if w==0:assert x==ref['macro_avg'],(x,ref['macro_avg'])
        output.append(dict(weight=w,shared=len(shared),queries=x['num_queries'],queries_ab=results[0]['num_queries'],queries_ba=results[1]['num_queries'],
             gallery_ab=results[0]['num_gallery'],gallery_ba=results[1]['num_gallery'],rank1=x['Rank-1'],rank5=x['Rank-5'],reid_map=x['mAP']))
    return output
def setup_net():
    from b7_freeze import OSNetExtractor
    cfg=yaml_load(ROOT/'configs/b7_corridor.yaml')['reid']
    return OSNetExtractor(weights_path=ROOT/'weights'/cfg['weights'],arch=cfg['arch'],input_size=tuple(cfg['input_size']),batch_size=64,device='cuda:0')

def run(split,source):
    lock=check_lock()
    path=E/'time_lock.json'
    if split=='val':
        if path.exists():raise FileExistsError(path)
        study={sc:training_prior(sc) for sc in PAIRS}
        weights=WEIGHTS
    else:
        selection=load(path)
        for name,digest in selection['sha'].items():assert sha(ROOT/name)==digest,name
        study=selection['study']
        weights=sorted({0.,selection['weight']})
    net=None if split=='test' else setup_net()
    out=[]
    for scene in PAIRS:
        for version in (['B7'] if split=='val' else ['B6','B7']):
            data=features(scene,split,version,net,source if split=='fresh' else D,lock)
            result=evaluate(data,study[scene]['prior'],weights)
            if split!='fresh':
                old=rows(E/('reid_val.csv' if split=='val' else 'reid.csv'))
                check=next(x for x in old if x['scene']==scene and (x.get('version')==version or (split=='val' and int(x['tta'])==int(lock['flip_tta']))))
                for k in ('shared','queries','rank1','rank5','reid_map'):assert result[0][k]==float(check[k]),(k,check[k],result[0][k])
            out.extend(dict(split=split,scene=scene,version=version,**x) for x in result)
            print(split,scene,version,[(r['shared'],r['queries'],r['weight'],r['rank1'],r['reid_map']) for r in result],flush=True)
    write_csv(E/f'time_{split}.csv',out)
    if split=='val':
        objectives={}
        for w in weights:
            eligible=[.5*(r['rank1']+r['reid_map']) for r in out if r['shared']>=3 and r['queries']>=8 and r['weight']==w]
            objectives[w]=float(np.mean(eligible)) if eligible else 0.
        win=min(w for w,v in objectives.items() if v>=max(objectives.values())-.005)
        links=[E/'time_val.csv',E/'lock.json',ROOT/'src/reid/temporal_retrieval.py',Path(__file__),E/'time_protocol.json']
        cfg=dict(at=datetime.now().astimezone().isoformat(),weight=win,objectives=objectives,study=study,
            sha={p.resolve().relative_to(ROOT).as_posix():sha(p) for p in links})
        dump(path,cfg)
        print('TIME FROZEN',win,objectives)
    if all((E/f'time_{s}.csv').is_file() for s in ('test','fresh')):
        write_csv(E/'time_search.csv',rows(E/'time_test.csv')+rows(E/'time_fresh.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['val','test','fresh'])
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    if a.stage=='fresh' and a.source is None:p.error('Use --source for fresh')
    run(a.stage,a.source)
