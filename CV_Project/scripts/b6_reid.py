"""Check B5 vs B6 retrieval from unstitched tracks and real OSNet embeddings, with fixed test windows."""
from b6_select import *
import yaml
from scripts.run_scout_eval import _load_tracklets_from_json,_attach_embeddings_from_npz
from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval,map_tracklets_to_gt
from src.evaluation.mot_metrics import evaluate_single_cam_mot
import argparse
def matrix(d):
    return {(r['local_track_id'],o['frame_idx']):[o['source_frame'],*o['bbox_xyxy'],o['conf']] for r in d['tracklets'] for o in r['observations']}
def fixed_query_rank(trks,groups,embeds,cams,shared):
    # Evaluate a common set of shared labels; the gallery and retained query counts may still differ.
    rows=[]
    for a,b in [cams,cams[::-1]]:
        pool=[t.tracklet_key for t in trks[b] if t.tracklet_key in embeds]
        def unit(v):return v/max(np.linalg.norm(v),1e-12)
        mx=np.stack([unit(embeds[k]) for k in pool])
        hits=[]
        for t in trks[a]:
            k=t.tracklet_key
            if k not in embeds or groups.get(k) not in shared:continue
            nearest=pool[int((mx@unit(embeds[k])).argmax())]
            hits.append(int(groups.get(nearest)==groups[k]))
        rows.append(dict(top1=sum(hits),queries=len(hits),gallery=len(pool)))
    return rows
def check(sc):
    nums=(12,15) if sc=='corridor' else (23,24)
    cams=[f'cam_{c}' for c in nums]
    metrics=json.loads((ROOT/'experiments/post_fix_baseline/b5_metrics.json').read_bytes())['scenarios'][sc]
    data={};rows=[];trace={}
    for name in ('B5','B6'):
        r=ROOT/f'outputs/scout_{sc}_{name.lower()}'
        pp=r/'phase2_association'
        tr={};g={};info=[]
        for c,k in zip(nums,cams):
            p=r/f'phase1_tracking/tracks_{k}.json'
            d=json.loads(p.read_bytes())
            start=7200 if c<20 else 8400
            ids=list(range(start,start+1200))
            assert d['stats']['processed_frames']==1200
            assert d['stats']['source_frame_ids']==ids
            tr[k]=_load_tracklets_from_json(p)
            g[k]=gt(c,ids)
            if name=='B6':
                obs=matrix(d)
                compare=matrix(json.loads((E/f'test/B6_{k}.json').read_bytes()))
                same=obs==compare
                rec=evaluate_single_cam_mot(p,g[k],num_frames=1200)
                source=json.loads((E/f'test/{k}_test.json').read_bytes())
                expected=next(u for u in source['mot'] if u['mode']=='B6')
                numeric=all(rec[field]==expected[field] for field in ['MOTA','IDF1','FP','FN','IDSW','FM'])
                print('track-check',k,len(obs),len(compare),same,numeric,flush=True)
                info.append(dict(cam=k,obs=len(obs),cached_obs=len(compare),same=same,same_mot=numeric,stats=rec))
                assert numeric and same
        flat=[q for vv in tr.values() for q in vv]
        emb=_attach_embeddings_from_npz(flat,pp/'raw_tracklet_embeddings.npz')
        # The production extractor skips tracks with no sampled crop >=16x32.
        missing=[t for t in flat if t.tracklet_key not in emb]
        from src.reid.osnet_extractor import _sample_observation_indices
        for t in missing:
            for i in _sample_observation_indices(len(t.observations),16):
                l,u,r,b=map(round,t.observations[i].bbox_xyxy)
                assert r-l<16 or b-u<32, f"Unexpected missing embedding {t.tracklet_key}"
        assert len(emb)+len(missing)==len(flat)
        mapping=map_tracklets_to_gt(tr,g,iou_thresh=.5,min_match_ratio=.30)
        def groups(k):
            return {mapping[t.tracklet_key] for t in tr[k] if t.tracklet_key in emb and mapping.get(t.tracklet_key) is not None}
        common=groups(cams[0])&groups(cams[1])
        score=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=emb,cam_a=cams[0],cam_b=cams[1],direction='both')
        assert len(common)==score['shared_eval_ids']
        if name=='B5':
            orig=next(iter(metrics['e2e_reid_tracker_tracklets'].values()))
            for key in ['Rank-1','Rank-5','mAP']:assert score['macro_avg'][key]==orig['macro_avg'][key]
        row=dict(scene=sc,version=name,tracks=len(flat),skipped=len(missing),shared=len(common),queries=score['macro_avg']['num_queries'],rank1=score['macro_avg']['Rank-1'],rank5=score['macro_avg']['Rank-5'],reid_map=score['macro_avg']['mAP'])
        rows.append(row);data[name]=(tr,mapping,emb,common)
        trace[name]={'tracking':info,'retrieval':score}
        print('rank',row,flush=True)
    shared=data['B5'][3]&data['B6'][3]
    for row in rows:
        name=row['version'];tr,gid,em,_=data[name]
        vals=fixed_query_rank(tr,gid,em,cams,shared)
        trace[name]['shared_labels_only']=vals
        row['common_id_count']=len(shared)
        row['common_queries']=sum(v['queries'] for v in vals)
        row['common_id_rank1']=round(sum(v['top1']/v['queries'] for v in vals)*.5,6) if shared else None
    (E/f'verify_{sc}.json').write_text(json.dumps(dict(rows=rows,checks=trace),ensure_ascii=False,indent=2),encoding='utf8')
    return rows
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',choices=['corridor','plaza','both'],default='both')
    opts=parser.parse_args()
    for key in (['corridor','plaza'] if opts.scene=='both' else [opts.scene]):check(key)
    files=[E/f'verify_{sc}.json' for sc in ('corridor','plaza')]
    if all(p.exists() for p in files):write_csv(E/'reid.csv',[q for p in files for q in json.loads(p.read_bytes())['rows']])
