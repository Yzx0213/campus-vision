"""Paired B8 diagnostic retrieval on immutable complete galleries. GT is used only for scoring."""
from b8_features import *
from src.association.route_search import build,links
from b7_time_search import direction
from src.evaluation.reid_metrics import map_tracklets_to_gt,_aggregate_directional_cmc,evaluate_e2e_reid_retrieval
import itertools
import argparse

def methods(scene):
    result={'appearance':{},'B7_time':dict(time=.10)}
    for name,center,local,mutual in [('physical',0.,0.,0.),('relative',0.,.40,.20),('center',.65,.35,.15)]:
        for strength in (.20,.40,.70,1.10):
            result[f'{name}_{strength:.2f}']=dict(time=.035 if scene=='corridor' else .08,weight=strength,center=center,local=local,reciprocal=mutual)
    return result

def info(scene,s,version,prior):
    tr,emb=data(scene,s,version)
    e=build(scene,tr,emb,prior)
    g={f'cam_{c}':load_data(c,s) for c in PAIRS[scene]}
    ground=map_tracklets_to_gt(tr,g,iou_thresh=.50,min_match_ratio=.30)
    shared=set.intersection(*({ground.get(t.tracklet_key) for t in group} for group in e.tracks))-{None}
    ref=evaluate_e2e_reid_retrieval(tracklets_by_cam=tr,gt_by_cam=g,embeddings_by_key=emb,cam_a=list(tr)[0],cam_b=list(tr)[1],direction='both')
    assert len(shared)==ref['shared_eval_ids']
    return e,ground,shared,ref

def report(s,version,info,options):
    e,ground,shared,ref=info
    entries=[]
    for name,kwargs in options.items():
        S=e.score(**kwargs)
        directions=[]
        for k,sim in enumerate([S,S.T]):
            a,b=e.tracks[k],e.tracks[1-k]
            ids=[i for i,t in enumerate(a) if ground.get(t.tracklet_key) in shared]
            truth=[[ground[a[i].tracklet_key]==ground.get(t.tracklet_key) for t in b] for i in ids]
            directions.append(direction(np.argsort(-sim[ids],axis=1),truth,len(b)))
        x,_=_aggregate_directional_cmc(*directions)
        if name=='appearance' and shared:assert x==ref['macro_avg'],(x,ref['macro_avg'])
        a,b=directions
        r=dict(split=s,scene=e.scene,tracker=version,method=name,shared=len(shared),queries=x['num_queries'],
                   queries_ab=a['num_queries'],queries_ba=b['num_queries'],gallery_ab=a['num_gallery'],gallery_ba=b['num_gallery'],
                   rank1=x['Rank-1'],rank5=x['Rank-5'],reid_map=x['mAP'],ab=a['Rank-1'],ba=b['Rank-1'])
        if s in ('val','test','fresh') and version=='B7' and name in ('appearance','B7_time'):
            old=next(row for row in rows(E/f'time_{s}.csv') if row['scene']==e.scene and row['version']=='B7' and float(row['weight'])==kwargs.get('time',0.))
            for key in ('shared','queries','gallery_ab','gallery_ba','rank1','rank5','reid_map'):
                if float(old[key])!=r[key]:raise AssertionError((s,name,key,old[key],r[key]))
        entries.append(r)
    assert len({tuple(r[k] for k in ('shared','queries','gallery_ab','gallery_ba')) for r in entries})==1
    return entries

def rank(scene,versions):
    opts=methods(scene)
    reports=[];objects=[]
    for version in versions:
        pack=info(scene,'val',version,load(B/'priors.json'))
        objects.append(pack)
        reports+=report('val',version,pack,opts)
    values=[]
    for name in opts:
        subset=[r for r in reports if r['method']==name and r['queries']>0]
        values.append(dict(scene=scene,method=name,objective=round(.5*mean(subset,'rank1')+.5*mean(subset,'reid_map'),6),
                           rank1=mean(subset,'rank1'),reid_map=mean(subset,'reid_map')))
    values.sort(key=lambda r:r['objective'],reverse=True)
    win=values[0]['method']
    print(scene,'best on validation',values[:3],flush=True)
    for e,g,shared,ref in objects:
        pairs=links(e,e.score(**opts[win]),min_affinity=.40,min_margin=.02,min_geometry=.18,min_support=1)
        mapped=[(p['appearance'],p['route'],p['support'],p['margin'],p['accept'],g.get(p['a'])==g.get(p['b'])) for p in pairs if g.get(p['a']) is not None and g.get(p['b']) is not None]
        print('validation',len(shared),'shared',len(pairs),'mutual',sum(p['accept'] for p in pairs),'provisional','comparable',len(mapped),mapped[:14],flush=True)
    return reports,values,win

def select(versions):
    assert not (B/'route_lock.json').exists()
    reports=[];ranks=[];winners={}
    for scene in PAIRS:
        a,b,k=rank(scene,versions)
        reports+=a;ranks+=b;winners[scene]=k
    where=B/('route_dev' if len(versions)==1 else 'route_val')
    where.mkdir(exist_ok=True)
    write_csv(where/'scores.csv',reports)
    write_csv(where/'ranking.csv',ranks)
    dump(where/'choices.json',{scene:dict(key=k,config=methods(scene)[k]) for scene,k in winners.items()})
    print('VALIDATION DONE',versions)

if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('--versions',nargs='+',default=['B7','B8'])
    select(pp.parse_args().versions)