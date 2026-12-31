"""Full-gallery paired retrieval and abstention. Freeze optics, gates and ranking on development data."""
from b9_descriptors import *
from src.association.multiview import Bank,proposals
from src.evaluation.reid_metrics import map_tracklets_to_gt,_aggregate_directional_cmc
from b7_time_search import direction
from itertools import product
from math import sqrt

def reference(scene):return load(B/'route_lock.json')['choices'][scene]['config']
def prepare_bank(scene,s,v):
    tr,z=scene_data(scene,s,v)
    return tr,Bank(scene,tr,z,load(B/'priors.json'),reference(scene))

def options(scene):
    d={'B8_route':dict(mode='reference')}
    corridor=scene=='corridor'
    for tag,color,views,local,motion in [('portrait',.0,.66,.32,0.),('palette',.13,.40,.32,.03),
                       ('velocity',.045,.46,.24,.105),('pose',.08,.65,.40,.065),('plain',.12,.30,.0,0.)]:
        for g in ([.12,.27,.43,.68] if corridor else [.16,.31,.54,.86]):
            d[f'{tag}_{g}']=dict(mode='multi',color=color,views=views,local=local,motion=motion,
                reciprocal=.16 if local else 0.,geo=g,timing=.04 if corridor else .08)
    return d

def evaluation_data(group,bk,s):
    camera_ids=PAIRS[bk.scene]
    gtdata={f'cam_{c}':truth(c,s) for c in camera_ids}
    gtids=map_tracklets_to_gt(group,gtdata,iou_thresh=.50,min_match_ratio=.30)
    e=bk.e
    common=set.intersection(*({gtids.get(t.tracklet_key) for t in items} for items in e.tracks))-{None}
    directions=[]
    for side in [0,1]:
        q,g=e.tracks[side],e.tracks[1-side]
        idx=[k for k,t in enumerate(q) if gtids.get(t.tracklet_key) in common]
        labels=np.array([[gtids[q[k].tracklet_key]==gtids.get(u.tracklet_key) for u in g] for k in idx],bool).reshape(len(idx),len(g))
        directions.append((idx,labels))
    return len(common),directions,gtids

def compute(bk,ev,weights,s,v,name):
    shared,directions,_=ev
    matrix=bk.score(**weights)
    entries=[];hits=[0,0];top5=[0,0]
    for k,S in enumerate([matrix,matrix.T]):
        idx,truths=directions[k]
        order=np.argsort(-S[idx],axis=1,kind='stable')
        h=np.take_along_axis(truths,order,axis=1)
        hits[k]=int(h[:,:1].sum());top5[k]=int(h[:,:5].any(axis=1).sum())
        entries.append(direction(order,truths,S.shape[1]))
    x,_=_aggregate_directional_cmc(*entries)
    a,b=entries
    return dict(part=s,scene=bk.scene,version=v,route=name,shared=shared,queries=x['num_queries'],
        queries_ab=a['num_queries'],queries_ba=b['num_queries'],gallery_ab=a['num_gallery'],gallery_ba=b['num_gallery'],
        rank1=x['Rank-1'] if shared else None,rank5=x['Rank-5'] if shared else None,reid_map=x['mAP'] if shared else None,
        correct1=sum(hits),correct5=sum(top5),ab=a['Rank-1'] if shared else None,ba=b['Rank-1'] if shared else None)

def tune():
    from b9_inference import check_mot
    check_mot()
    dest=N/'lock_search.json'
    if dest.exists():raise FileExistsError(dest)
    allrows=[];settings={};objectives=[]
    for scene in PAIRS:
        opts=options(scene)
        for s,v in product(['val','dev','fit'],['B8','B9']):
            tr,bk=prepare_bank(scene,s,v)
            ev=evaluation_data(tr,bk,s)
            r=[compute(bk,ev,params,s,v,key) for key,params in opts.items()]
            allrows.extend(r)
            print('DEVELOPMENT',scene,s,v,r[0]['queries'],flush=True)
        for key in opts:
            data=[r for r in allrows if r['scene']==scene and r['route']==key and r['queries']>0]
            if not data:raise ValueError('No common validation identity')
            weights=[sqrt(min(25,r['queries']))*dict(val=2.,dev=1.,fit=.65)[r['part']]*(1. if r['version']=='B9' else .65) for r in data]
            values={k:float(np.average([r[k] for r in data],weights=weights)) for k in ['rank1','rank5','reid_map']}
            objective=.45*values['rank1']+.20*values['rank5']+.35*values['reid_map']
            objectives.append(dict(scene=scene,config=key,**values,objective=round(objective,8)))
        ranked=sorted((r for r in objectives if r['scene']==scene),key=lambda u:-u['objective'])
        best=ranked[0];ref=next(r for r in ranked if r['config']=='B8_route')
        winner=best if best['objective']>=ref['objective']+.002 else ref
        print(scene,'chosen',winner,'base',ref,flush=True)
        settings[scene]=dict(tag=winner['config'],weights=opts[winner['config']],auto=scene=='plaza',
            gates=dict(min_affinity=.74,min_margin=.045,min_geometry=.48,min_support=9 if scene=='plaza' else 1))
    write_csv(N/'search_dev.csv',allrows);write_csv(N/'search_ranking.csv',objectives)
    files=['scripts/b9_retrieval.py','scripts/b9_descriptors.py','src/association/multiview.py',
        'src/association/route_search.py','experiments/b8/priors.json','experiments/b8/route_lock.json',
        'experiments/b9/lock_mot.json','experiments/b9/search_dev.csv','experiments/b9/search_ranking.csv']
    dump(dest,dict(at=now(),selection=settings,sha={k:sha(ROOT/k) for k in files}))
    print('SEARCH LOCKED',flush=True)
def verify_search():
    obj=load(N/'lock_search.json')
    for n,v in obj['sha'].items():
        if sha(ROOT/n)!=v:raise ValueError(n)
    return obj['selection']
def assess(parts):
    settings=verify_search();rr=[];qc=[]
    out=N/'candidates';out.mkdir(exist_ok=True)
    for s in parts:
        for scene in PAIRS:
            for v in ['B8','B9']:
                tr,bk=prepare_bank(scene,s,v)
                config=settings[scene]
                pred=proposals(bk,config)
                dump(out/f'{s}_{scene}_{v}.json',pred)
                ev=evaluation_data(tr,bk,s)
                result=[compute(bk,ev,p,s,v,k) for k,p in [('appearance',dict(mode='appearance')),('B8_route',dict(mode='reference')),('B9_route',config['weights'])]]
                if v=='B8' and s in KNOWN:
                    old=next(r for r in rows(B/'retrieval.csv') if r['split']==s and r['scene']==scene and r['tracker']=='B8' and r['method']=='B8_route')
                    for key in ['queries','shared','gallery_ab','gallery_ba','rank1','rank5','reid_map']:
                        if old[key]=='':assert result[1][key] is None
                        else:assert abs(float(old[key])-result[1][key])<.00011,(s,scene,key,old[key],result[1][key])
                assert len({(r['queries'],r['gallery_ab'],r['gallery_ba']) for r in result})==1
                rr.extend(result)
                gtids=ev[2]
                for tag in ['mutual','auto']:
                    items=[p for p in pred['mutual'] if tag=='mutual' or p['accept']]
                    comparable=[p for p in items if gtids.get(p['a']) is not None and gtids.get(p['b']) is not None]
                    same=sum(gtids[p['a']]==gtids[p['b']] for p in comparable)
                    qc.append(dict(part=s,scene=scene,version=v,gate=tag,count=len(items),comparable=len(comparable),agree=same))
                print('SEARCH',s,scene,v,ev[0],result[0]['queries'],[(r['rank1'],r['rank5']) for r in result],len(items),same,flush=True)
        write_csv(N/'search.csv',rr)
        write_csv(N/'agreement.csv',qc)
    print('SEARCH SCORED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--select',action='store_true');p.add_argument('--evaluate',action='store_true')
    p.add_argument('--parts',nargs='+',default=BENCH)
    args=p.parse_args()
    if args.select:tune()
    if args.evaluate:assess(args.parts)