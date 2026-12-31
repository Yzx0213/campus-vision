"""Lock dual-view ranking and conservative deployment gates before unseen evaluation."""
from b8_apply import verify_tracking,PARTS
from b8_retrieval import *
from src.association.route_search import build,links
import argparse

def freeze():
    verify_tracking()
    path=B/'route_lock.json'
    if path.exists():raise FileExistsError(path)
    routes=load(B/'route_val/choices.json')
    # Corridor uses human decisions only. Plaza requires mutual top-1, an
    # appearance floor, a bidirectional lead and at least 8 synchronized frames.
    for scene in PAIRS:
        routes[scene]['gates']=dict(min_affinity=.70 if scene=='corridor' else .74,
            min_margin=.04 if scene=='corridor' else .045,
            min_geometry=.48 if scene=='corridor' else .46,min_support=1 if scene=='corridor' else 8)
        routes[scene]['auto_merge']=scene=='plaza'
    files=['experiments/b8/'+n for n in ['priors.json','route_val/scores.csv','route_val/ranking.csv','route_val/choices.json','tracking_lock.json']]
    files+=['scripts/b8_prior.py','scripts/b8_retrieval.py','scripts/b8_confirm.py','src/association/route_search.py','src/reid/temporal_retrieval.py']
    dump(path,dict(at=now(),choices=routes,sha={s:sha(ROOT/s) for s in files},selection='Mean of bidirectional Rank-1 and retrieval mAP on B7+B8 validation cohorts. Gates are operating safeguards, not calibrated probabilities.'))
    print('ROUTE LOCKED',now(),flush=True)

def verify_routes():
    verify_tracking()
    doc=load(B/'route_lock.json')
    for k,d in doc['sha'].items():
        if sha(ROOT/k)!=d:raise ValueError(k)
    return doc['choices']

def infer_candidates(e,config):
    score=e.score(**config['config'])
    result=links(e,score,**config['gates'])
    for item in result:
        item['passed_gates']=item['accept']
        item['accept']=bool(item['passed_gates'] and config['auto_merge'])
    top={}
    for k,m in enumerate([score,score.T]):
        for i,t in enumerate(e.tracks[k]):
            order=np.argsort(-m[i])[:5]
            top[t.tracklet_key]=[]
            for j in order:
                u=e.tracks[1-k][j]
                r,c=(i,j) if k==0 else (j,i)
                top[t.tracklet_key].append(dict(key=u.tracklet_key,appearance=round(float(e.raw[r,c]),6),
                    score=round(float(m[i,j]),6),spatial=round(float(e.spatial[r,c]),6),support=int(e.support[r,c]),
                    timing=round(float(e.timing[r,c]),6)))
    return dict(mutual=result,top5=top)

def decide(scenes,parts,versions):
    configs=verify_routes()
    prior=load(B/'priors.json')
    out=B/'candidates';out.mkdir(exist_ok=True)
    for s,scene,version in itertools.product(parts,scenes,versions):
        e=build(scene,*data(scene,s,version),prior)
        props=infer_candidates(e,configs[scene])
        dump(out/f'{s}_{scene}_{version}.json',props)
        print('PROPOSALS',s,scene,version,len(props['mutual']),sum(a['accept'] for a in props['mutual']),flush=True)

def assess(parts):
    configs=verify_routes()
    prior=load(B/'priors.json')
    reports=[];pairs=[]
    for s in parts:
        for scene,version in itertools.product(PAIRS,['B7','B8']):
            pack=info(scene,s,version,prior)
            e,g,shared,ref=pack
            options={'appearance':{},'B7_time':dict(time=.1),'B8_route':configs[scene]['config']}
            rr=report(s,version,pack,options)
            reports+=rr
            result=load(B/f'candidates/{s}_{scene}_{version}.json')
            assert result==infer_candidates(e,configs[scene])
            for scope in ('mutual','auto'):
                matched=[p for p in result['mutual'] if scope=='mutual' or p['accept']]
                known=[p for p in matched if g.get(p['a']) is not None and g.get(p['b']) is not None]
                consistent=[p for p in known if g[p['a']]==g[p['b']]]
                pairs.append(dict(split=s,scene=scene,tracker=version,scope=scope,pairs=len(matched),
                     comparable=len(known),same_label=len(consistent),unknown=len(matched)-len(known)))
            print(s,scene,version,rr[0]['shared'],rr[0]['queries'],[(r['rank1'],r['reid_map']) for r in rr],flush=True)
        write_csv(B/'retrieval.csv',reports)
        write_csv(B/'agreement_diagnostic.csv',pairs)
    print('CONFIRM COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--infer',action='store_true')
    p.add_argument('--assess',action='store_true')
    p.add_argument('--parts',nargs='+',default=PARTS)
    p.add_argument('--versions',nargs='+',default=['B7','B8'])
    a=p.parse_args()
    if a.freeze:freeze()
    if a.infer:decide(PAIRS,a.parts,a.versions)
    if a.assess:assess(a.parts)