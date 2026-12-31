"""Evaluation adapter for valid windows with no common identity. Abstain instead of assigning 0%."""
from b8_production import *
from b8_apply import evaluate
from b8_confirm import info,report,verify_routes

def measured_or_empty(s,version,pack,options):
    e,ground,common,ref=pack
    if common:return report(s,version,pack,options)
    return [dict(split=s,scene=e.scene,tracker=version,method=name,shared=0,queries=0,queries_ab=0,
                 queries_ba=0,gallery_ab=len(e.tracks[1]),gallery_ba=len(e.tracks[0]),rank1=None,rank5=None,
                 reid_map=None,ab=None,ba=None) for name in options]

def assess(parts):
    configs=verify_routes()
    prior=load(B/'priors.json')
    reports=[];pairs=[]
    for s in parts:
        for scene,version in itertools.product(PAIRS,['B7','B8']):
            pack=info(scene,s,version,prior)
            e,g,shared,ref=pack
            options={'appearance':{},'B7_time':dict(time=.1),'B8_route':configs[scene]['config']}
            rr=measured_or_empty(s,version,pack,options)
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
    p.add_argument('--rebuild',action='store_true')
    args=p.parse_args()
    if args.rebuild:
        original()
        evaluate(PARTS)
        decide(PAIRS,PARTS,['B7','B8'])
    assess(PARTS)