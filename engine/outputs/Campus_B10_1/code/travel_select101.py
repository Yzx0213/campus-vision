"""Travel prior vs historical scores, using only disjoint dev and val for parameter selection."""
from travel101 import *
from predict101 import bank,context,make_scores
from score101 import labels,quick,ordering,packed
from develop101 import targets
def choose():
    spec=dict(selection=load(D/'design/context_selection.json')['selected'],
              initial={k:q['recipe'] for k,q in load(D/'design/route_selection.json')['selected'].items()})
    banks=[]
    for s in ('dev','val'):
        assert all(not (a<=i<b) for a,b in load(B8/'priors.json')['spans'] for i in sample(s,12))
        keys,z,_=bank(s,'corridor',[]);z.update(context(s,'corridor'))
        seen,y=labels(s,'corridor');assert keys==seen
        banks.append((make_scores(z,'corridor',spec),for_clip(s),y))
    rows=[]
    grid=[(0.,0.,0.),(1.,0.,0.)]+[(b,w,p) for b in (0.,.5,1.) for w,p in ((.10,.055),(.22,.1),(.40,.16))]
    for b,w,p in grid:
        recipe=dict(blend=b,weight=w,penalty=p)
        ctr=[quick(y,ordering(transit(base,journey,recipe))) for base,journey,y in banks]
        pooled=packed(sum(ctr));m,v=map(packed,ctr)
        rows.append(dict(**recipe,dev=m['correct'],val=v['correct'],**pooled,target=round(targets(pooled),7)))
    among=max(rows[2:],key=lambda x:x['target'])
    best=max(rows,key=lambda x:x['target'])
    for k in rows:print(k['blend'],k['weight'],k['dev'],k['val'],k['correct5'],k['mAP'],k['target'],flush=True)
    emit(R/'travel_selection.csv',rows)
    save(D/'design/travel_selection.json',dict(code=sha(Path(__file__)),predictor=sha(D/'code/travel101.py'),
         prior=sha(D/'design/travel_prior.json'),recipe={k:among[k] for k in ('blend','weight','penalty')},
         table=sha(R/'travel_selection.csv'),best_including_null=best,
         description='Secondary camera-specific hypothesis. Disjoint dev and val only. Best nonzero travel-time correction with full no-effect controls. Never used for unseen cameras.',created=now()))
if __name__=='__main__':choose()
