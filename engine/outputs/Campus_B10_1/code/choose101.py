"""Select a small context extension without consulting history, test or bootstrap labels."""
from memo101 import bank
from context101 import *
from score101 import labels,quick,ordering,packed
from develop101 import targets
def measures(scene):
    chosen=load(D/'design/route_selection.json')['selected']
    base=chosen[scene]['recipe'];testscene='plaza' if scene=='unseen' else scene
    # For the export protocol use the generic timing prior instead of the plaza prior.
    grid=[(x,y) for x in ([0.,.18,.42] if scene!='corridor' else [0.]) for y in (0.,.78)]
    recipes=[dict(base,sync=sync,bridge=br) for sync,br in grid]
    if scene=='corridor':
        recipes.extend([dict(method='base',sync=0.,bridge=v) for v in [0.,.78]])
    totals=[[np.zeros(4),np.zeros(4)] for _ in recipes]
    for split,parts in enumerate([DEV,VAL]):
        for s in parts:
            keys,z,_=bank(s,testscene,[]);z.update(context(s,testscene))
            if scene=='unseen':
                items=[selected(s,c) for c in PAIR[testscene]]
                z['time'],z['gap']=generic_score(*items)
            k,y=labels(s,testscene);assert k==keys
            for i,cfg in enumerate(recipes):
                totals[i][split]+=quick(y,ordering(integrate(z,scene,cfg)))
    results=[]
    for i,(cfg,records) in enumerate(zip(recipes,totals)):
        entries=[packed(r) for r in records]
        # The two-query validation fold in the corridor cannot carry half the objective.
        pooled=targets(packed(sum(records)))
        macro=.5*sum(map(targets,entries))
        total=round(.8*pooled+.2*macro,7)
        results.append(dict(scene=scene,recipe=i,cfg=json.dumps(cfg,sort_keys=True),
            **{f'{s}_{k}':v for s,x in zip(['dev','val'],entries) for k,v in x.items()},
            objective=total))
    ix=max(range(len(results)),key=lambda i:results[i]['objective'])
    if results[ix]['objective']<results[0]['objective']+.005:ix=0
    print(scene,ix,recipes[ix],flush=True)
    for r in results:print(r['recipe'],r['dev_correct'],r['val_correct'],r['dev_mAP'],r['val_mAP'],r['objective'],flush=True)
    return recipes[ix],results
def main():
    log=[];sel={}
    for scene in (*KNOWN,'unseen'):
        cfg,rows=measures(scene);log+=rows;sel[scene]=cfg
    emit(R/'context_selection.csv',log)
    save(D/'design/context_selection.json',dict(selected=sel,timestamp=now(),code=sha(Path(__file__)),
        source=sha(D/'design/route_selection.json'),context=sha(D/'code/context101.py'),
        criterion='0.8 pooled + 0.2 mean of two splits on development and validation only, minimum improvement 0.005. Same target as route selection. No history or sequence 1 labels.',table=sha(R/'context_selection.csv')))
if __name__=='__main__':main()
