"""Select a non-gait comparator using only sequence_2 development and validation clips."""
from matrix101 import *
from score101 import labels,quick,ordering,packed
def proposals(scene):
    options={'reference':dict(method='base'),'osnet':dict(method='raw')}
    for f in (.40,.75,1.):
        options[f'visual_{f}']=dict(method='visual',dino=f)
    for f in (0.,.4,.75,1.):
        for weight in ((.22,.42,.70) if scene=='corridor' else (.16,.33,.57)):
            for v in range(2):
                spec=dict(method='blend',dino=f,space=weight,tm=.04 if scene=='corridor' else .065)
                if scene=='corridor':spec.update(overlap_penalty=[.0,.13][v])
                else:spec.update(world=[.0,.8][v])
                options[f'blend_{f}_{weight}_{v}']=spec
    return options
def targets(x):
    return 0 if not x['n'] else .60*x['rank1']+.30*x['mAP']+.10*x['rank5']
def readbanks(parts,scene):
    banks={}
    for name in parts:
        for s in labels_for(name):
            keys,z,_=build_inputs(s,scene,[])
            names,y=labels(s,scene)
            assert keys==names
            banks[s]=z,y
    return banks
def compare(banks,scene):
    results=[];opts=proposals(scene)
    for label,cfg in opts.items():
        record=dict(scene=scene,recipe=label);vals=[]
        for parts in [DEV,VAL]:
            rows=[quick(banks[s][1],ordering(make_route(banks[s][0],scene,cfg))) for s in parts]
            r=packed(np.sum(rows,axis=0))
            record.update({f'{parts[0]}_{k}':v for k,v in r.items()})
            vals.append(targets(r))
        record['objective']=round(.45*vals[0]+.55*vals[1],7)
        results.append(record)
    results.sort(key=lambda r:-r['objective'])
    return results,opts
def primary():
    report=[];configs={}
    for scene in KNOWN:
        banks=readbanks(('dev','valid'),scene)
        entries,opts=compare(banks,scene);report+=entries
        top=entries[0];ref=next(i for i in entries if i['recipe']=='reference')
        # A very close tie retains the old score on the known camera pair.
        if top['objective']<ref['objective']+.005:top=ref
        configs[scene]=dict(key=top['recipe'],recipe=opts[top['recipe']])
        if scene=='plaza':
            # Choose an exportable, self-supervised-plus-geometry option without any local homography requirement.
            free=next(o for o in entries if opts[o['recipe']].get('world')==.8 and opts[o['recipe']]['dino']>0)
            configs['unseen']=dict(key=free['recipe'],recipe={**opts[free['recipe']],'world':1.})
        for r in [ref,top]:print('DEV',scene,r,flush=True)
    emit(R/'route_selection.csv',report)
    save(D/'design/route_selection.json',dict(method='Prespecified .45 development and .55 validation; each .60 Rank-1 + .30 mAP + .10 Rank-5. Require 0.005 to switch. Unseen views use best transferable visual and plane candidate on plaza development/validation.',code=sha(Path(__file__)),selected=configs,
         evidence=sha(R/'route_selection.csv'),timestamp=now()))
if __name__=='__main__':primary()
