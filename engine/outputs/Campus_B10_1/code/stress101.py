"""Register and run two CPU-only predeclared extensions without altering the main protocol.

Use constant boxes, track IDs, images, gallery and candidates to isolate a clock error.
Only sequence 2 is used to select the strength of a separate co-presence check.
"""
from common101 import *
from matrix101 import read_visual,evidence
from context101 import build_context
from predict101 import make_route,ordinary,gate
from selfmap101 import infer
from portable101 import rules
from competition101 import penalty,resolve,shift_stream
from transfer_metrics101 import save_prediction
from score101 import quick,packed,labels

LOCK=D/'design/stress.json'
SRC=['stress101','competition101','score_stress101','predict101','matrix101','context101','portable101','selfmap101','transfer_metrics101','score101','expand101','score_transfer101']
DESIGNS=['split','extension_split','selfmap','context_selection','travel_prior']
CLOCK={-30:'early3',-10:'early1',10:'late1',30:'late3'}
MODES=('portable','physical')
WEIGHTS=(0.,.35,.80,1.25)
def filename(extra):
    return R/('extension_stress_seal.json' if extra else 'stress_seal.json')
def path(s,scene):
    return CACHE/f'stress/{s}_{scene}.npz'
def rawdata(s,cams):
    return ([selected(s,c) for c in cams],[desc(s,c) for c in cams],[read_visual(s,c) for c in cams],[calibrations(c) for c in cams])
def matrix(raw,config,topo,lag=0):
    banks,app,vis,cal=raw
    items=[banks[0],shift_stream(banks[1],lag)]
    z=evidence('unseen',(1001,1002),items,app,vis,None,None,'unspecified')
    z.update(build_context(items,app,vis,None))
    auto,hint=infer(z,items,config['recipe'])
    visual=make_route(z,'unseen',dict(method='visual',dino=.4))
    physical=evidence('unseen',(1001,1002),items,app,vis,cal,None,topo)
    physical.update(build_context(items,app,vis,cal))
    _,base,_=rules(physical,items,visual,config['recipe'],topo,cal,config['speed'])
    return dict(portable=auto[config['choice']],physical=base,appearance=visual),z,physical
def register(lock=False):
    if (R/'seal.json').exists() or LOCK.exists():raise RuntimeError('Selection has closed')
    selfmap=load(D/'design/selfmap.json')
    config=dict(choice=selfmap['name'],recipe=selfmap['config'],speed=load(D/'design/travel_prior.json')['median_speed'])
    results=[];scales={};blocks=[]
    summary={(mode,w,part):np.zeros(4) for mode in MODES for w in WEIGHTS for part in ['dev','replay']}
    for s in (*DEV,*VAL,*HIST,'other'):
        assert seq(s)==2
        for scene in KNOWN:
            raw=rawdata(s,PAIR[scene]);items=raw[0]
            mats,*_=matrix(raw,config,'transit' if scene=='corridor' else 'overlap')
            keys,y=labels(s,scene,.30)
            assert keys==[list(b) for b in items]
            for mode in MODES:
                x=mats[mode]
                d=penalty(x,items)
                for w in WEIGHTS:
                    m=quick(y,ordinary(x-w*d))
                    summary[mode,w,'dev' if s in DEV+VAL else 'replay']+=m
                    blocks.append(dict(mode=mode,clip=s,scene=scene,strength=w,**packed(m)))
        print('old sequence',s,flush=True)
    for mode in MODES:
        def measure(w):
            a,b=[summary[mode,w,t] for t in ['dev','replay']]
            c=packed(a+b)
            score=.72*c['rank1']+.28*c['mAP']
            row=dict(mode=mode,strength=w,dev_correct=int(a[1]),replay_correct=int(b[1]),objective=round(score,7),**c)
            results.append(row);print(row,flush=True)
            return row
        first=measure(0.);choices=[first]
        for w in WEIGHTS[1:]:
            r=measure(w)
            if r['dev_correct']>=first['dev_correct'] and r['replay_correct']>=first['replay_correct'] and r['objective']>=first['objective']+.003:
                choices.append(r)
        scales[mode]=max(choices,key=lambda x:x['objective'])['strength']
    print('chosen',scales,flush=True)
    if lock:
        tables={'competition_selection':results,'competition_training':blocks}
        for name,body in tables.items():emit(R/f'{name}.csv',body)
        save(LOCK,dict(created=now(),config=config,scales=scales,reference_strength=.80,timing=CLOCK,
            selection='Sequence 2 only. Require no loss of top-1 hits on either development plus validation or the remaining historical periods. Require at least .003 improvement of .72 rank1 + .28 mAP overall. Keep the original method otherwise.',
            evaluation='Same queries and candidate sets as the portable and physical transfer evaluations, top-1 difference clustered by identity. Report fixed 0.8, time-agnostic comparison, and historical choice. This is ancillary to the primary evaluation.',
            clock='Shift only the B clock by -3, -1, +1, +3 seconds, keep all boxes and tracks. Compare each sign with its own synchronized baseline. Rigid clock error only, not dropped frames or frame-rate changes.',
            code={n:sha(D/f'code/{n}.py') for n in SRC},design={n:sha(D/f'design/{n}.json') for n in DESIGNS},
            tables={n:sha(R/f'{n}.csv') for n in tables}))
def verify():
    spec=load(LOCK)
    for k,h in spec['code'].items():must(D/f'code/{k}.py',h)
    for k,h in spec['design'].items():must(D/f'design/{k}.json',h)
    for k,h in spec['tables'].items():must(R/f'{k}.csv',h)
    assert spec['timing']=={str(k):v for k,v in CLOCK.items()}
    return spec
def topology(scene,extra):
    if extra:
        from expand101 import XH
        return XH['topology'][scene]
    return 'transit' if scene=='corridor' else 'overlap'
def predict(extra):
    spec=verify();dest=filename(extra)
    if dest.exists():raise RuntimeError('Already submitted')
    if (R/('extension_seal.json' if extra else 'seal.json')).exists():raise RuntimeError('Main predictions already sealed')
    if extra:
        from expand101 import enable,XTIME,XPAIR
        enable();todo=[(s,sc,team) for s in XTIME for sc,team in XPAIR.items()]
    else:todo=clips('new')
    reports=[]
    for s,sc,team in todo:
        raw=rawdata(s,team);items=raw[0];topo=topology(sc,extra)
        m,z,geo=matrix(raw,spec['config'],topo)
        ranks={'appearance':ordinary(m['appearance'])};gates={}
        for mode in MODES:
            a=m[mode];w=spec['scales'][mode]
            for suffix,score in [('base',a),('selected',resolve(a,items,w)),('competition',resolve(a,items,.80)),('all_times',resolve(a,items,.80,True))]:
                key=mode+'_'+suffix
                ranks[key]=ordinary(score)
                if suffix in ['base','selected']:
                    use=mode=='physical' and topo=='overlap'
                    gates[key]=gate(a,ranks[key],geo if use else z,'unseen',use)
        for lag,name in CLOCK.items():
            shift,*_=matrix(raw,spec['config'],topo,lag)
            np.testing.assert_allclose(shift['appearance'],m['appearance'],rtol=0.,atol=1.e-9)
            for mode in MODES:ranks[mode+'_'+name]=ordinary(shift[mode])
        f=path(s,sc);keys=[list(d) for d in items];save_prediction(f,keys,ranks,gates)
        reports.append(dict(clip=s,scene=sc,sha256=sha(f),n=list(map(len,keys))))
        print(s,sc,reports[-1]['n'],flush=True)
    assert len(reports)==(24 if extra else 16)
    save(dest,dict(completed=now(),policy=sha(LOCK),reports=reports))
if __name__=='__main__':
    if 'predict' in sys.argv:predict('--extension' in sys.argv)
    else:register('--lock' in sys.argv)
