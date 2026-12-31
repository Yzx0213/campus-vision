"""Secondary analysis on the same primary camera pairs. Freeze before the main score is available."""
from pick_selfmap101 import *
from predict101 import gate,ordinary,make_route
from transfer_metrics101 import save_prediction
def path(s,scene):return CACHE/f'selfmap/{s}_{scene}.npz'
def verify():
    spec=load(MCONF)
    for file,digest in spec['tables'].items():must(R/file,digest)
    for file,digest in spec['code'].items():must(D/f'code/{file}.py',digest)
    return spec
def main():
    if (R/'seal.json').exists() or MSEAL.exists():raise RuntimeError('Test already sealed')
    spec=verify();reports=[]
    for s,scene,cams in clips('new'):
        keys,z,scores,details=input_data(s,scene,spec['config'])
        scores.update(selected=scores[spec['name']],osnet=z['raw'],appearance=make_route(z,'unseen',dict(method='visual',dino=.4)))
        orders={k:ordinary(mat) for k,mat in scores.items()}
        gates={k:gate(scores[k],orders[k],z,scene,False) for k in ['selected','auto','appearance']}
        f=path(s,scene);save_prediction(f,keys,orders,gates)
        reports.append(dict(clip=s,scene=scene,sha256=sha(f),**details));print(s,scene,details,flush=True)
    assert len(reports)==16
    save(MSEAL,dict(policy=sha(MCONF),code=sha(D/'code/transfer_metrics101.py'),completed=now(),reports=reports))
if __name__=='__main__':main()
