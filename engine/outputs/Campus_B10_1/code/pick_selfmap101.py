"""Select an optional timing/alignment alternative for uncalibrated inputs on development & validation."""
from common101 import *
from matrix101 import read_visual, evidence, generic_score
from context101 import neighbors
from selfmap101 import infer
from score101 import quick,ordering,labels,packed
import argparse
MCONF=D/'design/selfmap.json'
MSEAL=R/'selfmap_seal.json'
def input_data(s,scene,config):
    cams=PAIR[scene]
    items=[selected(s,c) for c in cams]
    app=[desc(s,c) for c in cams]
    visual=[read_visual(s,c) for c in cams]
    # Generic access: no site matrices and no route-specific ordering at this point.
    z=evidence('unseen',(1001,1002),items,app,visual,None,None,'unspecified')
    z['left'],z['right']=[neighbors(ts,v,r) for ts,v,r in zip(items,app,visual)]
    result,hint=infer(z,items,config)
    return [list(q) for q in items],z,result,hint
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--lock',action='store_true');opt=pa.parse_args()
    config=load(D/'design/context_selection.json')['selected']['unseen']
    log=[];bank={};clocks=[]
    for s in DEV+VAL:
        for scene in KNOWN:
            k,z,out,hint=input_data(s,scene,config)
            clocks.append(dict(clip=s,scene=scene,**hint));kk,y=labels(s,scene)
            assert kk==k
            for name,score in out.items():
                metrics=quick(y,ordering(score))
                bank[s,scene,name]=metrics
                log.append(dict(clip=s,scene=scene,method=name,**packed(metrics)))
            print(s,scene,hint,[int(bank[s,scene,n][1]) for n in out],flush=True)
    def point(row):
        return .58*row['rank1']+.32*row['mAP']+.10*row['rank5']
    results=[]
    for name in out:
        r={}
        for scope,parts in [('dev',DEV),('val',VAL),('all',DEV+VAL)]:
            x=packed(np.sum([bank[s,q,name] for s in parts for q in KNOWN],axis=0))
            r.update({scope+'_'+k:v for k,v in x.items()})
            r[scope+'_value']=point(x)
        r['objective']=round(.60*r['all_value']+.20*r['dev_value']+.20*r['val_value'],8)
        results.append(dict(method=name,**r))
        print(name,r['all_n'],r['all_correct'],r['val_correct'],r['all_mAP'],r['objective'],flush=True)
    top=max(results[1:],key=lambda v:v['objective'])
    picked=top if top['objective']>=results[0]['objective']+.003 and top['val_correct']>=results[0]['val_correct'] else results[0]
    print('CHOSEN',picked['method'],flush=True)
    if not opt.lock:return
    if MCONF.exists() or (R/'seal.json').exists():raise RuntimeError('Selection or test predictions already sealed.')
    files={}
    for name,data in [('selfmap_design',log),('selfmap_support',clocks),('selfmap_selection',results)]:
        path=R/(name+'.csv');emit(path,data);files[path.name]=sha(path)
    save(MCONF,dict(name=picked['method'],selected=now(),config=config,tables=files,
        rule='Pooled dev plus validation with stability gate. Improvement of at least .003 without losing validation top-1. Compare all prespecified variants as exploratory.',
        option='Automatic clock/covisibility check. RANSAC homography inferred from contemporaneous mutual appearance anchors. Exclude the two tracks being compared. No supplied K, R, T, distortion, person annotations or calibration footage at inference.',
        code={name:sha(D/f'code/{name}.py') for name in ['selfmap101','pick_selfmap101','seal_selfmap101','score_selfmap101','matrix101','context101','predict101']}))
if __name__=='__main__':main()
