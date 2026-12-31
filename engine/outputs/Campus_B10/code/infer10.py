"""Generate test predictions with frozen clocks, appearance scores and ground-truth-free ranking."""
from common10 import *
from rank10 import *
from collections import Counter
import argparse

sys.path.insert(0,str(BASE/'scripts'))
import b9_stable_search as past
def gallery(scene,s,v):
    group,des=past.info(scene,s,v)
    bk=past.Bank(scene,group,des,read(B8/'priors.json'),past.reference(scene))
    weights=dict(mode='reference') if v=='B8' else read(B9/'lock_search.json')['selection'][scene]['weights']
    scores=bk.score(**weights)
    if not np.isfinite(scores).all():raise RuntimeError('invalid original')
    return group,bk,scores
def data(scene,s,v,wait=False):
    group,bk,base=gallery(scene,s,v)
    coords=[];keys=[];seqlens=[];features=[];gei=[]
    for c,tracks in zip(PAIRS[scene],bk.e.tracks):
        names=[t.tracklet_key for t in tracks]
        path=vector_path(v,s,c)
        if wait:
            for _ in range(5400):
                if path.is_file():break
                time.sleep(1)
        with np.load(path,allow_pickle=False) as a:
            info=json.loads(str(a['meta']))
            if info['masks']!=sha(mask_path(v,s,c)) or info['code']!=sha(CODE/'features10.py'):raise ValueError('feature cache')
            idx=np.array([names.index(k) for k in a['keys']],dtype=int)
            coords.append(idx);keys.append(names)
            lengths=np.zeros(len(tracks),int);lengths[idx]=a['lengths'];seqlens.append(lengths)
            features.append(a['z']);gei.append(a['gei'])
    mask=(seqlens[0][:,None]>=24)&(seqlens[1][None,:]>=24)
    strict=(seqlens[0][:,None]==30)&(seqlens[1][None,:]==30)
    g=np.full((8,*base.shape),np.nan,dtype=float)
    grid=np.ix_(*coords)
    if all(len(z) for z in coords):
        for m in range(7):g[m][grid]=distances(features[0][:,m],features[1][:,m])
        g[7][grid]=gei_distance(*gei)
    if not np.isfinite(g[:,mask]).all():raise ValueError('invalid gait')
    return keys,base,g,mask,strict,seqlens
def pairs(data):
    keys,b,g,ok,strict,lens=data
    for rev in (0,1):
        yield (b.T,g.transpose(0,2,1),ok.T,strict.T) if rev else (b,g,ok,strict)
def dev():
    verify_base();result={};totals=[]
    for scene in PAIRS:
        for s in DEV:
            dat=data(scene,s,'B8',True)
            rr,gg=[],[]
            for b,g,ok,strict in pairs(dat):
                rr.extend(range_stats(b,g[0],ok));gg.extend(range_stats(b,g[7],ok))
            if s=='dev':result[scene]=dict(ordered=scales(rr),gei=scales(gg))
            info=result[scene]
            check=Counter()
            for b,g,ok,strict in pairs(dat):
                for i,row in enumerate(b):
                    order,state=predict_row(row,g[:,i],ok[i],strict[i],info);check[state]+=1
            totals.append(dict(scene=scene,part=s,raw_queries=sum(map(len,dat[0])),active_ranges=len(rr),
                               enabled=info['ordered']['enabled'],active=check['active']))
            print(scene,s,len(rr),'ranges',info,check,flush=True)
            savecsv(RESULT/'dev_scales.csv',totals)
    if (OUT/'frozen.json').exists():raise FileExistsError('policy already locked')
    dump(OUT/'scales.json',result)
def infer():
    lock=check_lock();original=read(OUT/'scales.json');cfg=read(OUT/'pooled_scales.json')
    totals=[];meta=[]
    for v in ['B8','B9-S']:
        for scene in PAIRS:
            for s in TEST:
                dat=data(scene,s,v,True);keys,base,g,mask,strict,lens=dat
                out=dict(base=base)
                for side,(b,gs,ok,st) in enumerate(pairs(dat)):
                    order=np.empty((len(b),len(METHODS)+1,b.shape[1]),np.int32)
                    states=[];pre=[]
                    for i,row in enumerate(b):
                        order[i,:-1],state=predict_row(row,gs[:,i],ok[i],st[i],cfg[scene])
                        old,old_state=predict_row(row,gs[:,i],ok[i],st[i],original[scene])
                        order[i,-1]=old[1]
                        pre.append(old_state)
                        states.append(state)
                    out[f'strict_status{side}']=np.array(pre,dtype='U30')
                    out[f'orders{side}']=order;out[f'status{side}']=np.array(states,dtype='U30')
                    out[f'keys{side}']=np.array(keys[side],dtype='U80')
                    out[f'n{side}']=lens[side]
                p=rank_path(v,s,scene)
                save_npz(p,**out)
                totals.append(dict(version=v,scene=scene,part=s,all_queries=len(keys[0])+len(keys[1]),
                  eligible=int((lens[0]>0).sum()+(lens[1]>0).sum()),active=sum(int((out[f'status{side}']=='active').sum()) for side in [0,1]),
                  prediction_hash=sha(p)))
                print(v,scene,s,totals[-1]['active'],'active',flush=True)
                savecsv(RESULT/'inference_eval.csv',totals)
    dump(RESULT/'predictions_sealed.json',dict(at=stamp(),count=len(totals),lock=sha(OUT/'frozen.json'),
                                         prediction_list=sha(RESULT/'inference_eval.csv'),methods=METHODS+('B10',)))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['dev','eval'])
    if a.parse_args().mode=='dev':dev()
    else:infer()
