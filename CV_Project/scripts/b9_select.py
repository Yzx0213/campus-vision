"""Validation-only selection of the B9 operating point."""
from b9_train import *
from functools import lru_cache
from src.tracking.continuous import records,to_arrays
from src.tracking.bidirectional import consensus,join_edges,merge
import time

def refine_config(main='base',aux='open-',beta=.78,trim=.25,keep=.38,threshold=.59,
                  length=10,ext=6,mix=.18,guard=.42,join=.48,fill=11):
    return dict(main=main,aux=aux,beta=beta,trim=trim,keep=keep,threshold=threshold,
                length=length,ext=ext,mix=mix,guard=guard,join=join,fill=fill)
def candidates():
    d={'B8':{},'loc':refine_config(beta=1.,trim=0,keep=0,threshold=0,ext=0,mix=0,join=0),
       'trim':refine_config(trim=.37,keep=.54,threshold=0,ext=0,mix=0,join=0),
       'clean':refine_config(trim=.45,keep=.60,threshold=0,ext=0,mix=0,join=.48),
       'smooth':refine_config(beta=.62,trim=.18,keep=.32,threshold=0,ext=0,mix=.26,join=.42),
       'pair':refine_config(beta=.60,trim=.30,keep=.48,threshold=0,ext=7,mix=.32,join=.50)}
    for name in ('open-','loose','open'):
        for variant,cfg in [('guarded',dict(trim=.34,keep=.50,threshold=.70,length=13,guard=.42,ext=4)),
                          ('restore',dict(trim=.22,keep=.35,threshold=.57,length=9,guard=.43,ext=7)),
                          ('cover',dict(trim=.16,keep=.28,threshold=.45,length=7,guard=.52,ext=12)),
                          ('select',dict(trim=.35,keep=.55,threshold=.60,length=9,mix=0.,ext=0,guard=.40)),
                          ('weak',dict(trim=.28,keep=.44,threshold=.47,length=10,mix=0.,ext=0,guard=.47))]:
            d[name+'_'+variant]=refine_config(aux=name,**cfg)
    for name in ('open-','loose','moderate','open'):
        for variant,thr in [('strict',.67),('stable',.55),('regular',.44)]:
            d[name+'_'+variant]=refine_config(main=name,aux='open' if name=='open-' else 'open-',
                trim=thr*.68,keep=thr,threshold=.0,length=10,ext=0,mix=0,guard=.40,join=.43)
    return d

def stage(c,get,det,model):
    @lru_cache(None)
    def scored(name):
        tr=streams(get,name)
        x=context(tr,c,det,reverse(get,name))
        return tr,estimate(x,model)
    return scored

def apply_config(get,scored,cfg,log=None):
    if not cfg:return get('base')
    main=adjust(*scored(cfg['main']),beta=cfg['beta'],trim=cfg['trim'],min_score=cfg['keep'],min_frames=8)
    if not(cfg['threshold'] or cfg['mix'] or cfg['ext'] or cfg['join']):return main
    aux=adjust(*scored(cfg['aux']),beta=cfg['beta'],trim=max(.20,cfg['trim']),min_score=max(.30,cfg['threshold']),min_frames=5)
    if cfg['threshold'] or cfg['mix'] or cfg['ext']:
        out,changes=consensus(main,aux,counter=cfg['mix'],extend=cfg['ext'],extra=cfg['threshold'],minimum=cfg['length'],guard=cfg['guard'])
    else:out=main;changes=dict(extra_frames=0,extra_tracks=0)
    if cfg['join']:
        edges=join_edges(out,max_gap=32,penalty=cfg['join'],bridge=aux)
        out,src=merge(out,edges,cfg['fill'])
        changes['stitched']=len(edges)
    if log is not None:log.update(changes)
    return out

def scoring(r,b):
    delta=lambda k:r[k]-b[k]
    # Penalize identity churn, false detections, completely missed windows and fragmentation.
    score=.43*delta('IDF1')+.36*delta('MOTA')+.12*delta('recall')+.09*delta('precision')
    score+=.09*(delta('clean')-.60*delta('missed'))/max(1,b['windows'])
    score-=.047*delta('id_rate')/max(6,b['id_rate'])+.017*delta('FM')/max(30,b['FM'])
    valid=(r['IDF1']>=b['IDF1']-.004 and r['MOTA']>=b['MOTA']-.006 and
           r['recall']>=b['recall']-.012 and r['FP']<=1.18*b['FP']+10 and
           r['IDSW']<=b['IDSW']+max(2,round(b['IDSW']*.13)) and r['missed']<=b['missed']+1)
    return dict(objective=round(float(score),7),valid=bool(valid))

def screen_fusion():
    assert not (N/'lock_mot.json').exists()
    folder=N/'fusion';folder.mkdir(exist_ok=True)
    opts=candidates();dump(folder/'options.json',opts)
    for _ in range(600):
        if (N/'trust.json').exists():break
        time.sleep(2)
    model=load(N/'trust.json')
    result=[]
    for c in (15,12,23,24):
        get=reader(c,'val');g=truth(c,'val')
        scores=stage(c,get,dets(c,'val'),model)
        for name,cfg in opts.items():
            output=apply_config(get,scores,cfg)
            r=match_stats(g,output)
            if name=='B8':b=r
            r.update(scoring(r,b))
            result.append(dict(cam=c,method=name,**r))
            print(c,name,*summary(r),r['valid'],r['objective'],flush=True)
        write_csv(folder/'scores.csv',result)
        scores.cache_clear();get.cache_clear()
        top=sorted([z for z in result if z['valid'] and z['cam']==c],key=lambda z:-z['objective'])
        for r in top[:3]:print('LEADER',c,r['method'],*summary(r),r['objective'],flush=True)
    print('FUSION READY',flush=True)
if __name__=='__main__':screen_fusion()