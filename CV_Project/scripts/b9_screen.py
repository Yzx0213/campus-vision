"""Screen new forward/reverse trackers on prescribed validation windows only."""
from b9_common import *
from b9_quick import match_stats
from src.tracking.bidirectional import smooth_pass,consensus,join_edges,merge
from functools import lru_cache

def cfg(main,aux='open-',length=11,quality=.45,radius=11,fill=12,counter=.42,extend=12,extra=0.,minimum=10,guard=.47,join=.40,maxgap=32):
    return dict(main=main,aux=aux,length=length,quality=quality,radius=radius,fill=fill,counter=counter,extend=extend,
        extra=extra,minimum=minimum,guard=guard,join=join,maxgap=maxgap)
def dev():
    d={'B8':dict(main='base')}
    for main in ('base','moderate','open','open-','loose'):
        aux='open' if main.endswith('-') else 'open-'
        d[main+'_plain']=cfg(main,aux,counter=0.,extend=0,join=0.)
        d[main+'_fuse']=cfg(main,aux)
        d[main+'_strong']=cfg(main,aux,length=14,quality=.51,radius=13,fill=15,counter=.48,extend=9,join=.43)
        d[main+'_recover']=cfg(main,aux,length=9,quality=.39,radius=9,fill=10,extra=.45,minimum=10,guard=.45)
        d[main+'_more']=cfg(main,'loose',extra=.35,minimum=9,guard=.45)
    return d

def decode(get,cfg):
    if len(cfg)==1:return get(cfg['main'])
    main=get(cfg['main'])
    if cfg['main']!='base':
        main=smooth_pass(main,length=cfg['length'],quality=cfg['quality'],radius=cfg['radius'],fill=cfg['fill'])
    aux=smooth_pass(get(cfg['aux']),length=4,quality=.18,radius=7,fill=3)
    if cfg['extend'] or cfg['extra'] or cfg['counter']:
        out,stats=consensus(main,aux,**{k:cfg[k] for k in ['counter','extend','extra','minimum','guard']})
    else:out=main
    if cfg['join']:
        edges=join_edges(out,max_gap=cfg['maxgap'],penalty=cfg['join'],bridge=aux)
        out,_=merge(out,edges,cfg['fill'])
    return out

def reader(c,s):
    @lru_cache(None)
    def get(tag):
        if tag=='base':return get_tracks(c,s,'B8')
        f=CACHE/f"front/{tag.strip('-')}_{int(tag.endswith('-'))}_{s}_{c}.json"
        if not f.exists():raise FileNotFoundError(f)
        return load(f)['tracks']
    return get
def summary(r):
    return [r[k] for k in ('IDF1','MOTA','IDSW','FM','FN','FP','clean','missed')]
def screen():
    assert not (N/'lock_mot.json').exists()
    arc=N/'screen';arc.mkdir(exist_ok=True)
    opts=dev()
    dump(arc/'candidates.json',opts)
    report=[]
    for c in (15,12,23,24):
        get=reader(c,'val');g=truth(c,'val')
        for name,p in opts.items():
            st=time.monotonic()
            tr=decode(get,p)
            r=match_stats(g,tr)
            if name=='B8':
                old=next(q for q in rows(B/'mot.csv') if q['method']=='B8' and q['part']=='val' and int(q['cam'])==c)
                print('VERIFY',c,[(k,v,old[k]) for k,v in r.items() if k in old and abs(float(old[k])-v)>.00006])
            report.append(dict(cam=c,method=name,**r))
            print(c,name,*summary(r),round(time.monotonic()-st,2),flush=True)
        write_csv(arc/'screen.csv',report)
    print('FIRST STUDY DONE')
if __name__=='__main__':screen()