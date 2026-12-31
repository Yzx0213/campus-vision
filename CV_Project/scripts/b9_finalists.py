"""Second validation pass. Supplement proposals with disjoint evidence and suppress tail jitter."""
from b9_select import *
from src.tracking.continuous import _smooth
from src.tracking.bidirectional import overlaps
from scipy.ndimage import uniform_filter1d

def reinforce(tracks,span,blend,lead):
    if not span:return tracks
    result=[]
    for t in tracks:
        obs=t['observations'];z=np.asarray([[o['frame_idx'],*o['bbox_xyxy'],o['conf']] for o in obs],float)
        if len(obs)<6:result.append(t);continue
        z[:,5]*=np.clip([o.get('support',1.) for o in obs],.12,1.)
        bb=_smooth(z,span,blend)
        if lead:
            motion=np.gradient(bb,axis=0)/np.maximum(1,np.gradient(z[:,0]))[:,None]
            bb+=uniform_filter1d(motion,7,axis=0)*lead
        bb[:,:2]=np.clip(bb[:,:2],0,[1919,1079])
        bb[:,2:]=np.clip(bb[:,2:],bb[:,:2]+1,[1920,1080])
        result.append(dict(local_track_id=t['local_track_id'],observations=[dict(o,bbox_xyxy=b) for o,b in zip(obs,bb.round(2).tolist())]))
    return result

def final_apply(get,scored,choice,cache=None):
    if cache is None:cache={}
    key=json.dumps(choice['cfg'],sort_keys=True)
    if key not in cache:cache[key]=apply_config(get,scored,choice['cfg'])
    return reinforce(cache[key],**choice['polish'])

def cand_for(c,previous):
    leaders=[r for r in previous if int(r['cam'])==c and r['valid']=='True']
    leaders.sort(key=lambda r:-float(r['objective']))
    opts=candidates()
    initials={'B8':{},'leader':opts[leaders[0]['method']]}
    for i,r in enumerate(leaders[1:4]):initials['r'+str(i+2)]=opts[r['method']]
    initials.update({
        'anchor':refine_config(aux='open-',trim=.21,keep=.38,threshold=.71,length=12,ext=8,mix=.19,join=.35,fill=15),
        'anchor2':refine_config(aux='loose',trim=.32,keep=.46,threshold=.66,length=15,ext=8,mix=.26,join=.35,fill=16),
        'lookback':refine_config(aux='open-',trim=.22,keep=.43,threshold=.54,length=12,ext=6,mix=.15,guard=.32,join=.38),
        'motion':refine_config(aux='open',trim=.28,keep=.50,threshold=.58,length=12,ext=6,mix=.32,guard=.39,join=.36),
        'trimmed':refine_config(aux='open-',trim=.45,keep=.59,threshold=.69,length=12,ext=5,mix=.22,guard=.42,join=.36),
        'mild':refine_config(aux='loose',trim=.26,keep=.44,threshold=.48,length=12,ext=7,mix=.30,guard=.34,join=.34)})
    out={}
    for name,base in initials.items():
        variants=[('direct',0,0.,0.)]
        if name in ['leader','r2','anchor','anchor2','lookback','motion','trimmed','mild']:
            variants.extend([('curve',14,.78,0.),('lag',11,.51,.65)])
        if name in ['leader','r2','anchor','anchor2']:
            variants.extend([('long',20,.72,0.),('soft',8,.44,0.)])
        for item,span,blend,lead in variants:
            out[name+'_'+item]=dict(cfg=base,polish=dict(span=span,blend=blend,lead=lead))
    return out

def refine_study():
    assert not (N/'lock_mot.json').exists()
    folder=N/'finalists';folder.mkdir(exist_ok=True)
    prev=rows(N/'fusion/scores.csv')
    assert len(prev)==4*len(candidates())
    model=load(N/'trust.json');output=[];allcfg={};choices={}
    for c in (15,12,23,24):
        opts=cand_for(c,prev)
        allcfg[str(c)]=opts
        get=reader(c,'val');scored=stage(c,get,dets(c,'val'),model)
        g=truth(c,'val');cache={};rank=[]
        for name,p in opts.items():
            tracks=final_apply(get,scored,p,cache)
            r=match_stats(g,tracks)
            if name=='B8_direct':base=r
            r.update(scoring(r,base))
            r['valid']=r['valid'] and r['IDSW']<=base['IDSW']+1 and r['missed']<=base['missed'] and r['clean']>=base['clean']-1
            r['method']=name
            if r['valid']:rank.append(r)
            output.append(dict(cam=c,**r))
        rank.sort(key=lambda s:-s['objective'])
        for r in rank[:4]:print('BEST',c,r['method'],*summary(r),r['objective'],flush=True)
        if rank[0]['objective']<.002:chosen='B8_direct'
        else:chosen=rank[0]['method']
        choices[str(c)]=dict(name=chosen,config=opts[chosen])
        write_csv(folder/'scores.csv',output)
        dump(folder/'options.json',allcfg);dump(folder/'choice.json',choices)
        get.cache_clear();scored.cache_clear();cache.clear()
    print('FINALISTS READY',flush=True)
if __name__=='__main__':refine_study()