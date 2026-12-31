"""Distance follow-up. Serialize inference without passing annotation paths to the models."""
from distance_detect101 import *
from geometry101 import learned_route,soft_route,consistency
from matrix101 import evidence,gait_matrix
from context101 import build_context
from selfmap101 import infer
from portable101 import rules
from predict101 import make_route,gate,ordinary,ranked,get_scale,CONFIG,check_spec
from transfer_metrics101 import save_prediction
from priority101 import apply as careful
from metric_local101 import gait_rerank
import vision101 as vision
SEAL=RESULT/'seal.json'
ARMS=['old','far','adaptive']
def folder(arm,s,c):return BASE/'frames_out'/arm/f'{s}_{c}'
def rankfile(arm,s,key):return BASE/'pairs'/arm/f'{s}_{key}.npz'
def armlabel(arm,s,c,policy):
    if arm=='adaptive':
        a,_=read_output(s,c,'far',policy['side'])
        n=spec()['holdout']['test'][s];freq=statistic(a,n[1]-n[0])[0]
        return 'far' if freq>=policy['cut'] else 'old'
    return arm
def load_features(path):
    with np.load(path,allow_pickle=False) as z:return dict(zip(z['keys'].tolist(),z['vectors']))
def save_features(path,data,stamp):
    npz(path,keys=np.array(list(data),dtype='U64'),vectors=np.stack(list(data.values())) if data else np.empty((0,1),'float32'),token=stamp)
def filtered_items(p,c):
    v=load_features(p/'osnet.npz')
    return {k:t for t in load(p/'tracks.json')['tracklets'] if (k:=groupkey(c,t['local_track_id'])) in v},v
def checked_digests(p,stage):
    tasks={'osnet':['tracks.json'],'dino':['tracks.json','osnet.npz'],'mask':['tracks.json','osnet.npz'],'gait':['mask.npz']}
    return hashlib.sha256((sha(POLICY)+''.join(sha(p/k) for k in tasks[stage])).encode()).hexdigest()
def run_front(arm,step):
    if SEAL.exists():raise RuntimeError('Test is sealed')
    policy=check();info=spec();net=None
    if arm=='common' and policy['tracker']=='common':
        print('No additional tracker needed');return
    for s,c,ids in find_ids(info,'test'):
        p=folder(arm,s,c);t0=time.monotonic()
        branch='old' if arm=='old' else 'far';sz=960 if branch=='old' else policy['side']
        method=policy['tracker'] if arm=='far' else 'common'
        if step in ['track','osnet']:
            f=p/'tracks.json';src=file_for(s,c,branch,sz)
            if not f.exists():
                a,_=read_output(s,c,branch,sz,ids)
                tracks=tracking(filtered(a),ids,c,method)
                save(f,dict(tracklets=tracks,source=sha(src),policy=sha(POLICY),tracking=method,seconds=round(time.monotonic()-t0,3)))
            rec=load(f)
            assert rec['source']==sha(src) and rec['tracking']==method and rec['policy']==sha(POLICY)
            if step=='track':
                print(arm,s,c,step,len(rec['tracklets']),rec['seconds'],flush=True)
                continue
        f=p/(step+'.npz');dep=checked_digests(p,step)
        if f.exists():
            with np.load(f,allow_pickle=False) as z:assert str(z['token'])==dep
            continue
        if step=='osnet':
            tracks=load(p/'tracks.json')['tracklets']
            if net is None:net=vision.appearance.setup_net()
            v=vision.embeddings(net,tracks,ids,c,lambda i:photo(1,c,ids[i])) if tracks else {}
            save_features(f,v,dep);n=len(v)
        elif step=='dino':
            import appearance101 as transformer
            if net is None:net=transformer.model()
            items,_=filtered_items(p,c)
            v=transformer.extract(net,items,c,lambda i:photo(1,c,i))[0] if items else {}
            save_features(f,v,dep);n=len(v)
        elif step=='mask':
            import silhouette101 as sil
            if net is None:net=sil.create()
            items,_=filtered_items(p,c)
            _,blobs=sil.process(net,items,c,lambda i:photo(1,c,i),320,True)
            npz(f,token=dep,**blobs);n=len(blobs['keys'])
        elif step=='gait':
            import gait101 as gn
            if net is None:net=gn.create()
            with np.load(p/'mask.npz',allow_pickle=False) as z:blobs={k:z[k] for k in z.files if k!='token'}
            out=gn.encode(net,blobs,True);npz(f,token=dep,**out);n=len(out['keys'])
        else:raise ValueError(step)
        print(arm,s,c,step,n,round(time.monotonic()-t0,2),flush=True)
def inputs(p,c):
    items,app=filtered_items(p,c)
    with np.load(p/'gait.npz',allow_pickle=False) as h:g={k:h[k] for k in ['keys','tags','q','z','frames']}
    return items,app,load_features(p/'dino.npz'),g
def match(items,apps,vis,gaits,cams,cal,topology):
    settings=load(D/'design/selfmap.json');cf=settings['config'];keys=[list(g) for g in items]
    conf=load(CONFIG)
    neutral=evidence('unseen',cams,items,apps,vis,None,None,'unspecified')
    neutral.update(build_context(items,apps,vis,None))
    no_cal,hint=infer(neutral,items,cf);auto=no_cal['auto'];portable=no_cal[settings['name']]
    look=make_route(neutral,'unseen',dict(method='visual',dino=.4))
    z=evidence('unseen',cams,items,apps,vis,cal,None,topology)
    z.update(build_context(items,apps,vis,cal))
    _,physical,velocity=rules(z,items,look,cf,topology,cal,load(D/'design/travel_prior.json')['median_speed'])
    line=soft_route(z,items,look,cal,cf,topology,physical)
    model=load(D/'design/metric.json')['model']
    learned=learned_route(z,portable,physical,velocity,model,'calibrated')
    nomap=learned_route(neutral,portable,None,None,model,'portable')
    base={'osnet':neutral['raw'],'appearance':look,'auto':auto,'portable':portable,'routed':physical,
          'epipolar':line,'learned':learned,'learned_free':nomap}
    ranks={n:ordinary(v) for n,v in base.items()}
    ranks['trained_motion']=gait_rerank(learned,keys,gaits,'calibrated')
    ranks['free_motion']=gait_rerank(nomap,keys,gaits,'portable')
    dist,q=gait_matrix(keys,gaits,'multi')
    assert len(dist)==7
    scale=get_scale(conf,'unseen','generic' if topology=='overlap' else 'uncalibrated',320,'multi')
    for i,method in enumerate(['motion','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5']):
        ranks[method]=ranked(physical,dist[i],q,scale)
    ranks['auto_motion']=ranked(auto,dist[0],q,get_scale(conf,'unseen','auto',320,'multi'))
    gates={}
    for name in ['auto','routed','motion','epipolar','auto_motion']:
        source={'motion':'routed','auto_motion':'auto'}.get(name,name)
        geo=source in ('routed','epipolar') and topology=='overlap'
        support=z if geo else neutral
        if source=='epipolar' and geo:
            strength,n=consistency(*items,cal)
            support=dict(z,world=strength,sync=np.zeros_like(strength),coincident=n)
        gates[name]=gate(base[source],ranks[name],support,'unseen',geo)
        if name in ('auto','epipolar'):
            gates[name+'_review']=careful(items,base[source],support,name,strength if geo else None)
            f,b=ranks[name]
            mutual=np.zeros(base[source].shape,bool)
            if mutual.size:
                for i,j in enumerate(f[:,0]):mutual[i,j]=b[j,0]==i
            assert not (gates[name+'_review']&~mutual).any()
            gates[name+'_mutual']=mutual
    return keys,ranks,gates,np.isfinite(dist[0])&(np.clip((q-.52)/.36,0.,1.)>0),scale['enabled']
def seal():
    if SEAL.exists():raise RuntimeError('Already committed')
    cfg=check();h=spec()['holdout'];check_spec(load(CONFIG))
    rows=[];cameras=[]
    for s,c,ids in find_ids(spec(),'test'):
        det={};trk={}
        for model in ['old','far','stock']:
            for size in [960,cfg['side']]:
                loc=file_for(s,c,model,size)
                with np.load(loc,allow_pickle=False) as z:assert z['ids'].tolist()==ids
                det[model+str(size)]=sha(loc)
        for arm in ['old','far']+(['common'] if cfg['tracker']!='common' else []):
            q=folder(arm,s,c)
            trk[arm]={f:sha(q/f) for f in (['tracks.json'] if arm=='common' else ['tracks.json','osnet.npz','dino.npz','gait.npz'])}
        cameras.append(dict(clip=s,camera=c,adaptive=armlabel('adaptive',s,c,cfg),det=det,track=trk))
    for s in h['test']:
        for key,cams in h['pairs'].items():
            for arm in ARMS:
                used=[armlabel(arm,s,c,cfg) for c in cams]
                f=rankfile(arm,s,key)
                if arm=='adaptive' and len(set(used))==1:
                    f.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(rankfile(used[0],s,key),f)
                else:
                    groups=[inputs(folder(a,s,c),c) for a,c in zip(used,cams)]
                    keys,ranks,gates,avail,enabled=match(*[list(x) for x in zip(*groups)],cams,[calibrations(c) for c in cams],
                                                     'transit' if key=='corridor' else 'overlap')
                    save_prediction(f,keys,ranks,gates,available=avail,enabled=np.asarray(enabled))
                rows.append(dict(clip=s,scene=key,arm=arm,used=used,sha256=sha(f)))
            print('Sealed',s,key,flush=True)
    save(SEAL,dict(completed=now(),choice=sha(POLICY),design=sha(PLAN),samples=sha(RECEIPT),cameras=cameras,pairs=rows))
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:run_front(*sys.argv[1:])
