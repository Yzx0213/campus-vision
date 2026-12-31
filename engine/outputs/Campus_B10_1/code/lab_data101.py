"""Reconstruct the final five candidate scores for an offline teaching lab.
Release only query-local, dimensionless relative adjustments. No frames, persistent
track identifiers, positions, timestamps or embeddings are emitted.
"""
from window_ablation101 import *
from predict101 import experiment_input,make_scores,POWER,CONTROL_NAMES
from evaluate101 import read_pred
import random
def prepare_set(phase,r):
    s,sc=r['clip'],r['scene'];h=recipe(phase);cams=h['pairs'][sc]
    if phase=='main':
        cfg=load(CONFIG)
        keys,stored,_,_=read_pred(s,sc,r)
        items=[selected(s,c) for c in cams]
        keys2,z,gg=experiment_input(s,sc,cfg);assert keys==keys2==[list(g) for g in items]
        b=make_scores(z,sc,cfg)['proposed']
        g,q=gg[320,'multi'];scale=get_scale(cfg,sc,'proposed',320,'multi')
        return items,b,g,q,scale,stored,'proposed','quality_multi'
    topo=('transit' if sc=='corridor' else 'overlap') if phase=='distance' else h['topology'][sc]
    if phase=='extension':
        for c in cams:
            checks=r['sources'][str(c)]
            for f,k in [(CACHE/f'gait320/{s}_{c}.npz','gait'),(CACHE/f'dino/{s}_{c}.npz','dino'),(tracks_path(s,c),'tracks'),(desc_path(s,c),'descriptors'),(DS/f'calibrations/cam_{c}.json','calibration')]:must(f,checks[k])
        x=[[selected(s,c),desc(s,c),read_visual(s,c),load_gait(s,c,320)] for c in cams]
        fp=tr.path(s,sc)
    else:
        arm=r['arm'];x=[];seal=load(R/phase/'seal.json')
        fp=W/phase/f'pairs/{arm}/{s}_{sc}.npz'
        for c in cams:
            p=W/phase/f'frames_out/{arm}/{s}_{c}'
            signed=next(t for t in seal['cameras'] if t['clip']==s and t['camera']==c and t.get('arm',arm)==arm)
            hashes=signed['track'] if phase=='repeat' else signed['track'][arm]
            for name in ('gait.npz','osnet.npz','dino.npz','tracks.json'):must(p/name,hashes[name])
            x.append(link.inputs(p,c))
    items,apps,vis,gaits=[list(y) for y in zip(*x)]
    keys,stored,_,_=read_prediction(fp,r)
    assert keys==[list(g) for g in items]
    cal=[calibrations(c) for c in cams]
    neutral=evidence('unseen',cams,items,apps,vis,None,None,'unspecified')
    neutral.update(build_context(items,apps,vis,None))
    look=make_route(neutral,'unseen',dict(method='visual',dino=.4))
    z=evidence('unseen',cams,items,apps,vis,cal,None,topo)
    z.update(build_context(items,apps,vis,cal))
    _,b,_=rules(z,items,look,load(D/'design/selfmap.json')['config'],topo,cal,load(D/'design/travel_prior.json')['median_speed'])
    route='generic' if topo=='overlap' else 'uncalibrated'
    scale=get_scale(load(CONFIG),'unseen',route,320,'multi')
    g,q=gait_matrix(keys,gaits,'multi')
    return items,b,g,q,scale,stored,'routed','motion'
def examples(phase,r):
    s,sc=r['clip'],r['scene'];h=recipe(phase);cams=h['pairs'][sc]
    items,b,g,q,scale,stored,ref,main=prepare_set(phase,r)
    assert scale['enabled'] and scale['sb']>0 and scale['sg']>0
    names=[main,*CONTROL_NAMES[1:]];orders=[stored[k] for k in names]
    assert all(np.array_equal(x,y) for x,y in zip(ordinary(b),stored[ref]))
    for j,order in enumerate(orders):
        assert all(np.array_equal(x,y) for x,y in zip(ranked(b,g[j],q,scale),order))
    labels=[annotated(c,*h['test'][s]) for c in cams]
    ids=[assign(c,a,z,.30) for c,a,z in zip(cams,labels,items)]
    y=[np.array([a[k] if a.get(k) is not None else -1 for k in z],int) for a,z in zip(ids,items)]
    for side in [0,1]:
        def direction(m):return m.T if side else m
        base=direction(b);dist=[direction(v) for v in g];quality=certainty(direction(q))
        for i,pid in enumerate(y[side]):
            if pid<0 or not np.any(y[1-side]==pid):continue
            idx=stored[ref][side][i,:5]
            matches=(y[1-side][idx]==pid)
            if not len(idx):raise ValueError('Empty gallery')
            gaps=(base[i,idx]-base[i,idx[0]])/scale['sb']
            valid=np.isfinite(dist[0][i,idx])&(quality[i,idx]>0)
            active=bool(valid[0] and valid.sum()>=2)
            eligible=np.flatnonzero(valid)
            values=[]
            for j,d in enumerate(dist):
                assert np.array_equal(valid,np.isfinite(d[i,idx])&(quality[i,idx]>0))
                inc=np.zeros(len(idx))
                if active:
                    ds=d[i,idx][valid]
                    inc[valid]=np.clip((ds-np.median(ds))/scale['sg'],-2.,2.)*quality[i,idx[valid]]*POWER
                v=[round(float(x),11) for x in inc];x=[round(float(u),11) for u in gaps]
                calc=np.arange(len(idx))
                if active:calc[valid]=eligible[np.argsort(-(np.array(x)+v)[valid],kind='stable')]
                assert np.array_equal(idx[calc],orders[j][side][i,:5]),(s,sc,i,j)
                values.append(v)
            yield dict(start=x,adjust=values,ok=valid.astype(int).tolist(),match=matches.astype(int).tolist())
def build(phase):
    if phase=='extension':tr.enable()
    groups=defaultdict(list)
    for rec in trials(phase):
        if phase=='distance' and (rec['arm']!='far' or rec['scene'] not in NOVEL):continue
        if phase=='repeat' and rec['scene']!='road20':continue
        key=phase if phase!='repeat' else phase+'_'+rec['arm']
        groups[key].extend(examples(phase,rec))
        print(phase,key,rec['clip'],rec['scene'],len(groups[key]),flush=True)
    for k,q in groups.items():
        assert len(q)==dict(main=209,extension=237,distance=345,repeat_old=49,repeat_far=99)[k]
        random.Random(101).shuffle(q)
        save(W/f'lab/{k}.json',q)
if __name__=='__main__':build(sys.argv[1])
