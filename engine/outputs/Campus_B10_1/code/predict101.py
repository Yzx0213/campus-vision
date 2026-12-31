"""Full-gallery predictors. None of the functions here read annotations."""
from context101 import *
from memo101 import bank,POLICIES
from rank10 import range_stats,scales
from travel101 import for_clip,transit
from extension101 import add_rescue
from collections import defaultdict
import argparse
CONTROL_NAMES=('ordered','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5')
CONFIG=D/'design/frozen.json'
POWER=.30
def experiment_input(s,scene,spec):
    keys,z,gg=bank(s,scene,spec['sizes']);z.update(context(s,scene))
    if spec.get('rescue',False):add_rescue(s,scene,keys,gg)
    if scene=='corridor':z.update(for_clip(s))
    return keys,z,gg
def included_policies(size,spec):
    return POLICIES+(('rescue',) if size==320 and spec.get('rescue',False) else ())
def overlap_hint(z,visual):
    # Look for unusually frequent temporal overlap among mutually strong appearance matches.
    # No ground plane, manual labels or fitted camera IDs enter this decision.
    if not visual.size:return dict(anchors=0,observed=0.,expected=0.,enabled=False)
    ia=visual.argmax(1);ib=visual.argmax(0);a=np.arange(len(ia))
    idx=a[(ib[ia]==a)&(z['raw'][a,ia]>=.62)]
    n=len(idx)
    if not n:return dict(anchors=0,observed=0.,expected=0.,enabled=False)
    near=z['gap']<=.20
    agreement=float(near[idx,ia[idx]].mean())
    chance=float(.5*near[idx].mean()+.5*near[:,ia[idx]].mean())
    enabled=n>=4 and agreement>=.62 and agreement>=chance+.25
    return dict(anchors=int(n),observed=round(agreement,5),expected=round(chance,5),enabled=bool(enabled))
def auto_no_calibration(z,visual,transfer):
    hint=overlap_hint(z,visual)
    if not hint['enabled']:return visual,hint
    plausible=1./(1.+(np.maximum(z['gap'],0)/2.)**2)
    return bridge(visual+transfer['tm']*plausible,z,transfer['bridge']),hint
def make_scores(z,scene,spec):
    known=scene in KNOWN
    name=scene if known else 'unseen'
    cfg=spec['selection'][name]
    transfer=spec['selection']['unseen']
    generic=dict(z,time=1./(1.+(np.maximum(z['gap'],0)/2.0)**2))
    if scene=='corridor':generic['time']=1./(1.+((z['gap']-5.)/4.)**2)
    visual=make_route(z,scene,dict(method='visual',dino=.4))
    auto,_=auto_no_calibration(z,visual,transfer)
    no_cal=bridge(visual+transfer['tm']*generic['time'],z,transfer['bridge'])
    export=integrate(generic,'unseen',transfer)
    output=dict(osnet=z['raw'],reference=z['base'],appearance=visual,auto=auto,
                uncalibrated=no_cal,standalone_dino=z['dino_raw'],generic=export,
                physical_only=z['world']+.55*z['sync']+.10*generic['time'],
                osnet_physical=z['raw']+.33*z['world']+.18*z['sync']+.065*generic['time'],
                basic=make_route(z,scene,spec['initial'][name]),proposed=integrate(z,scene,cfg))
    output['travel']=transit(output,z,spec['travel']) if scene=='corridor' and 'travel' in spec else output['proposed']
    if not known:assert np.allclose(export,output['proposed'],atol=1.e-10)
    if not all(x.shape==z['raw'].shape and np.isfinite(x).all() for x in output.values()):raise ValueError('route scores')
    return output
def certainty(q):
    return np.clip((np.asarray(q)-.52)/.36,0.,1.)
def directions(m):
    return (m,m.T)
def ordinary(m):
    return tuple(np.argsort(-x,axis=1,kind='stable') for x in directions(m))
def calibration(base,gait):
    a,b=base,gait
    return range_stats(a,b,np.isfinite(b))+range_stats(a.T,b.T,np.isfinite(b.T))
def calibration_fold(s,scene,spec,sizes):
    keys,z,gg=experiment_input(s,scene,spec)
    scored=make_scores(z,scene,spec)
    rows={}
    for (sz,pol),(g,q) in gg.items():
        for route in ('reference','proposed','generic','uncalibrated','appearance','auto','travel'):
            rows[f'{route}/{sz}/{pol}']=calibration(scored[route],g[0])
    return rows
def estimate(spec,sizes):
    allsets={};receipts=[]
    pool=defaultdict(list);local={};nblock={}
    for scene in KNOWN:
        local[scene]=defaultdict(list)
        for s in DEV:
            block=calibration_fold(s,scene,spec,sizes);nblock[scene,s]=block
            for name,rows in block.items():
                local[scene][name]+=rows;pool[name]+=rows
    for scene in (*KNOWN,'unseen'):
        allsets[scene]={}
        for name,rows in pool.items():
            origin=scene if scene in KNOWN else 'plaza'
            route,size,pol=name.split('/')
            key='generic/'+size+'/'+pol if scene=='unseen' and route=='proposed' else name
            own=scales(local[origin][key]);full=scales(pool[key])
            val=own if own['enabled'] else full
            origin_used=origin if own['enabled'] else 'pooled'
            allsets[scene][name]=dict(**val,source=origin_used,n_local=own['n_gait'])
            receipts.append(dict(scene=scene,recipe=route,size=size,window=pol,
                dev=len(nblock[origin,'dev'][key]),fit=len(nblock[origin,'fit'][key]),
                source=origin_used,**val))
    return allsets,receipts
def get_scale(spec,scene,route,size,policy):
    return spec['scales'][scene if scene in KNOWN else 'unseen'][f'{route}/{size}/{policy}']
def long_list(b,g,q,sb,sg):
    # Exploratory soft evidence. All candidates remain in the gallery. Missing distances get zero adjustment.
    y=b.copy()
    valid=np.isfinite(g)&(q>0)
    if not sb or not sg or valid.sum()<3:return np.argsort(-b,kind='stable')
    x=g[valid]
    mid=np.median(x);scale=max(sg,np.percentile(x,75)-np.percentile(x,25))
    y[valid]+=.24*sb*np.clip((x-mid)/scale,-1,1.5)*q[valid]
    return np.argsort(-y,kind='stable')
def ranked(b,g,q,sc,mode='quality',weight=POWER):
    orders=[];valid=np.isfinite(g)
    if mode=='fixed':w=valid.astype(float)
    else:w=certainty(q)
    for scores,dist,qq in zip(directions(b),directions(g),directions(w)):
        ranked_rows=[]
        for a,x,y in zip(scores,dist,qq):
            if mode=='wide':
                row=long_list(a,x,y,sc['sb'],sc['sg'])
            else:
                row=fuse(a,x,y,sc['sb'],sc['sg'],weight)
                ref=np.argsort(-a,kind='stable')
                pos=np.isfinite(x)&(y>0)
                if not np.array_equal(row[5:],ref[5:]) or not np.array_equal(row[~pos[ref]],ref[~pos[ref]]):raise ValueError('protected position')
                if (not sc['enabled'] or (len(a) and not pos[ref[0]])) and not np.array_equal(ref,row):raise ValueError('fallback')
            ranked_rows.append(row)
        orders.append(np.stack(ranked_rows) if ranked_rows else np.empty(scores.shape,int))
    return tuple(orders)
def gate(score,order,z,scene,calibrated=True):
    # Mutual top matches must agree with the underlying score. A recommendation is not an identity merge.
    keep=np.zeros(score.shape,bool)
    if not score.size:return keep
    f,b=order
    for i,j in enumerate(f[:,0]):
        if b[j,0]!=i:continue
        gap1=score[i,j]-np.max(np.delete(score[i],j)) if score.shape[1]>1 else .0
        gap2=score[i,j]-np.max(np.delete(score[:,j],i)) if score.shape[0]>1 else .0
        raw=z['raw'][i,j];margin=min(gap1,gap2)
        if scene=='corridor' and calibrated:
            passes=raw>=.68 and margin>=.055 and z['spatial'][i,j]>=.48 and z['gap'][i,j]>=1
        elif calibrated:
            passes=raw>=.70 and margin>=.05 and z['coincident'][i,j]>=8 and (z['sync'][i,j]>=.36 or z['world'][i,j]>=.62)
        else:
            passes=raw>=.79 and margin>=.09 and z['dino_raw'][i,j]>=.60
        keep[i,j]=passes
    return keep
def predict(z,gg,scene,spec,sizes):
    base=make_scores(z,scene,spec)
    orders={k:ordinary(score) for k,score in base.items()}
    gates={};weights={};aux={}
    def add(name,src,size,policy,mode,ix=0):
        g,q=gg[size,policy]
        scale=get_scale(spec,scene,src,size,policy)
        orders[name]=ranked(base[src],g[ix],q,scale,mode)
    for sz in sizes:
        suffix='' if sz==320 else '_hq'
        for pol in included_policies(sz,spec):
            add('source_'+pol+suffix,'reference',sz,pol,'fixed')
            add('quality_'+pol+suffix,'proposed',sz,pol,'quality')
            g,q=gg[sz,pol]
            aux[f'avail_{pol}{suffix}']=np.isfinite(g[0])
            aux[f'q_{pol}{suffix}']=q
        add('fixed_multi'+suffix,'proposed',sz,'multi','fixed')
        add('wide'+suffix,'proposed',sz,'multi','wide')
        add('simple_motion'+suffix,'uncalibrated',sz,'multi','quality')
        add('visual_motion'+suffix,'appearance',sz,'multi','quality')
        add('auto_motion'+suffix,'auto',sz,'multi','quality')
        add('travel_motion'+suffix,'travel',sz,'multi','quality')
        add('portable_motion'+suffix,'generic',sz,'multi','quality')
        for ix,tag in enumerate(CONTROL_NAMES[1:],1):
            add(tag+suffix,'proposed',sz,'multi','quality',ix)
            if spec.get('rescue') and sz==320:add(tag+'_rescue','proposed',sz,'rescue','quality',ix)
    for key,order in orders.items():
        for r in order:
            if r.size and not np.array_equal(np.sort(r,axis=1),np.broadcast_to(np.arange(r.shape[1]),r.shape)):raise ValueError('gallery changed')
    for method in ['proposed','quality_multi','uncalibrated','simple_motion','generic','portable_motion','appearance','visual_motion','travel','travel_motion','auto','auto_motion']:
        src=dict(quality_multi='proposed',simple_motion='uncalibrated',portable_motion='generic',visual_motion='appearance',travel_motion='travel',auto_motion='auto').get(method,method)
        if method in orders:gates[method]=gate(base[src],orders[method],z,scene if src!='generic' else 'unseen',src not in ('uncalibrated','appearance','auto'))
    return orders,gates,aux,base
def destination(s,scene):
    return CACHE/f'predictions/{s}_{scene}.npz'
def package(s,scene,spec):
    sizes=spec['sizes']
    keys,z,gg=experiment_input(s,scene,spec)
    orders,gates,aux,base=predict(z,gg,scene,spec,sizes)
    path=destination(s,scene)
    if s in FRESH and (R/'seal.json').is_file():raise ValueError('sequence_1 already sealed')
    blob=dict(policy=sha(CONFIG),one=np.array(keys[0],'U64'),two=np.array(keys[1],'U64'),**aux)
    for variant,order in orders.items():
        for side,m in enumerate(order):blob[f'o{side}_{variant}']=m.astype(np.int32)
    for variant,choices in gates.items():blob['gate_'+variant]=choices
    for variant,mat in base.items():blob['score_'+variant]=mat
    npz(path,**blob)
    sources={}
    for c in PAIR[scene]:
        sources[str(c)]=dict(tracks=sha(tracks_path(s,c)),description=sha(desc_path(s,c)),
            visual=sha(CACHE/f'dino/{s}_{c}.npz'),
            gait={str(size):sha(CACHE/f'gait{size}/{s}_{c}.npz') for size in sizes})
        if spec.get('rescue'):sources[str(c)]['partial']=sha(CACHE/f'partial_gait/{s}_{c}.npz')
    return dict(clip=s,scene=scene,sha256=sha(path),rows=list(map(len,keys)),variants=len(orders),adaptive_clock=overlap_hint(z,base['appearance']),sources=sources)
def check_spec(spec):
    for rel,digest in spec['code'].items():must(D/rel,digest)
    for rel,digest in spec['external'].items():must(PRE/rel,digest)
    for rel,digest in spec['b10'].items():must(TEN/rel,digest)
def run(sets):
    spec=load(CONFIG);check_spec(spec)
    for name in sets:
        receipts=[]
        for s,scene,cams in clips(name):
            item=package(s,scene,spec);receipts.append(item)
            print('PREDICT',name,s,scene,item['rows'],item['variants'],flush=True)
        if name=='new':
            assert len(receipts)==len(PAIR)*len(FRESH)
            tr=load(R/'tracking_seal.json')
            assert tr['blocks']==32 and tr['code']==sha(D/'code/stable101.py')
            save(R/'seal.json',dict(completed=now(),policy=sha(CONFIG),n_banks=len(receipts),banks=receipts,stable=sha(R/'tracking_seal.json')))
        else:save(R/f'predictions_{name}.json',dict(completed=now(),policy=sha(CONFIG),n_banks=len(receipts),banks=receipts))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sets',nargs='+',choices=('dev','valid','history','supp','boot','new'))
    run(p.parse_args().sets)
