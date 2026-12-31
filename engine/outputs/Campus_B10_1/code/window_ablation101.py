"""Extra audit of adaptive windows and of confidence weighting. No parameter search.
Runs only against previously sealed matrices. Check exact base and main rankings before
reading labels. No individual judgments, keys or features leave the working folder.
"""
from common101 import *
import transfer101 as tr
from transfer_metrics101 import read_prediction
from matrix101 import gait_matrix,load_gait,read_visual,evidence
from predict101 import CONFIG,make_route,ordinary,build_context,get_scale,ranked,certainty
from portable101 import rules
from collections import defaultdict
from cohort101 import annotated,assign,recipe,trials
import distance_link101 as link
PLAN=D/'design/window_ablation.json'
AUD=R/'window_ablation'
POLICIES=('single','retry','auto','best','multi','uniform')
NOVEL=('new34','new67','sibling','oblique')
def register():
    assert not any(z.exists() for z in (PLAN,R/'distance/seal.json',R/'repeat/seal.json'))
    refs=['cohort101','distance_link101','predict101','matrix101','quality101','transfer101','transfer_metrics101','funnel101','portable101','window_ablation101']
    save(PLAN,dict(created=now(),code={k:sha(D/f'code/{k}.py') for k in refs},
        purpose='Separate adaptive selection of windows from continuous gait weighting. Supplementary analysis after observing the original and extension scores, set up before sealing D and R. No use in deployment or model selection.',
        versions=list(POLICIES),frozen='All use the exact same scores from the physical route, gallery, k, weight and S2 multi calibration. In single use only the first planned window. Retry additionally allows its retry. Auto considers only the highest quality automatic window. Best takes the highest quality passing window from all strategies. Multi pools consistent windows. Uniform keeps the multi features, window screening and protected positions, using coefficient one for every available gait pair in the final fusion.',
        populations='All extension periods with B7. Follow-up D on eight unseen cameras with far model, R on road20 and turn13 independently with both detectors. All blocks shown individually and by camera pair as well. Label-free eligible and rerank fraction, paired gains and losses on evaluable queries at support .30 and .50. Normal ranking with multi and baseline must equal their sealed counterparts across both directions. No testing-based adjustment.'))
def prepare(phase,r):
    s,sc=r['clip'],r['scene'];h=recipe(phase);cams=h['pairs'][sc]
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
    keys,stored,_,info=read_prediction(fp,r)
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
    base=ordinary(b);data={}
    for pol in POLICIES:
        if pol!='uniform':
            all_dist,q=gait_matrix(keys,gaits,pol);g=all_dist[0]
        valid=np.isfinite(g)&(certainty(q)>0)
        if pol=='uniform':
            # Remove only the continuous adjustment, with the identical set of valid slots.
            q=np.where(valid,1.,0.)
        ords=ranked(b,g,q,scale)
        data[pol]=(ords,valid)
    for calc,original in [(base,stored['routed']),(data['multi'][0],stored['motion'])]:
        assert all(np.array_equal(a,b) for a,b in zip(calc,original)),(phase,s,sc)
    assert np.array_equal(data['multi'][1],info['available'])
    assert bool(info['enabled'])==scale['enabled']
    return items,cams,h,base,data,bool(scale['enabled'])
KEYS=['queries','comparable','changed','scored','paired','active','correctable','base','correct','gains','losses']
def block(phase,r):
    items,cams,h,base,data,enabled=prepare(phase,r)
    s,sc=r['clip'],r['scene'];arm=r.get('arm','old')
    labels=[annotated(c,*h['test'][s]) for c in cams]
    for cut in [.3,.5]:
        ids=[assign(c,g,z,cut) for c,g,z in zip(cams,labels,items)]
        y=[np.array([a[k] if a.get(k) is not None else -1 for k in z],dtype=int) for a,z in zip(ids,items)]
        for pol,(matrix,valid) in data.items():
            count=dict.fromkeys(KEYS,0)
            for side in (0,1):
                gallery=y[1-side]
                if not len(gallery):continue
                for i,pid in enumerate(y[side]):
                    ranked5=base[side][i,:5];a=ranked5[0];b=matrix[side][i,0]
                    ok=(valid if side==0 else valid.T)[i]
                    on=bool(enabled and ok[a] and ok[ranked5].sum()>=2)
                    count['queries']+=1;count['comparable']+=int(on);count['changed']+=int(a!=b)
                    if not on:assert a==b
                    if pid<0 or not np.any(gallery==pid):continue
                    gt=gallery==pid
                    count['scored']+=1;count['active']+=int(on)
                    count['paired']+=int((ok & gt).any())
                    count['correctable']+=int(on and not gt[a] and (ok[ranked5] & gt[ranked5]).any())
                    count['base']+=int(gt[a]);count['correct']+=int(gt[b])
                    count['gains']+=int(gt[b] and not gt[a]);count['losses']+=int(gt[a] and not gt[b])
            yield dict(phase=phase,arm=arm,scene=sc,clip=s,policy=pol,cutoff=cut,**count)
def reduce_groups(rows):
    bins=defaultdict(list)
    for r in rows:
        scenes=[r['scene']]
        if r['phase']!='repeat':scenes.append('unseen' if r['phase']=='distance' else 'overall')
        for scene in scenes:
            bins[r['phase'],r['arm'],scene,r['policy'],r['cutoff']].append(r)
    for (phase,arm,scene,method,cut),group in bins.items():
        aggregate={k:sum(z[k] for z in group) for k in KEYS}
        assert aggregate['correct']-aggregate['base']==aggregate['gains']-aggregate['losses']
        folder=phase if phase=='extension' else phase+'/'+arm
        if method=='multi':
            for ref,column in [('routed','base'),('motion','correct')]:
                score=next(x for x in table(R/f'{folder}/summary.csv') if x['scene']==scene and x['method']==ref and float(x['cutoff'])==cut)
                assert int(score['n'])==aggregate['scored'] and round(float(score['correct'] or 0))==aggregate[column],(phase,arm,scene,cut)
        yield dict(phase=phase,arm=arm,scene=scene,policy=method,cutoff=cut,blocks=len(group),**aggregate)
def run(phase):
    policy=load(PLAN)
    for name,ref in policy['code'].items():must(D/f'code/{name}.py',ref)
    if phase=='extension':seal=tr.XSEAL;tr.enable()
    else:
        seal=R/phase/'seal.json'
        assert load(seal)['completed']>=policy['created']
    rows=[]
    for r in trials(phase):
        if phase=='distance' and (r['arm']!='far' or r['scene'] not in NOVEL):continue
        rows.extend(block(phase,r));print(phase,r.get('arm','old'),r['clip'],r['scene'],flush=True)
    assert len(rows)=={'extension':24,'distance':12,'repeat':24}[phase]*len(POLICIES)*2
    totals=list(reduce_groups(rows))
    AUD.mkdir(exist_ok=True,parents=True)
    files={phase+'_blocks.csv':rows,phase+'.csv':totals}
    for name,arr in files.items():emit(AUD/name,arr)
    save(AUD/(phase+'.json'),dict(created=now(),policy=sha(PLAN),predictions=sha(seal),files={n:sha(AUD/n) for n in files}))
    print('VERIFIED',phase,len(rows),len(totals),flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['register']:register()
    elif len(sys.argv)==2 and sys.argv[1] in ['extension','distance','repeat']:run(sys.argv[1])
    else:raise SystemExit('register | extension | distance | repeat')
