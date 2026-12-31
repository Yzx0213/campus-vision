"""Paired full-gallery evaluation. Unseen clips cannot be opened without a prediction seal."""
from predict101 import *
from score101 import labels,find_rank,quick,ordering,packed,allowed
from collections import Counter,defaultdict
from functools import lru_cache
import argparse
CONTRASTS=[
    ('auto','osnet'),('auto','appearance'),('auto_motion','auto'),('proposed','auto'),
    ('travel','reference'),('travel','proposed'),('travel_motion','travel'),
    ('visual_motion','appearance'),('quality_rescue','proposed'),('source_rescue','reference'),
    ('quality_rescue','quality_multi'),('quality_rescue','shuffle_mean_rescue'),('quality_rescue','still_rescue'),
    ('reference','osnet'),('appearance','osnet'),('uncalibrated','osnet'),('proposed','osnet'),
    ('osnet_physical','osnet'),('proposed','osnet_physical'),('proposed','uncalibrated'),('proposed','reference'),
    ('basic','reference'),('generic','reference'),('proposed','basic'),('source_single','reference'),
    ('source_retry','reference'),('source_multi','reference'),('source_multi','source_single'),
    ('quality_multi','proposed'),('quality_multi','reference'),('quality_multi','still'),
    ('quality_multi','shuffle_mean'),('quality_multi','fixed_multi'),('quality_multi','quality_single'),
    ('quality_multi','quality_best'),('quality_multi','quality_auto'),('fixed_multi','proposed'),
    ('simple_motion','uncalibrated'),('portable_motion','generic'),('wide','proposed'),
    ('quality_multi_hq','proposed'),('quality_multi_hq','quality_multi'),('quality_multi_hq','shuffle_mean_hq'),
    ('source_multi_hq','reference'),('quality_multi_hq','still_hq'),('simple_motion_hq','uncalibrated')]
def rate(a,b):return round(float(a/b),7) if b else None
def scope(scene):
    return [scene,'known' if scene in KNOWN else 'unseen','overall']
def read_pred(s,scene,item):
    allowed(s)
    path=destination(s,scene);must(path,item['sha256'])
    with np.load(path,allow_pickle=False) as q:
        must(CONFIG,str(q['policy']))
        keys=[q[a].tolist() for a in ['one','two']]
        orders={a[3:]:(q[a],q['o1_'+a[3:]]) for a in q.files if a.startswith('o0_')}
        gates={a[5:]:q[a] for a in q.files if a.startswith('gate_')}
        aux={a:q[a] for a in q.files if a.startswith(('avail_','q_'))}
    return keys,orders,gates,aux
def pilot(s,scene,spec):
    if s in SLICES:raise RuntimeError('Pilot is for sequence_2 only')
    keys,z,gg=experiment_input(s,scene,spec)
    orders,gates,aux,_=predict(z,gg,scene,spec,spec['sizes'])
    return keys,orders,gates,aux
def acceptance(s,scene,y,orders,gates):
    for name,mat in gates.items():
        assert (mat.sum(0)<=1).all() and (mat.sum(1)<=1).all()
        one,two=y
        mapped=(one[:,None]>=0)&(two[None,:]>=0)
        truth=(one[:,None]==two[None,:])&mapped
        hit=int((mat&truth).sum())
        false=int((mat&mapped&~truth).sum())
        unknown=int((mat&~mapped).sum())
        no_peer=without=0
        for a,b,t in [(one,two,mat),(two,one,mat.T)]:
            missing=(a>=0)&~np.isin(a,b)
            no_peer+=int(missing.sum())
            without+=int(t[missing].sum())
        yield dict(scene=scene,clip=s,method=name,candidates=int(mat.size),
                  proposals=int(mat.sum()),matches=hit,conflicts=false,unresolved=unknown,
                  joint_people=len((set(one)&set(two))-{-1}),joint_found=len(set(one[np.where(mat&truth)[0]])),
                  mapped_no_peer=no_peer,accepted_no_peer=without)
def gate_summary(rows):
    keys=['candidates','proposals','matches','conflicts','unresolved','joint_people','joint_found','mapped_no_peer','accepted_no_peer']
    r={k:sum(int(x[k]) for x in rows) for k in keys}
    return dict(**r,precision_mapped=rate(r['matches'],r['matches']+r['conflicts']),
         precision_conservative=rate(r['matches'],r['proposals']),person_block_recall=rate(r['joint_found'],r['joint_people']),
         false_accept_no_peer=rate(r['accepted_no_peer'],r['mapped_no_peer']))
def detail(s,scene,sides,orders,aux,spec):
    for side in [0,1]:
        q,gal=sides[side],sides[1-side]
        for i,pid in enumerate(q):
            if pid<0:continue
            gt=gal==pid
            if not gt.any():continue
            marks={}
            for method,lr in orders.items():
                pos,ap=find_rank(gt,lr[side][i])
                marks[method]=(float(pos==1),float(pos<=5),ap)
            for suffix in ['','_hq','_rescue']:
                if 'shuffle1'+suffix in marks:
                    marks['shuffle_mean'+suffix]=tuple(np.asarray([marks['shuffle'+str(j)+suffix] for j in range(1,6)]).mean(0))
            cov={}
            for size in spec['sizes']:
                suffix='' if size==320 else '_hq'
                for policy in included_policies(size,spec):
                    key=policy+suffix
                    avail=directions(aux['avail_'+key])[side][i]
                    qmat=directions(aux['q_'+key])[side][i]
                    for route in ('proposed','reference'):
                        base=orders[route][side][i];candidate=base[:5]
                        enabled=get_scale(spec,scene,route,size,policy)['enabled']
                        kept=(avail&(certainty(qmat)>0)) if route=='proposed' else avail
                        top=int(base[0]);rest=kept[candidate]
                        active=enabled and kept[top] and rest.sum()>=2
                        err=not gt[top]
                        reachable=bool(gt[candidate].any())
                        solvable=bool(active and (gt[candidate]&rest).any())
                        method=('quality_' if route=='proposed' else 'source_')+key
                        improved=marks[method][0]>marks[route][0];lost=marks[method][0]<marks[route][0]
                        assert not improved or (err and solvable)
                        cov[route,size,policy]=np.array([1,avail.any(),(avail & gt).any(),kept[top],active,err,
                            err and reachable,err and solvable,improved,lost,orders[method][side][i,0]!=top],int)
            yield (s,scene,side,int(pid),marks,cov)
def counts(a):
    if not len(a):return dict(n=0,correct=0,correct5=0,rank1=None,rank5=None,mAP=None)
    n=len(a);x=np.asarray(a).sum(0)
    return dict(n=n,correct=round(float(x[0]),4),correct5=round(float(x[1]),4),
                rank1=rate(x[0],n),rank5=rate(x[1],n),mAP=rate(x[2],n))
def unpack(data,method):
    return np.array([r[4][method] for r in data],float).reshape(-1,3)
def paired(data,series):
    names=[(k,ref) for k,ref in CONTRASTS if k in series and ref in series]
    if not data:return
    pids=[r[3] for r in data]
    persons,inv=np.unique(pids,return_inverse=True)
    counts=np.bincount(inv)
    rng=np.random.default_rng(101)
    resamp=rng.multinomial(len(persons),np.full(len(persons),1./len(persons)),size=5000)
    den=resamp@counts
    times=np.asarray([r[0] for r in data]);blocks=sorted(set(times))
    for name,ref in names:
        delta=series[name]-series[ref]
        by_pid=np.bincount(inv,weights=delta[:,0])
        boot=(resamp@by_pid)/den
        omit=[delta[times!=b,0].mean() for b in blocks if (times!=b).any()]
        gain=np.array([delta[times==b,0].sum() for b in blocks])
        lo,hi=np.percentile(boot,[2.5,97.5]) if len(persons)>1 else (None,None)
        yield dict(method=name,comparator=ref,n=len(data),ids=len(persons),blocks=len(blocks),
              wins=int((delta[:,0]>0).sum()),losses=int((delta[:,0]<0).sum()),
              better_ids=int((by_pid>0).sum()),worse_ids=int((by_pid<0).sum()),
              delta_rank1=round(float(delta[:,0].mean()),7),delta_rank5=round(float(delta[:,1].mean()),7),
              delta_map=round(float(delta[:,2].mean()),7),delta_id_macro=round(float(np.mean(by_pid/counts)),7),
              low=None if lo is None else round(float(lo),7),high=None if hi is None else round(float(hi),7),
              improved_blocks=int((gain>0).sum()),worse_blocks=int((gain<0).sum()),
              omit_low=min(omit) if omit else None,omit_high=max(omit) if omit else None)
def summarize_coverage(data):
    if not data:return
    labels=('n','query_has_partner_mask','paired','winner_usable','active','errors','error_in5','actionable_errors','rescued','lost','changed_first')
    for rkey in data[0][5]:
        route,size,policy=rkey
        a=sum(row[5][rkey] for row in data)
        yield dict(source=route,size=size,policy=policy,**dict(zip(labels,map(int,a))),
            paired_rate=rate(a[2],a[0]),active_rate=rate(a[4],a[0]),net=int(a[8]-a[9]))
def aggregate(part,cutoff,all_rows,recommendations,pred_methods,period):
    d=defaultdict(list);g=defaultdict(list)
    for row in all_rows:
        for key in scope(row[1]):d[key].append(row)
    for row in recommendations:
        for key in scope(row['scene']):g[key,row['method']].append(row)
    result=defaultdict(list)
    for key in list(KNOWN if part!='new' else PAIR)+(['known','unseen','overall'] if part=='new' else ['overall']):
        subset=d[key]
        basic=dict(split=part,cutoff=cutoff,scene=key)
        series={m:unpack(subset,m) for m in sorted(pred_methods)}
        for method,a in series.items():
            result['summary'].append(dict(**basic,method=method,identities=len({r[3] for r in subset}),**counts(a)))
        for row in paired(subset,series):result['paired'].append(dict(**basic,**row))
        for row in summarize_coverage(subset):result['coverage'].append(dict(**basic,**row))
        for s,m in sorted(g):
            if s==key:result['gates'].append(dict(**basic,method=m,**gate_summary(g[s,m])))
    result['by_period']=period
    return result
def run_stage(part,spec,dry):
    stores=defaultdict(list)
    if not dry:
        manifest=load(R/('seal.json' if part=='new' else f'predictions_{part}.json'))
        must(CONFIG,manifest['policy'])
        sources={(r['clip'],r['scene']):r for r in manifest['banks']}
        assert set(sources)=={(s,scene) for s,scene,_ in clips(part)}
    members=list(clips(part))
    # Keep only small rank matrices across the two label sensitivity cutoffs.
    preds={(s,a):pilot(s,a,spec) if dry else read_pred(s,a,sources[s,a]) for s,a,c in members}
    for cutoff in (.30,.50):
        rows=[];links=[];period=[];methods=set()
        for s,scene,cams in members:
            keys,orders,gates,aux=preds[s,scene]
            k,y=labels(s,scene,cutoff);assert k==keys
            data=list(detail(s,scene,y,orders,aux,spec));rows.extend(data)
            links.extend(acceptance(s,scene,y,orders,gates))
            names=set(orders)|{'shuffle_mean'}
            if 'shuffle1_hq' in orders:names.add('shuffle_mean_hq')
            if 'shuffle1_rescue' in orders:names.add('shuffle_mean_rescue')
            if methods:assert names==methods
            methods=names
            for m in sorted(names):
                r=counts(unpack(data,m))
                if m in orders:
                    basic=packed(quick(y,orders[m]))
                    if r['n']!=basic['n'] or r['correct']!=basic['correct'] or (r['n'] and abs(r['mAP']-basic['mAP'])>2.e-7):
                        raise ValueError(('independent scorer discrepancy',s,scene,m))
                period.append(dict(split=part,cutoff=cutoff,scene=scene,clip=s,method=m,
                                 tracks_a=len(y[0]),tracks_b=len(y[1]),mapped=int(sum((g>=0).sum() for g in y)),
                                 identities=len({q[3] for q in data}),**r))
            print('SCORE',part,cutoff,s,scene,len(data),flush=True)
        for tag,values in aggregate(part,cutoff,rows,links,methods,period).items():stores[tag]+=values
    if part=='history':
        for key,n,h,c5,ap in [('plaza',110,73,101,.7608948),('corridor',38,11,25,.4261492)]:
            r=next(x for x in stores['summary'] if x['scene']==key and x['cutoff']==.3 and x['method']=='reference')
            assert (r['n'],r['correct'],r['correct5'])==(n,h,c5) and abs(r['mAP']-ap)<1e-6
    return stores
def main(parts,dry):
    spec=load(W/'trial.json' if dry else CONFIG);check_spec(spec)
    for part in parts:
        bucket=run_stage(part,spec,dry)
        target=(W/'trial' if dry else R)/part
        for k,v in bucket.items():
            if v:emit(target/(k+'.csv'),v)
        for r in bucket['summary']:
            if r['cutoff']==.30 and r['method'] in ['reference','proposed','quality_multi','quality_multi_hq']:
                print(part,r['scene'],r['method'],r['correct'],r['n'],r['mAP'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sets',nargs='+',choices=('dev','valid','history','supp','new'))
    p.add_argument('--trial',action='store_true')
    a=p.parse_args();main(a.sets,a.trial)
