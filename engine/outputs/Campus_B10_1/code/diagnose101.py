"""Gait-only retrieval, observed coverage, support and failure accounting.
Works after prediction. Evaluation support is never exposed to the predictor.
"""
from evaluate101 import *
from score101 import ground,support_for
from extension101 import augmented
TASKS=['ordered','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5','reference','proposed']
def cases_for(mats,base,y,keep):
    scores=[*mats,base['reference'],base['proposed']]
    for side in range(2):
        x,v=y[side],y[1-side]
        eligible=directions(keep)[side]
        matrices=[directions(a)[side] for a in scores]
        for i in np.flatnonzero(x>=0):
            row=eligible[i]
            truth=(v[row]==x[i])
            if not truth.any():continue
            result=[]
            for m in matrices:
                vec=m[i,row];assert np.isfinite(vec).all()
                rank,ap=find_rank(truth,np.argsort(-vec,kind='stable'))
                result.append([float(rank==1),float(rank<=5),ap])
            result=np.asarray(result)
            yield side,i,int(x[i]),int(row.sum()),np.vstack([result,result[2:7].mean(0)])
def compare_gait(gg,base,y,sizes):
    masks={key:np.isfinite(val[0][0]) for key,val in gg.items()}
    for key,mask in masks.items():
        size,policy=key
        selectors={'own':mask}
        if policy in ('single','multi'):
            selectors['common_windows']=mask&masks[size,'single']&masks[size,'multi']
        if len(sizes)>1 and policy=='multi':
            selectors['common_scale']=mask&masks[320,'multi']&masks[512,'multi']
        for group,valid in selectors.items():
            for side,i,pid,gallery,z in cases_for(gg[key][0],base,y,valid):
                yield (size,policy,group),(pid,gallery,z,side,i)
def scores_summary(data):
    n=len(data)
    if not n:return []
    a=np.stack([x[2] for x in data])
    out=[]
    ids,ix=np.unique([x[0] for x in data],return_inverse=True)
    for j,name in enumerate(TASKS+['shuffle_mean']):
        m=counts(a[:,j]);d=a[:,0,0]-a[:,j,0]
        out.append(dict(method=name,**m,ids=len(ids),gallery_avg=round(float(np.mean([x[1] for x in data])),3),
               ordered_wins=int((d>0).sum()),ordered_losses=int((d<0).sum()),delta=round(float(d.mean()),7)))
    return out
def assess_support(s,scene,keys,ys,size,policies):
    usable={pol:{} for pol in policies};rows=[]
    for side,cam in enumerate(PAIR[scene]):
        vv=load_gait(s,cam,size);items=selected(s,cam);gt=ground(s,cam)
        for pol in policies:
            current=augmented(s,cam) if pol=='rescue' else vv
            idx,q,z,refs=gait_vectors(keys[side],current,'multi' if pol=='rescue' else pol)
            for i,quality,traces in zip(idx,q,refs):
                frames={int(k) for w in traces for k in current['frames'][w] if k>=0}
                pid=ys[side][i]
                num=0 if pid<0 else support_for(items[keys[side][i]],gt,frames,pid)
                ratio=num/len(frames)
                usable[pol][side,int(i)]=ratio
                rows.append((size,pol,int(pid>=0),len(frames),num,ratio,float(quality)))
    return usable,rows
def diagnose_errors(base,y,gg,spec,scene):
    for route in ('reference','proposed'):
        for (size,pol),(g,q) in gg.items():
            sc=get_scale(spec,scene,route,size,pol)
            priority=ordinary(base[route])
            revised=ranked(base[route],g[0],q,sc,'quality' if route=='proposed' else 'fixed')
            for side in (0,1):
                one,two=y[side],y[1-side]
                dist=directions(g[0])[side]
                mask=np.isfinite(dist)
                if route=='proposed':mask&=directions(certainty(q))[side]>0
                for i in np.flatnonzero(one>=0):
                    yes=two==one[i];row=priority[side][i];valid=mask[i]
                    if not yes.any() or yes[row[0]]:continue
                    ok=row[:5];true=ok[yes[ok]&valid[ok]]
                    if not yes[ok].any():reason='beyond_five'
                    elif not valid.any():reason='missing_comparisons'
                    elif not valid[row[0]]:reason='winner_unavailable'
                    elif not len(true):reason='positive_unavailable'
                    elif not sc['enabled']:reason='uncalibrated'
                    elif yes[revised[side][i,0]]:reason='rescued'
                    elif dist[i,true].max()<=dist[i,row[0]]:reason='favored_wrong'
                    else:reason='insufficient_or_competing'
                    yield (route,size,pol),reason
def grouping(z):
    keys=['beyond_five','missing_comparisons','winner_unavailable','positive_unavailable',
        'uncalibrated','favored_wrong','insufficient_or_competing','rescued']
    a=Counter(z)
    return dict(errors=len(z),**{k:a[k] for k in keys})
def support_summary(rows):
    a=np.array(rows,float).reshape(-1,5)
    mapped=a[a[:,0]>0]
    return dict(tracks=len(a),mapped=len(mapped),frames=int(a[:,1].sum()),hits=int(a[:,2].sum()),
           mean_quality=rate(a[:,4].sum(),len(a)),support_mapped=rate(mapped[:,3].sum(),len(mapped)),
           above70=int((mapped[:,3]>=.70).sum()),complete=int((mapped[:,3]==1).sum()))
def main(part,dry=False):
    spec=load(W/'trial.json' if dry else CONFIG);check_spec(spec)
    if not dry:
        seal=load(R/('seal.json' if part=='new' else f'predictions_{part}.json'));must(CONFIG,seal['policy'])
        spans={(q['clip'],q['scene']):q for q in seal['banks']}
    elif part=='new':raise ValueError('no new pilot')
    scores=defaultdict(list);drops=defaultdict(list);support=defaultdict(list);aligned=defaultdict(list)
    counters=Counter();physical=[]
    for s,scene,cams in clips(part):
        if not dry:must(destination(s,scene),spans[s,scene]['sha256'])
        keys,z,gg=experiment_input(s,scene,spec);base=make_scores(z,scene,spec)
        if not dry:
            with np.load(destination(s,scene),allow_pickle=False) as f:
                for k,t in base.items():
                    if not np.array_equal(f['score_'+k],t):raise ValueError(('result differs from sealed scores',s,scene,k))
        for cutoff in (.3,.5):
            old,y=labels(s,scene,cutoff);assert old==keys
            accuracy={}
            if cutoff==.3:
                for size in spec['sizes']:
                    cond,rows=assess_support(s,scene,keys,y,size,included_policies(size,spec))
                    for pol in cond:accuracy[size,pol]=cond[pol]
                    for sz,pol,ok,n,h,p,q in rows:
                        for a in scope(scene):
                            for name in ('all','high' if q>=.80 else 'mid' if q>=.70 else 'low'):
                                support[a,sz,pol,name].append([ok,n,h,p,q])
            for (size,pol,setting),(pid,length,meas,side,i) in compare_gait(gg,base,y,spec['sizes']):
                for a in scope(scene):
                    scores[a,cutoff,size,pol,setting].append((pid,length,meas))
                if cutoff==.3 and setting=='own' and pol in ('single','multi','rescue'):
                    tr=accuracy[size,pol]
                    other=np.flatnonzero(y[1-side]==pid)
                    pair=min(tr[side,i],max(tr.get((1-side,j),0.) for j in other))
                    stratum='aligned' if pair>=.70 else 'other'
                    for a in scope(scene):aligned[a,size,pol,stratum].append((pid,length,meas))
            for (route,sz,policy),why in diagnose_errors(base,y,gg,spec,scene):
                for a in scope(scene):drops[a,cutoff,route,sz,policy].append(why)
        for c in cams:
            for size in spec['sizes']:
                p=CACHE/f'mask{size}/{s}_{c}.npz'
                with np.load(p,allow_pickle=False) as h:meta=json.loads(str(h['metadata']))
                physical.append(dict(scene=scene,clip=s,cam=c,size=size,**{k:meta[k] for k in ('tracks','single','retry','adaptive','unique','tried','passed','crops','seconds')}))
        print('DIAG',s,scene,flush=True)
    target=(W/'trial' if dry else R)/part
    emit(target/'input.csv',physical)
    if scores:emit(target/'gait_only.csv',[dict(scene=a,cutoff=cut,size=size,policy=pol,subset=sub,**r)
        for (a,cut,size,pol,sub),data in scores.items() for r in scores_summary(data)])
    if drops:emit(target/'failure.csv',[dict(scene=a,cutoff=cut,source=route,size=size,policy=pol,**grouping(data))
        for (a,cut,route,size,pol),data in drops.items()])
    if aligned:emit(target/'alignment.csv',[dict(scene=a,size=sz,policy=pol,stratum=sub,**m)
        for (a,sz,pol,sub),data in aligned.items() for m in scores_summary(data)])
    if support:emit(target/'support.csv',[dict(scene=a,size=sz,policy=pol,stratum=sub,**support_summary(data))
        for (a,sz,pol,sub),data in support.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sets',nargs='+',choices=['dev','valid','history','supp','new']);p.add_argument('--trial',action='store_true')
    opt=p.parse_args()
    for part in opt.sets:main(part,opt.trial)
