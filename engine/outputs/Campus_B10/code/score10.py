"""Evaluate sealed predictions; never called by segmentation, calibration or ranking."""
from common10 import *
from collections import Counter,defaultdict
from infer10 import gallery,past
from rank10 import METHODS
import math

NAMES=METHODS+('B10',)
def evaluate_one(v,s,scene,record):
    p=rank_path(v,s,scene)
    require(p,record['prediction_hash'])
    group,bank,b=gallery(scene,s,v)
    keys=[[x.tracklet_key for x in side] for side in bank.e.tracks]
    with np.load(p,allow_pickle=False) as raw:
        d={k:raw[k] for k in raw.files}
    if not np.array_equal(d['base'],b):raise ValueError('baseline scores changed')
    for side in [0,1]:
        a=b.T if side else b
        ref=np.argsort(-a,axis=1,kind='stable')
        if keys[side]!=d[f'keys{side}'].tolist():raise ValueError('key order changed')
        order=d[f'orders{side}']
        assert order.shape==(len(a),len(NAMES),a.shape[1])
        assert np.array_equal(order[:,0],ref)
        assert (np.sort(order[:,:,:5],axis=2)==np.sort(ref[:,:5],axis=1)[:,None,:]).all()
        assert (order[:,:,5:]==ref[:,None,5:]).all()
        for i in range(len(a)):
            if d[f'status{side}'][i]!='active':assert (order[i,:-1]==ref[i]).all()
            if d[f'strict_status{side}'][i]!='active':assert (order[i,-1]==ref[i]).all()
    gtdata={f'cam_{c}':past.gt(c,past.st.sids(c,s)) for c in PAIRS[scene]}
    result=[];n_common={}
    for cutoff in (.30,.50):
        mapping=past.map_tracklets_to_gt(group,gtdata,iou_thresh=.50,min_match_ratio=cutoff)
        common=({mapping.get(t) for t in keys[0]} & {mapping.get(t) for t in keys[1]})-{None}
        n_common[cutoff]=len(common)
        for side in [0,1]:
            for i,k in enumerate(keys[side]):
                pid=mapping.get(k)
                if pid not in common:continue
                target=np.array([mapping.get(key)==pid for key in keys[1-side]],bool)
                order=d[f'orders{side}'][i]
                true=target[order]
                rank=1+np.argmax(true,axis=1)
                ap=(true.cumsum(axis=1)*true/np.arange(1,len(target)+1)).sum(axis=1)/target.sum()
                # Diagnostic partition of baseline mistakes. No model or ranking inputs are changed.
                original=order[0]
                positive=original[:5][target[original[:5]]]
                usable=positive[d[f'n{1-side}'][positive]>=24]
                failure='already_correct'
                if rank[0]>1:
                    if not len(positive):failure='outside_top5'
                    elif d[f'n{side}'][i]<24:failure='query_not_usable'
                    elif d[f'n{1-side}'][original[0]]<24:failure='winner_not_usable'
                    elif not len(usable):failure='positive_not_usable'
                    else:failure='exchange_possible'
                if rank[0]>1 and rank[1]==1:assert failure=='exchange_possible'
                # Store aggregate outcomes, not the identity map or the ranks of non-matching people.
                case=hashlib.sha256(f'{v}/{s}/{scene}/{side}/{i}/B10'.encode()).hexdigest()[:12]
                row=dict(version=v,scene=scene,part=s,side=side,cutoff=cutoff,person=int(pid),case=case,
                     status=str(d[f'status{side}'][i]),primary_status=str(d[f'strict_status{side}'][i]),
                     bilateral=int(d[f'n{side}'][i]>=24 and (d[f'n{1-side}'][target]>=24).any()),
                     complete=int(d[f'n{side}'][i]==30 and (d[f'n{1-side}'][target]==30).any()),
                     qlen=int(d[f'n{side}'][i]),failure=failure,rank=rank,ap=ap,changed=order[:,0]!=order[0,0])
                result.append(row)
    return result,n_common,[len(keys[1]),len(keys[0])]

def split_summary(items,shared,galleries,cut,v,scene,s):
    block=[]
    for j,name in enumerate(NAMES):
        metrics={}
        for label,side in [('ab',0),('ba',1)]:
            rows_=[x for x in items if x['side']==side]
            metrics['queries_'+label]=len(rows_)
            for kind,func in [('rank1',lambda r:r['rank'][j]==1),('rank5',lambda r:r['rank'][j]<=5),('reid_map',lambda r:r['ap'][j])]:
                metrics[label+'_'+kind]=round(float(np.mean([func(x) for x in rows_])),4) if rows_ else None
        for kind in ['rank1','rank5','reid_map']:
            a=[metrics[z+'_'+kind] for z in ('ab','ba') if metrics[z+'_'+kind] is not None]
            metrics[kind]=round(sum(a)/len(a),4) if a else None
        block.append(dict(version=v,part=s,scene=scene,cutoff=cut,method=name,shared=shared,queries=len(items),
                      gallery_ab=galleries[0],gallery_ba=galleries[1],
                      correct1=sum(int(x['rank'][j]==1) for x in items),correct5=sum(int(x['rank'][j]<=5) for x in items),
                      wins=sum(int(x['rank'][j]==1 and x['rank'][0]!=1) for x in items),
                      losses=sum(int(x['rank'][j]!=1 and x['rank'][0]==1) for x in items),
                      changed=sum(int(x['changed'][j]) for x in items),**metrics))
    return block

def bootstrap(ids,a):
    # Cluster the same person across directions, all track fragments and all time windows.
    unique,labels=np.unique(ids,return_inverse=True)
    n=len(unique)
    if not n:return np.zeros((2,a.shape[1]))
    nr=np.bincount(labels,minlength=n)
    totals=np.stack([np.bincount(labels,weights=col,minlength=n) for col in a.T],axis=1)
    r=np.random.default_rng(20261229).integers(n,size=(10000,n))
    weights=np.array([np.bincount(k,minlength=n) for k in r])
    stats=(weights@totals)/(weights@nr)[:,None]
    return np.quantile(stats,[.025,.975],axis=0)
def summarize(items):
    if not items:return [],[]
    k=items[0];info={key:k[key] for key in ('version','scene','cutoff')}
    ids=np.asarray([x['person'] for x in items]);people=np.unique(ids)
    names=list(NAMES)+['C3_mean']
    def append_shuffle(a):
        return np.column_stack((a,a[:,4:9].mean(axis=1)))
    rank=np.stack([x['rank'] for x in items])
    top=append_shuffle((rank==1).astype(float));top5=append_shuffle((rank<=5).astype(float))
    ap=append_shuffle(np.stack([x['ap'] for x in items]))
    changes=append_shuffle(np.stack([x['changed'] for x in items]))
    diff=top-top[:,0:1];ci=bootstrap(ids,diff)
    contrasts=bootstrap(ids,top[:,1:2]-top)
    n=len(items);out=[];comparisons=[]
    for j,name in enumerate(names):
        win=float((top[:,j]*(1-top[:,0])).sum())
        loss=float(((1-top[:,j])*top[:,0]).sum())
        blocks=[sum(float(diff[i,j]) for i,x in enumerate(items) if x['part']==s) for s in TEST]
        without=[np.mean([diff[i,j] for i,x in enumerate(items) if x['part']!=s]) for s in TEST if any(x['part']==s for x in items) and any(x['part']!=s for x in items)]
        idm=float(np.mean([diff[ids==p,j].mean() for p in people]))
        out.append(dict(**info,method=name,queries=n,identities=len(people),correct=float(top[:,j].sum()),
              rank1=float(top[:,j].mean()),rank5=float(top5[:,j].mean()),reid_map=float(ap[:,j].mean()),
              delta=float(diff[:,j].mean()),lower=float(ci[0,j]),upper=float(ci[1,j]),delta_map=float((ap[:,j]-ap[:,0]).mean()),
              delta_per_person=idm,wins=win,losses=loss,changed=float(changes[:,j].sum()),
              both_correct=float(top[:,0].sum()-loss),both_wrong=float(n-top[:,0].sum()-win),
              gain_periods=sum(x>0 for x in blocks),loss_periods=sum(x<0 for x in blocks),
              omit_min=float(min(without)) if without else None,omit_max=float(max(without)) if without else None))
        comparisons.append(dict(**info,method=name,difference=float((top[:,1]-top[:,j]).mean()),
                              lower=float(contrasts[0,j]),upper=float(contrasts[1,j])))
    return out,comparisons
def audit_archive(row,legacy):
    for k in ('queries','queries_ab','queries_ba','shared','gallery_ab','gallery_ba','rank1','rank5','reid_map','correct1','correct5'):
        if legacy[k]=='':assert row[k] is None
        else:assert abs(float(legacy[k])-row[k])<1.e-6,(row['part'],row['scene'],k,legacy[k],row[k])

def main():
    check_lock()
    sealed=read(RESULT/'predictions_sealed.json')
    require(OUT/'frozen.json',sealed['lock']);require(RESULT/'inference_eval.csv',sealed['prediction_list'])
    assert sealed['count']==40 and tuple(sealed['methods'])==NAMES
    arch={(r['version'],r['part'],r['scene'],r['route']):r for p in [B9,ST] for r in rows(p/'search.csv')}
    groups=defaultdict(list);per=[];records=[];verify=0
    predictions=rows(RESULT/'inference_eval.csv')
    assert len(set((r['version'],r['scene'],r['part']) for r in predictions))==40
    for entry in predictions:
        v,s,sc=entry['version'],entry['part'],entry['scene']
        items,shared,gals=evaluate_one(v,s,sc,entry)
        for cut in (.30,.50):
            a=[x for x in items if x['cutoff']==cut]
            tab=split_summary(a,shared[cut],gals,cut,v,sc,s)
            if cut==.30:
                audit_archive(tab[0],arch[v,s,sc,'B8_route' if v=='B8' else 'B9_route']);verify+=1
            per+=tab;groups[v,sc,cut].extend(a)
        print('Verified',verify,v,sc,s,len([x for x in items if x['cutoff']==.3]),flush=True)
    allsum=[];allcmp=[];coverage=[]
    for (v,sc,cut),a in groups.items():
        totals,tests=summarize(a);allsum.extend(totals);allcmp.extend(tests)
        if cut!=.30:continue
        counts=Counter(r['status'] for r in a)
        cov=dict(version=v,scene=sc,queries=len(a),unique_labels=len({x['person'] for x in a}),
                 query_valid=sum(x['qlen']>=24 for x in a),pair_valid=sum(x['bilateral'] for x in a),
                 pair_continuous=sum(x['complete'] for x in a),dev_active=sum(x['primary_status']=='active' for x in a))
        for state in ('active','disabled_scale','winner_missing','missing_any_pair','single_eligible','empty'):cov[state]=counts[state]
        if sum(counts.values())!=len(a):raise ValueError('coverage')
        coverage.append(cov)
        for x in a:
            base=dict(version=v,scene=sc,part=x['part'],case=x['case'],query_cam=PAIRS[sc][x['side']],baseline_diagnostic=x['failure'],
                      status=x['status'],original_gate=x['primary_status'],valid_frames=x['qlen'],pair_valid=x['bilateral'],
                      top1_changed=int(x['changed'][1]),b10_changed=int(x['changed'][-1]),
                      net=int(x['rank'][1]==1)-int(x['rank'][0]==1))
            for j,name in enumerate(NAMES):
                base['rank_'+name]=int(x['rank'][j]);base['ap_'+name]=round(float(x['ap'][j]),8)
            records.append(base)
    assert [next(r['queries'] for r in coverage if r['version']==v and r['scene']==s) for v in ('B8','B9-S') for s in PAIRS]==[110,38,101,32]
    savecsv(RESULT/'summary.csv',allsum);savecsv(RESULT/'paired_controls.csv',allcmp)
    savecsv(RESULT/'by_period.csv',per);savecsv(RESULT/'coverage.csv',coverage)
    savecsv(RESULT/'query_outcomes.csv',records)
    if any(r['top1_changed'] for r in records):savecsv(RESULT/'changed.csv',[r for r in records if r['top1_changed']])
    files=['summary.csv','paired_controls.csv','by_period.csv','coverage.csv','query_outcomes.csv']
    dump(RESULT/'verified.json',dict(at=stamp(),baseline_rows_checked=verify,scoring_code=sha(Path(__file__)),
          prediction_seal=sha(RESULT/'predictions_sealed.json'),queries=len(records),
          aggregation='All queries micro. Directional macro per window in by_period.csv. Paired identity bootstrap, two views grouped.',
          sha={p:sha(RESULT/p) for p in files}))
    print('EVALUATION COMPLETE',verify,len(records))
if __name__=='__main__':main()
