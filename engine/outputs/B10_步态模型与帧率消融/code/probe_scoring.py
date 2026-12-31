"""Make predictions on frozen candidates first. Then evaluate annotation sensitivity without reranking again."""
from probe_features import *
from infer10 import past,gallery
from rank10 import distances,eligible,range_stats,scales,rerank
from src.evaluation.scout_gt import compute_iou_xyxy
from collections import Counter
def support(tr,gt,frames,person):
    if person is None:return 0.
    hits=0;n=0
    for item in tr.observations:
        if item.source_frame not in frames:continue
        n+=1;ov=0.;ref=None
        for a in gt.get(item.frame_idx,[]):
            iou=compute_iou_xyxy(item.bbox_xyxy,a['bbox_xyxy'])
            if iou>ov:ref=a['gt_id'];ov=iou
        hits+=int(ov>=.5 and ref==person)
    assert n==len(frames)
    return hits/n
def get_inputs():
    banks={};refs={}
    for s in STAGES:
        grp,bk,score=gallery('plaza',s,'B8')
        names=[[x.tracklet_key for x in ts] for ts in bk.e.tracks]
        banks[s]=(grp,bk,score,names)
        for cam in PAIRS['plaza']:
            for retry,key,fr,_ in masks(s,cam):refs[s,cam,key]=(retry,set(map(int,fr)))
    return banks,refs
def matrices(code,banks,refs):
    path=SBOX/('study_'+code+'.npz')
    rec=next(r for r in rows(EVID/'feature_checks.csv') if r['model']==code)
    require(path,rec['sha256'])
    with np.load(path,allow_pickle=False) as a:
        assert tuple(a['conditions'])==CONDITIONS
        vect={(s,int(cam),key):v for (s,cam,alt,key),v in zip(a['entries'],a['features'])}
    assert set(vect)==set(refs)
    scoredata={};ranges=[[] for _ in CONDITIONS]
    for s,(_,_,b,names) in banks.items():
        g=np.full((len(CONDITIONS),*b.shape),np.nan)
        flags=[];idx=[];emb=[]
        for ts,c in zip(names,PAIRS['plaza']):
            flags.append(np.array([0 if (s,c,k) not in refs else 1+refs[s,c,k][0] for k in ts],int))
            idx.append(np.flatnonzero(flags[-1]))
            emb.append([vect[s,c,ts[i]] for i in idx[-1]])
        if all(len(a) for a in idx):
            a1,a2=map(np.asarray,emb)
            for j in range(len(g)):g[j][np.ix_(*idx)]=distances(a1[:,j],a2[:,j])
        m0=(flags[0][:,None]==1)&(flags[1][None,:]==1)
        m1=(flags[0][:,None]>0)&(flags[1][None,:]>0)
        assert np.isfinite(g[:,m1]).all()
        if s in ('dev','fit'):
            for j in range(len(g)):
                ranges[j].extend(range_stats(b,g[j],m0)+range_stats(b.T,g[j].T,m0.T))
        else:scoredata[s]=(g,m0,m1)
    norm=[scales(rr) for rr in ranges]
    assert all(r['enabled'] and r['n_base']==12 for r in norm)
    return scoredata,norm
def predict_one(b,g,valid,norm):
    order=np.argsort(-b,kind='stable')
    pos=eligible(order,valid);allvalid=np.flatnonzero(valid)
    res=[]
    for t,n in zip(g,norm):
        fused=rerank(b,t,valid,n['sb'],n['sg'])
        assert (fused[5:]==order[5:]).all() and set(fused[:5])==set(order[:5])
        assert np.array_equal(fused[~valid[order]],order[~valid[order]])
        stand=allvalid[np.argsort(-t[allvalid],kind='stable')]
        pure=order.copy()
        if len(pos):pure[pos]=order[pos][np.argsort(-t[order[pos]],kind='stable')]
        res.append((fused,stand,pure))
    return order,pos,order[valid[order]],res
def seal(banks,refs):
    results={};cal=[]
    for code in ORDER:
        signals,norm=matrices(code,banks,refs)
        cal.extend(dict(model=code,condition=t,**n) for t,n in zip(CONDITIONS,norm))
        for s,(g,m0,m1) in signals.items():
            b=banks[s][2]
            for side,(a,z) in enumerate([(b,g),(b.T,g.transpose(0,2,1))]):
                for phase,mask in [('first',m0),('retry',m1)]:
                    valid=mask.T if side else mask
                    for i in range(len(a)):results[code,s,side,phase,i]=predict_one(a[i],z[:,i],valid[i],norm)
        print('predicted',code,flush=True)
    savecsv(EVID/'calibrations.csv',cal)
    h=hashlib.sha256()
    for key,(o,pos,k,ranked) in results.items():
        h.update(str(key).encode());h.update(o.tobytes())
        for rr in ranked:
            for r in rr:h.update(r.tobytes())
    dump(EVID/'predictions.json',dict(timestamp=stamp(),settings=sha(ADIR/'design.json'),features=sha(EVID/'feature_checks.csv'),code=sha(Path(__file__)),sha256=h.hexdigest(),n=len(results)))
    return results
def metrics(y,order):
    hit=y[order]
    if not hit.any():return 0,None
    rank=int(np.argmax(hit)+1)
    return rank,round(float((hit.cumsum()*hit/np.arange(1,len(hit)+1)).sum()/hit.sum()),8)
def evaluate(banks,refs,results):
    gold={r['case']:r for r in rows(RESULT/'query_outcomes.csv') if r['scene']=='plaza' and r['version']=='B8'}
    prior=ADIR.parent/'B10_归因与数据核查/evidence/second_window_outcomes.csv'
    retryref={r['case']:r for r in rows(prior)} if prior.exists() else None
    out=[];grouped=defaultdict(list)
    for s in TEST:
        group,bk,b,names=banks[s]
        gt={f'cam_{c}':past.gt(c,past.st.sids(c,s)) for c in PAIRS['plaza']}
        for cutoff in (.30,.50):
            mp=past.map_tracklets_to_gt(group,gt,iou_thresh=.5,min_match_ratio=cutoff)
            common=({mp[k] for k in names[0]}&{mp[k] for k in names[1]})-{None}
            support_by_key={};lens={}
            for side,c in enumerate(PAIRS['plaza']):
                for i,k in enumerate(names[side]):
                    if (s,c,k) in refs:
                        _,f=refs[s,c,k]
                        support_by_key[k]=support(bk.e.tracks[side][i],gt[f'cam_{c}'],f,mp[k])
                        lens[k]=len(f)
            for side,c in enumerate(PAIRS['plaza']):
                for i,k in enumerate(names[side]):
                    pid=mp[k]
                    if pid not in common:continue
                    case=hashlib.sha256(f'B8/{s}/plaza/{side}/{i}/B10'.encode()).hexdigest()[:12]
                    other=names[1-side];y=np.array([mp[t]==pid for t in other],bool)
                    for phase in ('first','retry'):
                        order,pos,valid,active=results[ORDER[0],s,side,phase,i]
                        rank0,ap0=metrics(y,order);rv,av=metrics(y,valid)
                        assert rank0>0
                        if cutoff==.3:
                            assert rank0==int(gold[case]['rank_C0']) and abs(ap0-float(gold[case]['ap_C0']))<1.e-6
                        valid_targets=[other[j] for j in valid if y[j]]
                        comparable=int(bool(valid_targets) and not y[valid].all())
                        trusted=int(bool(valid_targets) and support_by_key[k]>=.8 and max(support_by_key[t] for t in valid_targets)>=.8)
                        complete=int(bool(valid_targets) and lens[k]==30 and max(lens[t] for t in valid_targets)==30)
                        eligible_wrong=int(rank0>1 and len(pos)>0 and y[order[pos]].any())
                        sample=dict(case=case,part=s,cam=c,cutoff=cutoff,phase=phase,rank0=rank0,ap0=ap0,active=int(len(pos)>0),
                            exchange=eligible_wrong,n_gallery=len(valid),competitive=comparable,aligned80=trusted,complete=complete,
                            same_gallery_base=rv,ap_gallery_base=av)
                        for code in ORDER:
                            order2,pos2,valid2,conditions=results[code,s,side,phase,i]
                            assert np.array_equal(valid,valid2) and np.array_equal(order,order2)
                            for label,(fused,stand,pure) in zip(CONDITIONS,conditions):
                                rank,ap=metrics(y,fused);rr,aa=metrics(y,stand)
                                assert bool(rr)==bool(rv) and (rank0<=5)==(rank<=5)
                                if label=='full' and code=='deep_g3' and cutoff==.3:
                                    if phase=='first':assert rank==int(gold[case]['rank_E1'])
                                    elif retryref:assert rank==int(retryref[case]['devfit'])
                                rec=dict(**sample,model=code,condition=label,rank=rank,ap=ap,change=int(order[0]!=fused[0]),
                                         standalone=rr,ap_standalone=aa,only5=int(np.argmax(y[pure])+1))
                                out.append(rec);grouped[cutoff,phase,code,label].append((pid,rec))
    savecsv(EVID/'outcomes.csv',out)
    totals=[];quality=[];bytime=[]
    for (cutoff,phase,code,label),data in grouped.items():
        q=[r for _,r in data];n=len(q)
        assert n==(110 if cutoff==.3 else 77)
        w=[r for r in q if r['rank0']!=1 and r['rank']==1];l=[r for r in q if r['rank0']==1 and r['rank']!=1]
        gain=lambda row:int(row['rank']==1)-int(row['rank0']==1)
        periods={s:sum(gain(r) for r in q if r['part']==s) for s in TEST}
        people={p:np.mean([gain(r) for t,r in data if t==p]) for p in {t for t,r in data}}
        meta=dict(cutoff=cutoff,phase=phase,model=code,condition=label)
        total=dict(**meta,n=n,base=sum(r['rank0']==1 for r in q),correct=sum(r['rank']==1 for r in q),
              wins=len(w),losses=len(l),changes=sum(r['change'] for r in q),
              rank5=sum(r['rank']<=5 for r in q),mAP=round(float(np.mean([r['ap'] for r in q])),7),
              base_mAP=round(float(np.mean([r['ap0'] for r in q])),7),
              active=sum(r['active'] for r in q),opportunities=sum(r['exchange'] for r in q),only5=sum(r['only5']==1 for r in q),
              positive_periods=sum(v>0 for v in periods.values()),negative_periods=sum(v<0 for v in periods.values()),
              min_period_leaveout=sum(periods.values())-max(periods.values()),max_period_leaveout=sum(periods.values())-min(periods.values()),
              people=len(people),macro_id_gain=round(float(np.mean(list(people.values()))),7))
        totals.append(total)
        if label=='full':
            for s,delta in periods.items():
                bytime.append(dict(**meta,part=s,n=sum(r['part']==s for r in q),delta=delta))
        for cnd,rule in [('available',lambda r:r['standalone']>0),('competitive',lambda r:r['competitive']),
                 ('aligned80',lambda r:r['competitive'] and r['aligned80']),('remaining',lambda r:r['competitive'] and not r['aligned80']),
                 ('full30',lambda r:r['competitive'] and r['complete']),('incomplete',lambda r:r['competitive'] and not r['complete'])]:
            a=[r for r in q if rule(r)]
            if not a:continue
            quality.append(dict(**meta,subset=cnd,n=len(a),baseline=sum(r['same_gallery_base']==1 for r in a),
                gait=sum(r['standalone']==1 for r in a),base_ap=round(float(np.mean([r['ap_gallery_base'] for r in a])),7),
                gait_ap=round(float(np.mean([r['ap_standalone'] for r in a])),7),mean_gallery=round(float(np.mean([r['n_gallery'] for r in a])),3)))
    savecsv(EVID/'end_to_end.csv',totals);savecsv(EVID/'standalone.csv',quality);savecsv(EVID/'by_period.csv',bytime)
    print('PASS',len(out),len(totals),'reproduced all original B10 ranks, existing retry checked:',bool(retryref))
def run():
    validate_release()
    banks,refs=get_inputs()
    predictions=seal(banks,refs)
    evaluate(banks,refs,predictions)
if __name__=='__main__':run()
