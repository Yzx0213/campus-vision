"""Post-score diagnostics only. Compare incumbent with best true eligible rival at fixed weights."""
from infer10 import *
def explain():
    verify=read(RESULT/'verified.json')
    for name,digest in verify['sha'].items():require(RESULT/name,digest)
    records={r['case']:r for r in rows(RESULT/'query_outcomes.csv')}
    cfg=read(OUT/'pooled_scales.json')
    tables=[];totals=[]
    for v in ['B8','B9-S']:
        for scene in PAIRS:
            matters=[];rank_swaps=0;count_eligible=0;wiggles=[];varied=0
            for s in TEST:
                dat=data(scene,s,v)
                group,bk,_=gallery(scene,s,v)
                ev=past.evaluation_data(group,bk,s)
                scale=cfg[scene]['ordered']
                with np.load(rank_path(v,s,scene),allow_pickle=False) as stored:
                    for side,(b,g,ok,st) in enumerate(pairs(dat)):
                        qo,truth=ev[1][side]
                        for i,y in zip(qo,truth):
                            case=hashlib.sha256(f'{v}/{s}/{scene}/{side}/{i}/B10'.encode()).hexdigest()[:12]
                            row=records[case]
                            if row['status']!='active':continue
                            count_eligible+=1
                            orders,state=predict_row(b[i],g[:,i],ok[i],st[i],cfg[scene])
                            if not np.array_equal(orders,stored['orders'+str(side)][i,:len(METHODS)]):raise ValueError('prediction drift')
                            o=orders[0];first=o[0]
                            rank_swaps+=int(not np.array_equal(o,orders[1]))
                            ids=o[eligible(o,ok[i])]
                            assert len(ids)>=2
                            actual=g[0,i,ids];shuffle=g[2:7,i,ids]
                            change=float(np.max(np.abs(actual[None,:]-shuffle)))
                            wiggles.append(change)
                            varied+=int(change>1.e-6)
                            if row['baseline_diagnostic']!='exchange_possible':continue
                            pos=ids[y[ids]]
                            assert len(pos) and not y[first]
                            delta=(b[i,pos]-b[i,first])/scale['sb']
                            z=np.clip((g[0,i]-np.median(actual))/scale['sg'],-2.,2.)
                            difference=z[pos]-z[first]
                            fused=delta+.30*difference
                            alt=np.argmax(fused)
                            r=dict(version=v,scene=scene,part=s,case=case,camera=PAIRS[scene][side],
                               original_rank=row['rank_C0'],fused_rank=row['rank_E1'],gait_only_rank=row['rank_E2'],
                               eligible_top5=len(ids),truth_candidates=len(pos),base_difference=round(float(delta[alt]),7),
                               gait_difference=round(float(difference[alt]),7),weighted_difference=round(float(fused[alt]),7),
                               max_raw_gait_advantage=round(float(g[0,i,pos].max()-g[0,i,first]),7),
                               any_gait_support=int((difference>0).any()))
                            tables.append(r);matters.append(r)
            totals.append(dict(version=v,scene=scene,active=count_eligible,changed_any_position=rank_swaps,
                non_identical_shuffles=varied,median_max_distance_change=float(np.median(wiggles)) if wiggles else None,
                exchange_possible=len(matters),gait_supports_true=sum(x['any_gait_support'] for x in matters)))
    assert len(tables)==sum(r['baseline_diagnostic']=='exchange_possible' for r in records.values())
    savecsv(RESULT/'diagnostic_margins.csv',tables)
    savecsv(RESULT/'diagnostic_summary.csv',totals)
    dump(RESULT/'diagnosis.json',dict(at=stamp(),kind='post hoc description only; no changes to score or predictions',
         verified=sha(RESULT/'verified.json'),source=sha(Path(__file__)),sha={n:sha(RESULT/n) for n in ['diagnostic_margins.csv','diagnostic_summary.csv']}))
    for row in totals:print(row,flush=True)
if __name__=='__main__':explain()
