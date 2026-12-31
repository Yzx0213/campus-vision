"""All analysis below reads anonymous score tables only. No inference or tuning."""
from pathlib import Path
import csv, json, numpy as np
from collections import defaultdict
D=Path(__file__).resolve().parents[1]/'evidence'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as t:return list(csv.DictReader(t))
def write(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as t:
        w=csv.DictWriter(t,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def collect(name):return read(D/(name+'.csv'))+read(D/'swin'/(name+'.csv'))
def pick(t,**kw):return [r for r in t if all(r[k]==v for k,v in kw.items())]
def one(t,**kw):
    a=pick(t,**kw);assert len(a)==1
    return a[0]
def mean(x):return round(float(np.mean(x)),7)
def main():
    all_cases=collect('outcomes')
    models=list(dict.fromkeys(r['model'] for r in all_cases))
    assert len(models)==5
    raw=pick(all_cases,phase='retry',cutoff='0.3')
    full=pick(raw,condition='full')
    ref=pick(full,model='deep_g3',competitive='1')
    cases=[r['case'] for r in ref]
    assert len(set(cases))==len(cases)==73
    parts=[r['part'] for r in ref]
    periods=sorted(set(parts))
    base=np.array([r['same_gallery_base']=='1' for r in ref],float)
    matrix=defaultdict(dict)
    paired={}
    for r in raw:
        if r['competitive']=='1':
            matrix[r['model'],r['condition']][r['case']]=int(r['standalone']=='1')
    assert all(set(z)==set(cases) for z in matrix.values())
    for k,v in matrix.items():paired[k]=np.array([v[c] for c in cases],float)
    for m in models:
        paired[m,'shuffles_mean']=np.mean([paired[m,'shuffle'+str(k)] for k in range(5)],axis=0)
        paired[m,'stride_mean']=(paired[m,'stride0']+paired[m,'stride1'])/2
    origin=paired['deep_g3','full'];diffs=[];by_period=[]
    rng=np.random.default_rng(20261229)
    idx=rng.integers(len(periods),size=(20000,len(periods)))
    counts=np.array([parts.count(s) for s in periods])
    def comparison(m,an,bn,a,b):
        val=a-b
        gains=np.array([val[np.array(parts)==s].sum() for s in periods])
        boot=gains[idx].sum(axis=1)/counts[idx].sum(axis=1)
        low,high=np.percentile(boot,[2.5,97.5])
        res=dict(model=m,left=an,right=bn,n=len(a),left_correct=round(float(a.sum()),4),right_correct=round(float(b.sum()),4),
            delta_pp=round(float(val.mean())*100,3),lower_pp=round(float(low)*100,3),upper_pp=round(float(high)*100,3),
            positive_blocks=int((gains>1e-8).sum()),negative_blocks=int((gains< -1e-8).sum()),blocks=len(gains),
            net_min_omit_one=round(float(val.sum()-max(gains)),3),net_max_omit_one=round(float(val.sum()-min(gains)),3))
        diffs.append(res)
        for p,n,net in zip(periods,counts,gains):by_period.append(dict(model=m,left=an,right=bn,part=p,n=n,net=round(float(net),3)))
    for m in models:
        std=paired[m,'full']
        for control in ('shuffles_mean','still','stride_mean','middle','duplicate','coarse'):
            comparison(m,'full',control,std,paired[m,control])
        comparison(m,'stride_mean','middle',paired[m,'stride_mean'],paired[m,'middle'])
        comparison(m,'full','same_gallery_B8',std,base)
        if m!='deep_g3':comparison(m,'deep_g3_full','full',origin,std)
    write('paired_uncertainty',diffs);write('paired_by_time',by_period)
    summary=[];strata=[];block_checks=[];totals=collect('end_to_end')
    singles=collect('standalone')
    winners={r['case'] for r in pick(full,model='deep_g3') if int(r['rank0'])>1 and r['rank']=='1'}
    for m in models:
        chosen=pick(full,model=m)
        am=pick(chosen,competitive='1')
        matches={r['case'] for r in chosen if int(r['rank0'])>1 and r['rank']=='1'}
        t=one(totals,phase='retry',cutoff='0.3',model=m,condition='full')
        first=one(totals,phase='first',cutoff='0.3',model=m,condition='full')
        tighter=one(totals,phase='retry',cutoff='0.5',model=m,condition='full')
        standalone=one(singles,phase='retry',cutoff='0.3',model=m,subset='competitive',condition='full')
        subgroup=lambda name:one(singles,phase='retry',cutoff='0.3',model=m,subset=name,condition='full')['gait']
        binary=lambda label:round(float(paired[m,label].sum()),3)
        summary.append(dict(model=m,original_110=first['correct'],retry_110=t['correct'],tight_77=tighter['correct'],same_wins=int(winners==matches),
            gains=t['wins'],losses=t['losses'],rank5=t['rank5'],mAP=t['mAP'],positive_periods=t['positive_periods'],only5=t['only5'],
            standalone_73=standalone['gait'],standalone_mAP=standalone['gait_ap'],aligned_44=subgroup('aligned80'),remaining_29=subgroup('remaining'),
            standalone_shuffled=binary('shuffles_mean'),static=binary('still'),stride=binary('stride_mean'),middle=binary('middle'),duplicated=binary('duplicate'),coarse=binary('coarse'),
            outside_opportunity_wins=sum(r['rank0']!='1' and r['rank']=='1' and r['exchange']=='0' for r in chosen),
            standalone_wins_vs_base=sum(r['same_gallery_base']!='1' and r['standalone']=='1' for r in am),
            standalone_losses_vs_base=sum(r['same_gallery_base']=='1' and r['standalone']!='1' for r in am)))
        for what in ('standalone','same_gallery_base'):
            mixed=[];p=[];q=[];w=[]
            for s,c in sorted({(a['part'],a['cam']) for a in am}):
                a=pick(am,part=s,cam=c);ok=pick(a,aligned80='1');bad=pick(a,aligned80='0')
                if not ok or not bad:continue
                assert len({r['n_gallery'] for r in a})==1
                z1=sum(r[what]=='1' for r in ok);z0=sum(r[what]=='1' for r in bad)
                mixed.append(dict(model=m,metric=what,part=s,cam=c,n=len(a),gallery=a[0]['n_gallery'],good_n=len(ok),rest_n=len(bad),good_correct=z1,rest_correct=z0))
                p.append(z1/len(ok));q.append(z0/len(bad));w.append(len(a))
            strata.extend(mixed)
            block_checks.append(dict(model=m,metric=what,groups=len(mixed),n=sum(w),weighted_aligned=round(float(np.average(p,weights=w)),5),
                weighted_rest=round(float(np.average(q,weights=w)),5),positive=sum(x>y for x,y in zip(p,q)),negative=sum(x<y for x,y in zip(p,q))))
    write('overview',summary);write('quality_within_groups',strata);write('quality_standardized',block_checks)
    items=[]
    for label in ('full','stride0','stride1','middle'):
        a=[r for r in read(D/'sampling.csv') if r['part'] not in ('dev','fit') and r['condition']==label]
        assert len(a)==135
        items.append(dict(method=label,n=len(a),**{k:mean([float(r[k]) for r in a]) for k in ('frames','span_frames','effective_hz')}))
    write('sampling_summary',items)
    print('PASS',len(all_cases),'paired rows incl. re-scoring, not distinct queries',len(summary),'official checkpoints')
if __name__=='__main__':main()
