"""Build count-preserving cohort tables. Never average per-camera IDF1 across clips."""
import csv
from b9_dashboard import ROOT,N,S,B,rows,load,b7
from decimal import Decimal,ROUND_HALF_UP
KNOWN=['test','fresh','hold','transfer'];EXT=['early','gap','late'];LAST=['dawn','noon','end']
def pct(x):
    return str((Decimal(str(x))*100).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))+'%'
def export():
    m=rows(N/'summary.csv');t=rows(S/'summary.csv')
    assert len(m)==16 and len(t)==24
    listdata=[]
    for tag,windows,versions in [('original',['test'],['B8','B9','B9-S']),('known',KNOWN,['B8','B9','B9-S']),('blind_b9',EXT,['B8','B9','B9-S']),
                ('seven',KNOWN+EXT,['B8','B9','B9-S']),('blind_stable',LAST,['B8','B9-S']),('all_stable',KNOWN+EXT+LAST,['B8','B9-S'])]:
        for version in versions:
            subset=[r for r in (m if version=='B9' else t) if r['version']==version and r['part'] in windows]
            assert len(subset)==len(windows)
            a=dict(cohort=tag,version=version)
            for k in ('frames','GT','FP','FN','IDSW','FM','windows','clean','measured','missed','changed','filled','tracks'):
                a[k]=sum(r[k] for r in subset)
            a['rate_per_1000']=round(1000*a['IDSW']/(a['GT']-a['FN']),6)
            a['clean_ratio']=round(a['clean']/a['windows'],8)
            a['measured_ratio']=round(a['measured']/a['windows'],8)
            listdata.append(a)
    with (N/'cohorts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(listdata[0]));w.writeheader();w.writerows(listdata)
    def find(s,v):return next(x for x in t if x['part']==s and x['version']==v)
    labels=['原测试','后续时段','短片','交换时段','新增 A','新增 B','新增 C','留出 1','留出 2','留出 3']
    results=[]
    for k,name in zip(KNOWN+EXT+LAST,labels):
        a=find(k,'B8');b=find(k,'B9-S')
        r=[name,str(a['frames'])]
        for field in ['IDF1','MOTA','IDSW','FM','FN','FP','clean']:
            def show(v):return pct(v) if field in ('IDF1','MOTA') else str(v)
            r.append(show(a[field])+' → '+show(b[field]))
        r.append(str(a['windows']))
        results.append('| '+' | '.join(r)+' |')
    print('\n'.join(results))
    print('earlier',b7()[0])
if __name__=='__main__':export()
