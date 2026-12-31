"""A guarded alternative to wholesale reassociation. Compare original IDs on validation."""
from extend101 import *
from pick_follow101 import measurement,validate,combine,metrics
import argparse
def choose():
    rows,agg,dets,_=validate()
    source=sha(D/'code/extend101.py')+sha(TMODEL)+sha(D/'code/pick_follow101.py')
    for s,sc,cs in clips('valid'):
        for c in cs:
            cache=TROOT/f'val/extra_{s}_{c}.json'
            key=source+sha(tracks_path(s,c))+sha(detpath(s,c))
            if cache.exists() and load(cache)['sig']==key:
                rows.extend(load(cache)['rows']);continue
            ids=sample(s,c);items=load(tracks_path(s,c))['tracklets'];a=getdet(s,c);p=votes(s,c)
            probe=gather(a,p,items,ids)
            temp=[]
            for name in choices():
                tracks_=anchored(a,p,items,ids,probe,name)
                path=TROOT/f'val/anchor_{name}_{s}_{c}.json'
                save(path,dict(tracklets=tracks_))
                value=measurement(s,c,'anchor_'+name,path)
                temp.append(value);print(c,metrics(value),flush=True)
            rows.extend(temp);save(cache,dict(sig=key,rows=temp))
    base=agg[0];valid=[]
    for k in choices():
        r=combine(rows,'anchor_'+k,'overall')
        r['admissible']=bool(r['idf1']>=base['idf1']-.002 and r['mota']>=base['mota']-.008 and r['rate']<=base['rate']*1.32 and r['recall']>=base['recall']-.023)
        r['criterion']=round(.55*r['idf1']+.20*r['mota']+.1*r['recall']+.15*r['complete']-.011*r['rate']/max(base['rate'],.001),8)
        agg.append(r);valid.append(r)
        print('EXT',metrics(r),r['admissible'],r['criterion'],flush=True)
    choice=max([r for r in valid if r['admissible']] or valid,key=lambda r:r['criterion'])
    return rows,agg,dets,choice
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--lock',action='store_true');opts=pa.parse_args()
    rows,summary,dets,choice=choose()
    print('EXTRA',choice,flush=True)
    if not opts.lock:return
    if TCFG.is_file() or TSEAL.is_file() or (R/'seal.json').exists():raise RuntimeError('Cannot change a sealed policy')
    files={}
    for name,data in [('temporal_validation',rows),('temporal_choice',summary),('temporal_ap',dets)]:
        path=R/(name+'.csv');emit(path,data);files[path.name]=sha(path)
    name=choice['method'].removeprefix('anchor_')
    save(TCFG,dict(created=now(),secondary=True,scope='Separate tracking comparison. Only extend ends of B8 using actual detections. No effect on benchmark retrieval.',
        name=name,config=choices()[name],validation=choice,selection='8 unconstrained experiments on original validation were unsuccessful. Compare six frozen-ID alternatives on same validation. Report only the selected extension and its costs on all held-out cameras. The 0.35 cutoff for detector metrics in this branch uses estimated reliability, not raw YOLO scores.',
        model=sha(TMODEL),tables=files,code={s:sha(D/f'code/{s}.py') for s in ['pick_extend101','pick_follow101','extend101','temporal101','learn_temporal101','follow101','seal_follow101','score_follow101']}))
if __name__=='__main__':main()
