"""Collect verifiable, de-identified figures. Accept only complete tables in production."""
from common101 import *
import argparse
from collections import Counter
def value(s):
    if s=='':return None
    if s in ('True','False'):return s=='True'
    try:return int(s)
    except ValueError:
        try:return float(s)
        except ValueError:return s
def records(path):
    return [{k:value(v) for k,v in x.items()} for x in table(path)]
def prior():
    source=PRE/'experiments/b7/test_summary.csv';older=B9/'stable/summary.csv'
    test=[x for x in records(source) if x['scene']=='all' and x['split']=='test']
    assert len(test)==3
    mot=[x for x in records(older) if x['part']=='test']
    assert len(mot)==2
    history=[]
    for version in ['B8','B9-S']:
        rows=[x for x in records(older) if x['part'] in HIST and x['version']==version]
        assert len(rows)==len(HIST)
        history.append(dict(method=version,**{k:sum(x[k] for x in rows) for k in ['frames','IDSW','FM','FN','FP','GT','windows','clean']}))
    assert history[0]['IDSW']==1123 and history[1]['IDSW']==1027 and history[0]['frames']==25480
    checkpoints=D.parent/'B10_步态模型与帧率消融/evidence/overview.csv'
    models=records(checkpoints)
    assert len(models)==5 and all(q['original_110']==73 and q['retry_110']==75 for q in models)
    result=dict(detection=test,mot=mot,replay=history,models=models,
        files={f.name:sha(f) for f in [source,older,checkpoints]},source='v1.1.11 B7 test, B9-S summary and the earlier controlled gait comparison on the historical plaza queries.')
    save(R/'legacy.json',result);return result
def load_bundle(trial=False):
    result={'historical':prior(),'trial':trial,'split':load(SPLIT)}
    for part in (['history','dev','valid'] if trial else ['new','history','dev','valid','supp']):
        store=(W/'trial' if trial else R)/part
        sub={}
        for key in ['summary','paired','coverage','gates','by_period','input','gait_only','alignment','support','failure',
                    'continuity','detection_mot','pipeline','per_camera','person_blocks','continuity_by_camera']:
            fn=store/(key+'.csv')
            if not fn.exists():
                if trial:continue
                if key in ('continuity','detection_mot','pipeline','per_camera','person_blocks','continuity_by_camera') and part!='new':continue
                if key in ('failure','alignment','support','gait_only'):continue
                raise ValueError('missing results '+str(fn))
            sub[key]=records(fn)
        result[part]=sub
    cfg=load(W/'trial.json' if trial else D/'design/frozen.json')
    result.update(choices=cfg['selection'],policy=cfg['fixed_weight'])
    if not trial:
        seal=load(R/'seal.json');must(D/'design/frozen.json',seal['policy'])
        result['clock']=[{k:v for k,v in r.items() if k in ('scene','clip','rows','adaptive_clock')} for r in seal['banks']]
        result['freeze']=cfg['created'];result['sealed']=seal['completed']
        result['scales']=records(R/'scales.csv')
        result['cost']=load(R/'cost.json')
    return result
def cost():
    raw=load(W/'extract_status.json')
    rows=[];extra=[]
    for s,scene,cams in clips('allnew'):
        for c in cams:
            a=load(CACHE/f'receipts/{s}_{c}.json')
            row=dict(clip=s,scene=scene,cam=c,frames=a['n'],tracks=a['tracks'],described=a['described'],raw_boxes=a['detections'],
                     det_s=a['det_s'],track_s=a['track_s'],osnet_s=a['appearance_s'])
            for size in (320,512):
                with np.load(CACHE/f'mask{size}/{s}_{c}.npz',allow_pickle=False) as f:r=json.loads(str(f['metadata']))
                row[f'seg{size}_s']=r['seconds'];row[f'passed{size}']=r['unique'];row[f'crops{size}']=r['crops']
            with np.load(CACHE/f'partial_gait/{s}_{c}.npz',allow_pickle=False) as f:
                r=json.loads(str(f['metadata']))
                row.update(extra_seg_s=r['seconds'],short_tried=r['tried'],short_passed=r['picked'],under24=int(((f['frames']>=0).sum(1)<24).sum()))
            rows.append(row)
    emit(R/'inference.csv',rows)
    result=dict(raw_bytes=raw['bytes'],extracted=raw['selected'],extraction_s=raw['seconds'],scan_bytes=raw['scanned'])
    for name in ('boot','new'):
        block=[x for x in rows if (x['clip']=='boot')==(name=='boot')]
        result[name]={k:round(sum(x[k] for x in block),3) for k in list(rows[0])[3:]}
    if (W/'demo_boot/result/summary.json').exists():
        meta=load(W/'demo_boot/result/summary.json')
        result['movie']={k:meta[k] for k in ('frames','seconds','sample_rate','track_counts','eligible','paired_candidates','status','seconds_by_step')}
    save(R/'cost.json',result)
def main():
    p=argparse.ArgumentParser();p.add_argument('--trial',action='store_true');p.add_argument('--prior-only',action='store_true')
    args=p.parse_args()
    if args.prior_only:prior();return
    if not args.trial:cost()
    obj=load_bundle(args.trial)
    output=W/('trial_aggregate.json' if args.trial else 'aggregate.json')
    save(output,obj);print(output.name,output.stat().st_size,flush=True)
if __name__=='__main__':main()
