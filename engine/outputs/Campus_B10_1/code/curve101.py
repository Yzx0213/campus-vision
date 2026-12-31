"""Reproduce the historical confidence-curve definition and report two height policies.
Uses the same greedy matching and all-point precision envelope as the project evaluator.
This is a separate evaluation. Nothing here changes the sealed tracks or scores.
"""
from common101 import *
from src.tracking.offline_refine import iou
from src.evaluation.scout_gt import load_scout_mot_gt,load_scout_mot_gt_with_ignore
from src.evaluation.det_metrics import evaluate_detection_map
from collections import defaultdict
CURVE=CACHE/'full_curve'
def exact(a,g,ig,n,op=.05):
    a=np.asarray(a,float).reshape(-1,6)
    assert not len(a) or (a[:,0].min()>=0 and a[:,0].max()<n and (np.diff(a[:,0])>=0).all())
    f=np.searchsorted(a[:,0],range(n+1))
    order=np.argsort(-a[:,5],kind='stable')
    distract=np.zeros(len(a))
    pairs=[];total=0
    for i in range(n):
        k,j=f[i:i+2]
        b=a[k:j,1:5]
        gt=[v['bbox_xyxy'] for v in g.get(i,[])]
        if j!=k:
            if gt:
                ov=iou(b,gt)
                q,t=np.where(ov>=.5)
                if len(q):pairs.append(np.c_[q+k,t+total,ov[q,t]])
            if ig and ig.get(i):distract[k:j]=iou(b,[v['bbox_xyxy'] for v in ig[i]]).max(1)
        total+=len(gt)
    assert total==sum(map(len,g.values()))
    pairs=np.vstack(pairs) if pairs else np.empty((0,3))
    ids=pairs[:,0].astype(int);gtids=pairs[:,1].astype(int);vals=pairs[:,2]
    idx=np.lexsort((gtids,-vals,ids,-a[ids,5]))
    ordered=[(int(ids[j]),int(gtids[j]),float(vals[j])) for j in idx]
    metrics=[];result=dict(gt=total,det=len(a))
    for level in range(10):
        cut=round(.50+level*.05,2)
        assigned=np.zeros(total,bool);matched=np.zeros(len(a),bool)
        for u,v,h in ordered:
            if h>=cut and not matched[u] and not assigned[v]:matched[u]=True;assigned[v]=True
        keep=matched|(distract<cut)
        correct=matched[order[keep[order]]].astype(float)
        tp=correct.cumsum()
        recall=tp/max(total,1)
        precision=tp/np.arange(1,len(correct)+1)
        mrec=np.r_[0.,recall,1.]
        mpre=np.maximum.accumulate(np.r_[1.,precision,0.][::-1])[::-1]
        change=np.flatnonzero(mrec[1:]!=mrec[:-1])
        ap=float(np.sum((mrec[change+1]-mrec[change])*mpre[change+1]))
        metrics.append(round(ap,5))
        if not level:
            op_kept=keep&(a[:,5]>=op)
            tp=int((op_kept&matched).sum());fp=int(op_kept.sum())-tp
            result.update(tp=tp,fp=fp,fn=total-tp,ignored=int((~keep).sum()))
    result.update(AP50=round(metrics[0],4),AP50_95=round(float(np.mean(metrics)),4))
    return result
def check_against_source():
    rng=np.random.default_rng(538);n=16
    for test in range(8):
        gt=defaultdict(list);ig=defaultdict(list);preds=defaultdict(list);a=[]
        for i in range(n):
            for _ in range(3):
                box=np.r_[rng.normal(80,12,2),rng.normal(180,12,2)]
                if test>0:(gt if rng.random()>.35 else ig)[i].append(dict(bbox_xyxy=box.tolist()))
                for _ in range(5):
                    v=tuple(box+rng.normal(0.,8.,4));score=rng.choice([.02,.05,.05,.40,.60])
                    preds[i].append((v,score));a.append((i,*v,score))
        for keep in (None,ig):
            old=evaluate_detection_map(preds,gt,op_conf_thresh=.05,ignore_by_frame=keep)
            new=exact(a,gt,keep,n)
            for k,v in [('AP50','mAP@0.5'),('AP50_95','mAP@0.5:0.95'),('tp','tp@0.5'),('fp','fp@0.5'),('fn','fn@0.5'),('ignored','ignored_preds_curve@0.5')]:
                assert new[k]==old[v],(k,new[k],old[v])
    print('16 consistency tests passed',flush=True)
def groups(which):
    if which=='history':return ['test'],{k:PAIR[k] for k in KNOWN}
    if which=='new':
        stamp=load(R/'seal.json');assert len(stamp['banks'])==16
        must(D/'design/frozen.json',stamp['policy'])
        return FRESH,PAIR
    if which=='extension':
        from expand101 import enable,XPAIR,XTIME
        stamp=load(R/'extension_seal.json');assert len(stamp['reports'])==24
        must(D/'design/extension_policy.json',stamp['policy']);enable()
        return XTIME,XPAIR
    raise ValueError(which)
def curve_path(s,c):
    if s=='test':return PRE/f'experiments/b7/pred/test/m_960_65_{c}.npz'
    return CURVE/f'pred/{s}_{c}.npz'
def infer_complete(which):
    clips_,pairs=groups(which)
    from vision101 import create_detector,stream
    model=None;rows=[]
    for s in clips_:
        for scene,cams in pairs.items():
            for c in cams:
                f=curve_path(s,c);ids=sample(s,c);prev=CACHE/f'det/{s}_{c}.npz'
                must(prev,load(CACHE/f'receipts/{s}_{c}.json')['det_file'])
                if not f.exists():
                    if model is None:model=create_detector()
                    start=time.monotonic();batch=[];predicted=[]
                    for i,img in stream(range(len(ids)),lambda x:frame(s,c,ids[x])):
                        batch.append((i,img))
                        if len(batch)==6 or i+1==len(ids):
                            results=model.detect_batch([src for _,src in batch],conf=.001)
                            assert len(batch)==len(results)
                            for (k,_),d in zip(batch,results):predicted.extend((k,*x.bbox_xyxy,x.conf) for x in d)
                            batch=[]
                    a=np.asarray(predicted,dtype=float).reshape(-1,6)
                    npz(f,ids=ids,boxes=a,src=source_hash(s,c),elapsed=time.monotonic()-start)
                with np.load(f,allow_pickle=False) as h:
                    assert list(h['ids'])==ids and str(h['src'])==source_hash(s,c)
                    a=h['boxes'];elapsed=float(h['elapsed'])
                z=a[(a[:,5]>=.05)&(a[:,3]-a[:,1]>=2)&(a[:,4]-a[:,2]>=2)]
                with np.load(prev,allow_pickle=False) as p:old=p['boxes']
                rows.append(dict(clip=s,camera=c,count=len(a),thresholded=len(z),first_pass=len(old),
                            exact_match=np.array_equal(z,old),seconds=round(elapsed,2),digest=sha(f)))
                print(s,c,len(a),len(z),len(old),rows[-1]['exact_match'],round(elapsed,2),flush=True)
    emit(R/f'{which}_curve_run.csv',rows)
def measure(which):
    clips_,pairs=groups(which);rows=[]
    if which=='history':check_against_source()
    receipts={} if which=='history' else {(r['clip'],int(r['camera'])):r for r in table(R/f'{which}_curve_run.csv')}
    if which=='history':published={r['cam']:r for r in table(PRE/'experiments/b7/test_camera.csv') if r['version']=='B7'}
    for s in clips_:
        for scene,cs in pairs.items():
            for c in cs:
                p=curve_path(s,c);source=DS/f'annotations/mot_format/sequence_{seq(s)}/cam_{c}.txt'
                if receipts:must(p,receipts[s,c]['digest'])
                token=sha(p)+sha(source)+sha(Path(__file__));out=CURVE/f'measure/{s}_{c}.json'
                if out.exists() and load(out)['token']==token:
                    rows.extend(load(out)['rows']);continue
                ids=sample(s,c)
                with np.load(p,allow_pickle=False) as h:a=h['boxes'];assert list(h['ids'])==ids
                g=load_scout_mot_gt(source,source_frame_ids=ids)
                regular,ignored=load_scout_mot_gt_with_ignore(source,source_frame_ids=ids,ignore_below_h=50.)
                block=[]
                for policy,gt,skip in [('all',g,None),('h50',regular,ignored)]:
                    r=exact(a,gt,skip,len(ids))
                    if policy=='h50' and which=='history':
                        v=published[f'cam_{c}']
                        for k in ['AP50','AP50_95']:assert r[k]==float(v[k]),(r[k],v[k])
                    block.append(dict(clip=s,camera=c,scene=scene,policy=policy,**r))
                save(out,dict(token=token,rows=block));rows.extend(block)
                print(s,c,block[-1]['AP50'],block[-1]['AP50_95'],flush=True)
    gas={k:[k] for k in pairs};gas['overall']=list(pairs)
    if which=='new':gas.update(known=list(KNOWN),unseen=['new34','new67'])
    summary=[]
    for scene,sg in gas.items():
        for mode in ('all','h50'):
            sub=[r for r in rows if r['scene'] in sg and r['policy']==mode]
            sm={k:sum(r[k] for r in sub) for k in ['gt','det','tp','fp','fn','ignored']}
            sm.update({k:round(float(np.mean([r[k] for r in sub])),7) for k in ['AP50','AP50_95']})
            summary.append(dict(scene=scene,policy=mode,frames=sum(len(sample(r['clip'],r['camera'])) for r in sub),**sm))
    emit(R/f'{which}_curve.csv',rows);emit(R/f'{which}_curve_summary.csv',summary)
    print(summary[-2:],flush=True)
if __name__=='__main__':
    name=sys.argv[1]
    if '--infer' in sys.argv:infer_complete(name)
    else:measure(name)
