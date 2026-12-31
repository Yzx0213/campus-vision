"""Evaluate all distance follow-ups only after outputs have been sealed."""
from distance_link101 import *
from transfer_metrics101 import report,read_prediction
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from continuity101 import continuity
from functools import lru_cache
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor

IMAGES=RESULT/'detection.csv';MOT=RESULT/'tracking.csv'
def verified():
    policy=check();z=load(SEAL)
    must(POLICY,z['choice']);must(PLAN,z['design']);must(RECEIPT,z['samples'])
    assert load(TRAINED)['completed']<=policy['created']<=z['completed']
    hold=spec()['holdout'];trials=hold['test']
    assert set((r['clip'],r['camera']) for r in z['cameras'])==set((s,c) for s in trials for c in sum(hold['pairs'].values(),[]))
    assert set((r['clip'],r['scene'],r['arm']) for r in z['pairs'])==set((s,k,a) for k in hold['pairs'] for s in trials for a in ARMS)
    assert len(z['cameras'])==36 and len(z['pairs'])==54
    for r in z['cameras']:
        for arm,files in r['track'].items():
            for f,h in files.items():must(folder(arm,r['clip'],r['camera'])/f,h)
    return z
def scopes():
    h=spec()
    return {**{k:[k] for k in h['holdout']['pairs']},**h['scopes']}
@lru_cache(maxsize=36)
def truth(s,c):
    if not SEAL.is_file():raise RuntimeError('Predictions not committed')
    periods=load(PLAN)['holdout']['test']
    ids=list(range(*periods[s]))
    g=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt',source_frame_ids=ids)
    return g,ids
def scene(c):return next(k for k,v in load(PLAN)['holdout']['pairs'].items() if c in v)
def det_block(item):
    cfg=load(POLICY);s,c=item['clip'],item['camera'];g,ids=truth(s,c)
    location=BASE/f'assessment/boxes_{s}_{c}.json'
    tok=sha(SEAL)+sha(Path(__file__))+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
    if location.exists() and load(location)['token']==tok:return load(location)['rows']
    tall,skip=load_scout_mot_gt_with_ignore(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt',source_frame_ids=ids,ignore_below_h=50.)
    result=[]
    methods=[('original','old',960),('resolution','old',cfg['side']),('fine960','far',960),('fine','far',cfg['side'])]
    methods+=[('stock960','stock',960),('stock','stock',cfg['side'])]
    for method,model,size in methods:
        f=file_for(s,c,model,size);must(f,item['det'][model+str(size)])
        raw,t=read_output(s,c,model,size,ids)
        for label,gt,ignore in [('all',g,None),('h50',tall,skip),('small',skip,tall)]:
            if not sum(map(len,gt.values())):continue
            r=exact(raw,gt,ignore,len(ids),op=.35)
            result.append(dict(scene=scene(c),clip=s,camera=c,method=method,policy=label,frames=len(ids),seconds=t,**r))
    choice='fine' if item['adaptive']=='far' else 'original'
    for v in result.copy():
        if v['method']==choice:result.append({**v,'method':'adaptive'})
    save(location,dict(token=tok,rows=result))
    print('DETECTION',s,c,[(q['method'],q['AP50']) for q in result if q['policy']=='all'],flush=True)
    return result
def mot_block(item):
    s,c=item['clip'],item['camera'];gt,ids=truth(s,c)
    location=BASE/f'assessment/mot_{s}_{c}.json'
    tok=sha(SEAL)+sha(Path(__file__))+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
    if location.exists() and load(location)['token']==tok:return load(location)['rows']
    with_records={}
    for arm in item['track']:
        p=folder(arm,s,c)/'tracks.json';must(p,item['track'][arm]['tracks.json'])
        m=evaluate_single_cam_mot(p,gt,num_frames=len(ids))
        co=continuity(p,gt,len(ids),m)
        with_records[arm]=dict(scene=scene(c),clip=s,camera=c,method=arm,frames=len(ids),gt=sum(map(len,gt.values())),
            idf1=m['IDF1'],mota=m['MOTA'],switches=m['IDSW'],misses=m['FN'],false=m['FP'],fm=m['FM'],**co)
    if 'common' not in with_records:with_records['common']={**with_records['far'],'method':'common'}
    with_records['adaptive']={**with_records[item['adaptive']],'method':'adaptive'}
    a=list(with_records.values());save(location,dict(token=tok,rows=a))
    print('MOT',s,c,[(q['method'],q['idf1']) for q in a],flush=True)
    return a
def div(a,b):return round(a/b,7) if b else None
def blocks(type_,jobs):
    data=verified()
    mot=type_=='mot';fn=mot_block if mot else det_block
    cols=(['frames','gt','switches','misses','false','fm','windows','continuous','measured','same80','missed','changed'] if mot else ['frames','gt','tp','fp','fn'])
    metrics=['idf1','mota'] if mot else ['AP50','AP50_95']
    out=MOT if mot else IMAGES
    if jobs==1:details=[fn(i) for i in data['cameras']]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:details=list(pool.map(fn,data['cameras']))
    det=[row for rows in details for row in rows]
    emit(out.with_name(out.stem+'_camera.csv'),det)
    summary=[]
    for key,group in scopes().items():
        for method in sorted({n['method'] for n in det}):
            for h in (['all'] if mot else ['all','h50','small']):
                q=[x for x in det if x['scene'] in group and x['method']==method and (mot or x['policy']==h)]
                if not q:continue
                row=dict(scene=key,method=method,policy=h,blocks=len(q),**{k:sum(n[k] for n in q) for k in cols},
                    **{k:round(float(np.mean([n[k] for n in q])),7) for k in metrics})
                if h=='all':assert row['frames']==len(group)*2*3*360
                if mot:
                    row.update(whole=div(row['continuous'],row['windows']),actual=div(row['measured'],row['windows']),
                        switches_per_k=div(1000*row['switches'],row['gt']-row['misses']),recall=div(row['gt']-row['misses'],row['gt']))
                else:row.update(recall=div(row['tp'],row['gt']),precision=div(row['tp'],row['tp']+row['fp']),seconds=round(sum(r['seconds'] for r in q),2))
                summary.append(row)
    emit(out,summary)
    print('Complete',out.name,len(det),len(summary),flush=True)
def retrieval():
    z=verified();h=spec()['holdout'];groups=scopes()
    end=[];people=defaultdict(dict)
    methods=['osnet','appearance','auto','portable','routed','epipolar','learned','learned_free','motion','auto_motion','trained_motion','free_motion']
    def data(rec,cut):
        s,sc,arm=rec['clip'],rec['scene'],rec['arm']
        keys,ranks,gates,aux=read_prediction(rankfile(arm,s,sc),rec)
        tracks={};gt={};targets=[];sizes=[]
        for i,(c,a) in enumerate(zip(h['pairs'][sc],rec['used'])):
            items,_=filtered_items(folder(a,s,c),c)
            assert list(items)==keys[i]
            tag=f'cam_{c}';tracks[tag]=[dict(**{**r,'tracklet_key':k}) for k,r in items.items()]
            gt[tag]=truth(s,c)[0]
            ids=set();count=Counter()
            for rows in gt[tag].values():
                for r in rows:
                    p=r['gt_id'];ids.add(p)
                    if r['bbox_xyxy'][3]-r['bbox_xyxy'][1]>=50:count[p]+=1
            targets.append(ids);sizes.append(count)
        identity=map_tracklets_to_gt(tracks,gt,iou_thresh=.50,min_match_ratio=cut)
        y=[np.array([identity[k] if identity.get(k) is not None else -1 for k in g],int) for g in keys]
        common=targets[0]&targets[1];found=(set(y[0])&set(y[1]))-{-1};assert found<=common
        tall={p for p in common if min(q[p] for q in sizes)>=10}
        for k in methods:
            ok=[]
            for i in (0,1):
                a,b=y[i],y[1-i]
                ok.append(set(a[(a>=0)&(b[ranks[k][i][:,0]]==a)]) if len(b) else set())
            avail=ok[0]|ok[1]
            assert avail<=found
            end.append(dict(clip=s,scene=sc,arm=arm,cutoff=cut,method=k,gt_common=len(common),mapped=len(found),
                            either=len(avail),both=len(ok[0]&ok[1]),tall=len(tall),tall_hit=len(tall&avail)))
            if cut==.30:
                for p in common:people[s,sc,int(p)][arm,k]=int(p in avail)
        return keys,y,ranks,gates,aux
    comparisons=[('auto','osnet'),('portable','auto'),('epipolar','routed'),('epipolar','auto'),('learned','routed'),
       ('learned_free','portable'),('motion','routed'),('motion','still'),('motion','shuffle_mean'),('auto_motion','auto'),
       ('trained_motion','learned'),('free_motion','learned_free'),('trained_motion','routed'),('free_motion','portable')]
    for arm in ARMS:
        report(RESULT/arm,[r for r in z['pairs'] if r['arm']==arm],groups,data,comparisons)
        print('Ranked',arm,flush=True)
    emit(RESULT/'person_blocks.csv',end)
    summary=[];paired=[]
    for scene_key,g in groups.items():
        for arm in ARMS:
            for k in methods:
                for cut in [.3,.5]:
                    rows=[r for r in end if r['scene'] in g and r['arm']==arm and r['method']==k and r['cutoff']==cut]
                    assert len(rows)==3*len(g)
                    q={key:sum(r[key] for r in rows) for key in ['gt_common','mapped','either','both','tall','tall_hit']}
                    summary.append(dict(scene=scene_key,cutoff=cut,arm=arm,method=k,**q,
                        mapped_rate=div(q['mapped'],q['gt_common']),hit_rate=div(q['either'],q['gt_common']),both_rate=div(q['both'],q['gt_common']),
                        tall_rate=div(q['tall_hit'],q['tall'])))
        items=[(pid,r) for (_,sc,pid),r in people.items() if sc in g]
        if not items:continue
        idx=np.unique([p for p,_ in items],return_inverse=True)[1].ravel()
        size=np.bincount(idx)
        for left,right in [(('far',k),('old',k)) for k in methods]+[(('adaptive',k),('old',k)) for k in methods]+[(('far','epipolar'),('far','routed')),(('far','motion'),('far','routed'))]:
            v=np.asarray([r[left]-r[right] for _,r in items]);sum_by_id=np.bincount(idx,weights=v)
            interval=[None,None]
            if len(size)>1:
                rng=np.random.default_rng(38133);scores=[]
                for _ in range(20):
                    pick=rng.integers(0,len(size),size=(250,len(size)))
                    scores.extend(sum_by_id[pick].sum(1)/size[pick].sum(1))
                interval=np.percentile(scores,[2.5,97.5]).round(7).tolist()
            paired.append(dict(scene=scene_key,method='/'.join(left),reference='/'.join(right),people=len(size),records=len(items),
                     wins=int((v>0).sum()),losses=int((v<0).sum()),delta=round(float(v.mean()),7),low=interval[0],high=interval[1]))
    emit(RESULT/'pipeline.csv',summary);emit(RESULT/'pipeline_pairs.csv',paired)
    print('Complete distance coverage',len(summary),len(paired),flush=True)
if __name__=='__main__':
    cp=argparse.ArgumentParser();cp.add_argument('mode',choices=['det','mot','retrieval']);cp.add_argument('--jobs',type=int,default=1)
    a=cp.parse_args()
    if a.mode=='retrieval':retrieval()
    else:blocks(a.mode,a.jobs)
