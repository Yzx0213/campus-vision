"""Independent matching and retrieval accounting after all predictions are sealed."""
from tile_run101 import *
from transfer_metrics101 import read_prediction
from score101 import find_rank
from funnel101 import assign
from continuity101 import continuity
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
def verified():
    policy=required();z=load(SEAL);h=spec()
    must(P,z['plan']);must(RULE,z['policy']);must(receipt,z['subset'])
    assert z['arms']==['base',policy['method']] and policy['created']<=z['completed'] and load(receipt)['completed']<=z['completed']
    assert {(r['clip'],r['camera'],r['arm']) for r in z['cameras']}=={(s,c,a) for s,c,vv in blocks('test') for a in z['arms']}
    assert {(r['clip'],r['scene'],r['arm']) for r in z['pairs']}=={(s,k,a) for s in h['test'] for k in h['pairs'] for a in z['arms']}
    for x in z['cameras']:
        s,c,a=x['clip'],x['camera'],x['arm'];f=folder(s,c,a)
        must(boxfile(s,c,a),x['det']);must(f/'tracks.json',x['track'])
        if c not in h['unseen']:must(f/'osnet.npz',x['osnet'])
    return z
def avg(rows,k):
    vals=[z[k] for z in rows if z[k] is not None]
    return sum(vals)/len(vals) if vals else None
def front_score(rec):
    if not SEAL.exists():raise RuntimeError('Must seal before access')
    h=spec();s,c,a=rec['clip'],rec['camera'],rec['arm']
    ids=list(range(*h['test'][s]))
    label='fresh' if c in h['unseen'] else 'pairs'
    gt=truth(1,c,ids)
    raw,seconds=read(s,c,a,ids)
    det=detectscore(raw,gt,len(ids))
    path=folder(s,c,a)/'tracks.json'
    m=evaluate_single_cam_mot(path,gt[0],num_frames=len(ids))
    intervals=continuity(path,gt[0],len(ids),m)
    return dict(scope=label,camera=c,clip=s,arm=a,frames=len(ids),seconds=seconds,
        **det,idf1=m['IDF1'],mota=m['MOTA'],misses=m['FN'],false=m['FP'],switches=m['IDSW'],**intervals)
def divide(n,d):return n/d if d else None
def score_front(z,jobs):
    if jobs<=1:rows=list(map(front_score,z['cameras']))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:rows=list(pool.map(front_score,z['cameras']))
    emit(T/'camera_blocks.csv',rows)
    results=[]
    for scope in ('fresh','pairs'):
        for c in ['all',*sorted({q['camera'] for q in rows if q['scope']==scope})]:
            for arm in z['arms']:
                part=[q for q in rows if q['scope']==scope and q['arm']==arm and c in ['all',q['camera']]]
                out={k:sum(q[k] for q in part) for k in ['frames','gt','tp','fp','fn','misses','false','switches','windows','continuous','measured','seconds','small_gt']}
                out.update({k:avg(part,k) for k in ('AP50','AP50_95','small_ap','idf1','mota')})
                out.update(precision=divide(out['tp'],out['tp']+out['fp']),recall=divide(out['tp'],out['gt']),
                    switches_per_k=divide(1000*out['switches'],out['gt']-out['misses']))
                results.append(dict(scope=scope,camera=c,arm=arm,blocks=len(part),**out))
                if c=='all':print(scope,arm,out,flush=True)
    emit(T/'front.csv',results);return results
def identities(z):
    rows=[];h=spec();changes=defaultdict(dict);byquery=defaultdict(list)
    for s in h['test']:
        ids=list(range(*h['test'][s]))
        for name,cams in h['pairs'].items():
            truth2=[truth(1,c,ids)[0] for c in cams]
            common=set.intersection(*[{v['gt_id'] for p in g.values() for v in p} for g in truth2])
            for arm in z['arms']:
                rec=next(v for v in z['pairs'] if v['arm']==arm and v['clip']==s and v['scene']==name)
                keys,orders,_,_=read_prediction(pairfile(s,name,arm),rec)
                tracks=[filtered_items(folder(s,c,arm),c)[0] for c in cams]
                assert keys==[list(g) for g in tracks]
                for cut in (.3,.5):
                    y=[]
                    for c,g,zs in zip(cams,truth2,tracks):
                        q=assign(c,g,zs,cut)
                        y.append(np.array([q[k] if q.get(k) is not None else -1 for k in zs],int))
                    found=(set(y[0])&set(y[1]))-{-1}
                    assert found<=common
                    hits=[set(),set()];data=[]
                    for j,pids in enumerate(y):
                        for i,p in enumerate(pids):
                            if p not in found:continue
                            positive=y[1-j]==p
                            rank,ap=find_rank(positive,orders['osnet'][j][i])
                            assert rank>=1
                            if rank==1:hits[j].add(p)
                            data.append((int(p),int(rank==1),int(rank<=5),ap))
                    either=hits[0]|hits[1]
                    for p in common:changes[cut,s,name,p][arm]=int(p in either)
                    byquery[name,arm,cut].extend(data)
                    row=dict(clip=s,scene=name,arm=arm,cutoff=cut,common=len(common),mapped=len(found),either=len(either),
                         both=len(hits[0]&hits[1]),queries=len(data),correct=sum(v[1] for v in data),correct5=sum(v[2] for v in data),ap_sum=sum(v[3] for v in data))
                    rows.append(row)
            print('scored pair',s,name,flush=True)
    emit(T/'pair_blocks.csv',rows);results=[]
    for scene in [*h['pairs'],'all']:
        for cut in (.3,.5):
            for arm in z['arms']:
                part=[q for q in rows if q['arm']==arm and q['cutoff']==cut and scene in ('all',q['scene'])]
                out={k:sum(q[k] for q in part) for k in ('common','mapped','either','both','queries','correct','correct5','ap_sum')}
                n=out['queries']
                out.update(hit_rate=divide(out['either'],out['common']),rank1=divide(out['correct'],n),rank5=divide(out['correct5'],n),mAP=divide(out['ap_sum'],n))
                results.append(dict(scene=scene,arm=arm,cutoff=cut,**out))
                if scene=='all':print('JOINT',arm,cut,out,flush=True)
    emit(T/'pipeline.csv',results)
    paired=[]
    for cut in (.3,.5):
        for scene in [*h['pairs'],'all']:
            diff=Counter();weights=Counter();wins=loss=0
            for (u,s,n,p),q in changes.items():
                if u!=cut or scene not in ('all',n):continue
                d=q[z['arms'][1]]-q['base']
                wins+=int(d>0);loss+=int(d<0)
                diff[p]+=d;weights[p]+=1
            count=sum(weights.values());lo=hi=None
            if count:
                # Cluster by S1 identity across all periods and both directions.
                rng=np.random.default_rng(231201)
                x=np.array([[diff[k],weights[k]] for k in sorted(weights)])
                samples=[]
                for _ in range(50):
                    pool=x[rng.integers(len(x),size=(100,len(x)))].sum(axis=1)
                    samples.extend((pool[:,0]/pool[:,1]).tolist())
                lo,hi=map(float,np.quantile(samples,[.025,.975]))
            paired.append(dict(scene=scene,cutoff=cut,common=count,identities=len(weights),wins=wins,losses=loss,delta=divide(wins-loss,count),low=lo,high=hi))
    emit(T/'paired.csv',paired)
    return results
def full(jobs):
    z=verified();a=score_front(z,jobs);b=identities(z)
    info=load(RULE);x,y=z['arms']
    def gain(part,key):
        v={q['arm']:q[key] for q in part}
        return v[y]-v[x]
    primary=gain([q for q in a if q['camera']=='all' and q['scope']=='fresh'],'AP50')
    secondary=gain([q for q in a if q['camera']=='all' and q['scope']=='pairs'],'idf1')
    recovered=gain([q for q in b if q['scene']=='all' and q['cutoff']==.3],'either')
    decision=bool(info['eligible'] and primary>0 and secondary>=0 and recovered>=0)
    save(T/'receipt.json',dict(done=now(),seal=sha(SEAL),method=y,dev_ok=info['eligible'],fresh_ap50_gain=primary,pair_idf1_gain=secondary,extra_hits=recovered,optional=decision,
        tables={f:sha(T/f) for f in ['camera_blocks.csv','front.csv','pair_blocks.csv','pipeline.csv','paired.csv']}))
    print('FINISHED',y,primary,secondary,recovered,decision,now(),flush=True)
if __name__=='__main__':full(int(sys.argv[1]) if len(sys.argv)>1 else 1)
