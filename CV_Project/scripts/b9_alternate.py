"""Precompute the alternative ranking on each *identical* test track pool. Preserve frozen identity assignments."""
from b9_stable_search import *
from copy import deepcopy
def rank_comparison():
    dst=N/'alternates';dst.mkdir(exist_ok=True)
    pairs=[]
    for sc in PAIRS:
        old=load(B/'route_lock.json')['choices'][sc]
        rule=verify_search()[sc]
        for v in ['B8','B9',ST]:
            if v==ST:tr,d=info(sc,'test',v)
            else:tr,d=scene_data(sc,'test',v)
            bk=Bank(sc,tr,d,load(B/'priors.json'),reference(sc))
            original=load(S/f'advice_{sc}.json' if v==ST else N/f'advice/{sc}_{v}.json')['search']
            a=proposals(bk,dict(weights=dict(mode='reference'),gates=old['gates'],auto=old['auto_merge']))
            b=proposals(bk,rule)
            active=a if v=='B8' else b
            assert active==original
            second=deepcopy(b if v=='B8' else a)
            assigned={frozenset((r['a'],r['b'])) for r in active['mutual'] if r['accept']}
            for key,items in second['top5'].items():
                for r in items:
                    is_model=frozenset((key,r['key'])) in assigned
                    r['level']='prediction' if is_model else ('review' if r['mutual'] and r['spatial']>=.20 else 'weak')
            assert a['gallery']==b['gallery']
            dump(dst/f'{sc}_{v}.json',second['top5'])
            shared,dirs,truths=evaluation_data(tr,bk,'test')
            grouped=[]
            for ix in [0,1]:
                ids=dirs[ix][0];m=[]
                for i in ids:
                    k=bk.e.tracks[ix][i].tracklet_key
                    def hits(p,n):return int(any(truths.get(t['key'])==truths[k] for t in p['top5'][k][:n]))
                    m.append((hits(a,1),hits(b,1),hits(a,5),hits(b,5)))
                grouped.extend(m)
            n=len(grouped)
            doc=dict(scene=sc,version=v,shared=shared,queries=n)
            for j,k in [(0,'one'),(2,'five')]:
                for mode,cell in [('both',(1,1)),('old_only',(1,0)),('new_only',(0,1)),('neither',(0,0))]:
                    doc[k+'_'+mode]=sum(t[j:j+2]==cell for t in grouped)
            pairs.append(doc);print('PAIRED',sc,v,n,doc['five_new_only'],doc['five_old_only'],flush=True)
    write_csv(N/'paired_ranks.csv',pairs)
if __name__=='__main__':rank_comparison()
