"""Frozen B9 cross-view scoring for the shared policy. No reranking parameters are refitted."""
from b9_retrieval import *
import b9_stable as st
from src.association.recovery import suggestions
S=st.S
ST='B9-S'
def gather(c,s,version,net,source):
    p=st.source(c,s) if version==ST else st.baseline(c,s)
    ids=st.sids(c,s)
    tracks=convert(c,load(p)['tracklets'],ids);digest=sha(p)
    dest=descriptor_path(c,s,version)
    code=sha(ROOT/'scripts/b9_descriptors.py')
    if dest.exists():
        with np.load(dest,allow_pickle=False) as cache:
            if str(cache['sha'])==digest and str(cache['code'])==code:
                return tracks,dict(zip(cache['keys'].tolist(),cache['features']))
    if net is None:raise FileNotFoundError(dest)
    items=extract(net,tracks,lambda i:read_frame(source,c,ids[i]))
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,keys=list(items),features=list(items.values()),sha=digest,code=code)
    tmp.replace(dest)
    print('SHARED POLICY',s,c,version,len(items),flush=True)
    return tracks,items
def info(scene,s,v=ST,net=None,source=D):
    tr={};vectors={}
    for c in PAIRS[scene]:
        g,d=gather(c,s,v,net,source)
        tr[f'cam_{c}']=g;vectors.update(d)
    return tr,vectors
def evaluation_data(group,bk,s):
    camera_ids=PAIRS[bk.scene]
    gtdata={f'cam_{c}':gt(c,st.sids(c,s)) for c in camera_ids}
    gtids=map_tracklets_to_gt(group,gtdata,iou_thresh=.50,min_match_ratio=.30)
    e=bk.e
    common=set.intersection(*({gtids.get(t.tracklet_key) for t in items} for items in e.tracks))-{None}
    directions=[]
    for side in [0,1]:
        q,g=e.tracks[side],e.tracks[1-side]
        idx=[k for k,t in enumerate(q) if gtids.get(t.tracklet_key) in common]
        labels=np.array([[gtids[q[k].tracklet_key]==gtids.get(u.tracklet_key) for u in g] for k in idx],bool).reshape(len(idx),len(g))
        directions.append((idx,labels))
    return len(common),directions,gtids


def assess(parts,root):
    st.verify_policy();settings=verify_search()
    out=S/'candidates';out.mkdir(exist_ok=True)
    rr=[];qc=[];stats=[]
    net=setup_net()
    for s in parts:
        for scene in PAIRS:
            for v in ([ST,'B8'] if s in st.EXTRA else [ST]):
                tr,d=info(scene,s,v,net,root)
                bk=Bank(scene,tr,d,load(B/'priors.json'),reference(scene))
                params=settings[scene]
                pred=proposals(bk,params)
                recover={}
                for group in tr.values():recover.update(suggestions(group,d))
                dump(out/f'{s}_{scene}_{v}.json',pred)
                if s=='test' and v==ST:dump(S/f'advice_{scene}.json',dict(search=pred,lost=recover))
                ev=evaluation_data(tr,bk,s)
                for name,w in [('appearance',dict(mode='appearance')),('B8_route',dict(mode='reference')),('B9_route',params['weights'])]:
                    rr.append(compute(bk,ev,w,s,v,name))
                mapped=ev[2]
                for tag in ['mutual','auto']:
                    group=[p for p in pred['mutual'] if tag=='mutual' or p['accept']]
                    known=[p for p in group if mapped.get(p['a']) is not None and mapped.get(p['b']) is not None]
                    agree=sum(mapped[p['a']]==mapped[p['b']] for p in known)
                    qc.append(dict(part=s,scene=scene,version=v,gate=tag,count=len(group),comparable=len(known),agree=agree))
                print('CHECK',s,scene,v,ev[0],rr[-1]['queries'],rr[-1]['rank1'],rr[-1]['rank5'],len(group),agree,flush=True)
                for cam,group in tr.items():
                    # Count abstentions as misses when a mapped continuation exists within the time horizon.
                    opportunities=any_match=hit1=hit3=shown=supported=agree=marked=0
                    for t in group:
                        k=t.tracklet_key
                        found=recover[k];label=mapped.get(k)
                        if found:shown+=1
                        if found and found[0]['evidence']=='supported':
                            supported+=1
                            other=mapped.get(found[0]['key'])
                            if label is not None and other is not None:
                                marked+=1;agree+=int(other==label)
                        eligible={u.tracklet_key for u in group if label is not None and 1<=u.start_frame-t.end_frame<=80 and mapped.get(u.tracklet_key)==label}
                        if not eligible:continue
                        opportunities+=1;any_match+=int(bool(found))
                        hit1+=int(bool(found) and found[0]['key'] in eligible)
                        hit3+=int(any(r['key'] in eligible for r in found))
                    stats.append(dict(part=s,version=v,cam=cam,tracks=len(group),shown=shown,opportunities=opportunities,offered=any_match,
                        hit1=hit1,hit3=hit3,supported=supported,comparable=marked,agree=agree))
        write_csv(S/'search.csv',rr);write_csv(S/'agreement.csv',qc);write_csv(S/'recovery.csv',stats)
    print('SHARED POLICY COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--parts',nargs='+',default=BENCH+st.EXTRA)
    args=p.parse_args();assess(args.parts,args.source)
