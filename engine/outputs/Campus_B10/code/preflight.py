"""B10 read-only feasibility audit. Aggregate metadata only; no crops, IDs or new scores saved."""
import sys, hashlib, json, os
from pathlib import Path
from collections import defaultdict
import numpy as np

CODE = Path(__file__).resolve().parent
V = (Path(sys.argv[1]).resolve() if len(sys.argv)>1 else CODE.parents[1] / "Campus_MTMCT_v1.1.11/CV_Project")
import tempfile
HERE = Path(tempfile.mkdtemp(prefix="b10_precheck_"))
print("New aggregate audit folder:",HERE)
people=defaultdict(set)
os.chdir(V)
sys.path.insert(0, str(V / "scripts"))
import b9_stable_search as b

def quality(t):
    # Early eligibility only. These boxes may still have occlusions or poor segmentation.
    a = []
    for x in t['observations']:
        if x.get('interpolated', False):
            continue
        l,y,r,z = x['bbox_xyxy']
        a.append((x['source_frame'], min(1080,z)-max(0,y), min(1920,r)-max(0,l),
                  (l+r)/2, z, 2<l and 2<y and r<1918 and z<1078))
    if len(a)<16:
        return (0,0,0,0)
    a=np.asarray(a)
    def ok(n,take,h,w,move):
        # Sliding nominal n-frame windows starting at each real observation.
        for i,j in enumerate(np.searchsorted(a[:,0],a[:,0]+n)):
            if j-i < take: continue
            x=a[i:j]
            if np.diff(x[:,0]).max()>2:continue
            if x[:,5].mean()<.8 or np.median(x[:,1])<h or np.median(x[:,2])<w:continue
            if move and np.linalg.norm(np.median(x[-3:,3:5],axis=0)-np.median(x[:3,3:5],axis=0)) < .25*np.median(x[:,1]):continue
            return 1
        return 0
    return (ok(20,16,64,20,False),ok(30,24,80,24,False),ok(30,24,80,24,True),ok(30,30,80,24,True))

def check(part,scene,v,archive):
    g,d=b.info(scene,part,v)
    bank=b.Bank(scene,g,d,b.load(b.B/'priors.json'),b.reference(scene))
    ev=b.evaluation_data(g,bank,part)
    route='B8_route' if v=='B8' else 'B9_route'
    weights={'mode':'reference'} if v=='B8' else b.load(b.N/'lock_search.json')['selection'][scene]['weights']
    r=b.compute(bank,ev,weights,part,v,route)
    if part not in ['val','dev']:
        old=archive[(part,scene,v,route)]
        for k,val in r.items():
            if k not in ['part','scene','version','route']:
                assert (old[k]=='' and val is None) or abs(float(old[k])-val)<1.e-6,(part,scene,v,k)
    q={}
    for c in b.PAIRS[scene]:
        p=b.st.baseline(c,part) if v=='B8' else b.st.source(c,part)
        for t in b.load(p)['tracklets']:
            q[f"cam_{c}:T{t['local_track_id']}"]=quality(t)
    groups=bank.e.tracks
    scores=bank.score(**weights)
    mask=[np.array([q[t.tracklet_key] for t in group],int).reshape(-1,4) for group in groups]
    result={k:r[k] for k in ['part','scene','version','shared','queries','correct1','correct5','gallery_ab','gallery_ba']}
    for j,label in enumerate(['loose','box','motion','strict']):
        pair=query=errors=fixable=has_second=active=at_risk=0
        for side,(idx,truth) in enumerate(ev[1]):
            for i,y in zip(idx,truth):
                pid=ev[2][groups[side][i].tracklet_key]
                if j==0:
                    people[v,scene,part].add(pid)
                valid=mask[1-side][:,j].astype(bool)
                query+=int(mask[side][i,j])
                order=np.argsort(-(scores if side==0 else scores.T)[i],kind='stable')
                if mask[side][i,j] and valid[order[0]] and valid[order[:5]].sum()>=2:
                    active+=1
                    at_risk+=int(y[order[0]] and (valid & ~y)[order[:5]].any())
                if not mask[side][i,j] or not (valid & y).any(): continue
                pair+=1
                has_second+=int(valid.sum()>=2)
                if not y[order[0]]:
                    errors+=1
                    fixable+=int(valid[order[0]] and (valid & y)[order[:5]].any())
        result.update({label+'_'+k:int(n) for k,n in dict(tracks=sum(a[:,j].sum() for a in mask),
                        query=query,pair=pair,errors=errors,top5_errors=fixable,with_competitor=has_second,
                        active=active,at_risk=at_risk).items()})
    return result

def main():
    b.st.separated()
    archive={(r['part'],r['scene'],r['version'],r['route']):r for p in [b.N,b.S] for r in b.rows(p/'search.csv')}
    rows=[]
    for v in ['B8','B9-S']:
        for part in ((['dev','val'] if v=='B8' else [])+b.BENCH+b.st.EXTRA):
            for scene in b.PAIRS:
                r=check(part,scene,v,archive)
                rows.append(r)
                print(v,part,scene,*[r[k] for k in ['queries','loose_pair','motion_pair','motion_errors']],flush=True)
    b.write_csv(HERE/'coverage.csv',rows)
    sums=[]
    for v in ['B8','B9-S']:
        for code,parts in [('dev_val',['dev','val']),('original',['test']),('historical',b.BENCH+b.st.EXTRA)]:
            for scene in b.PAIRS:
                a=[r for r in rows if r['version']==v and r['part'] in parts and r['scene']==scene]
                if not a:continue
                total={k:sum(z[k] for z in a) for k in a[0] if k not in ['version','scene','part','shared']}
                ids=set().union(*(people[v,scene,p] for p in parts))
                development=set().union(*(people['B8',sc,p] for sc in b.PAIRS for p in ['dev','val']))
                sums.append(dict(version=v,group=code,scene=scene,unique_labels=len(ids),dev_overlap=len(ids & development),**total))
    b.write_csv(HERE/'summary.csv',sums)
    locks=['experiments/b8/tracking_lock.json','experiments/b8/route_lock.json','experiments/b9/lock_mot.json',
      'experiments/b9/lock_search.json','experiments/b9/stable/lock.json','experiments/b9/search.csv',
      'experiments/b9/stable/search.csv','scripts/b9_retrieval.py','scripts/b9_stable_search.py',
      'src/association/multiview.py','src/evaluation/reid_metrics.py']
    hashes={p:hashlib.sha256((V/p).read_bytes()).hexdigest() for p in locks}
    (HERE/'reference_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    print('Verified archived gallery sizes, rank scores and counts on 40 scene/period/version combinations.')

if __name__=='__main__':main()
