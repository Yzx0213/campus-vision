"""Direct tracking continuity. Non-overlapping fixed-length blocks on consecutive GT frames.
Every visible trajectory contributes blocks from its first visible frame, including wholly missed blocks.
"""
from b8_common import *
from collections import Counter,defaultdict
from src.evaluation.mot_metrics import mm
from src.tracking.offline_refine import iou
import itertools
SIZES=(10,30,50,100)
KEYS=('windows','clean','clean_measured','same80','any','changed','missed','counted_frames','filled','gt_bursts')

def scan(c,s,method,gtdata):
    path=track_reference(c,s) if method=='B7' else B/f'tracks/{s}_{c}.json'
    frames=defaultdict(list);synth=set()
    for t in load(path)['tracklets']:
        k=t['local_track_id']
        for o in t['observations']:
            f=o['frame_idx']
            frames[f].append((k,o['bbox_xyxy']))
            if o.get('interpolated'):synth.add((f,k))
    truth_frames=defaultdict(list)
    acc=mm.MOTAccumulator(auto_id=True)
    for i in range(len(ids_for(c,s))):
        truth=gtdata.get(i,[]);p=frames[i]
        a=[t['gt_id'] for t in truth];b=[k for k,_ in p]
        for pid in a:truth_frames[pid].append(i)
        dist=1.-iou([t['bbox_xyxy'] for t in truth],[box for _,box in p]);dist[dist>.5]=np.nan
        acc.update(a,b,dist)
    events=acc.events
    keep=events[events.Type.isin(['SWITCH','MATCH'])]
    result={(int(i),int(r.OId)):int(r.HId) for (i,e),r in keep.iterrows()}
    expected=next(r for r in rows(B/'mot.csv') if int(r['cam'])==c and r['part']==s and r['method']==method)
    assert len(result)==int(expected['GT'])-int(expected['FN'])
    assert int((keep.Type=='SWITCH').sum())==int(expected['IDSW'])
    counts={sz:Counter() for sz in SIZES}
    for pid,ii in truth_frames.items():
        separated=np.split(np.array(sorted(ii)),np.flatnonzero(np.diff(sorted(ii))!=1)+1)
        for span in separated:
            for size,count in counts.items():
                if len(span)>=size:count['gt_bursts']+=1
                for start in range(0,len(span)-size+1,size):
                    values=[(f,result.get((f,pid))) for f in span[start:start+size]]
                    hits=Counter(k for f,k in values if k is not None)
                    measured=sum((f,k) in synth for f,k in values)
                    mx=max(hits.values(),default=0)
                    count.update(windows=1,clean=int(mx==size),clean_measured=int(mx==size and measured==0),
                        same80=int(mx>=size*.8),any=int(mx>0),changed=int(len(hits)>1),missed=int(mx==0),
                        counted_frames=sum(hits.values()),filled=measured)
    return [dict(part=s,cam=c,method=method,seconds=size//10,**{k:int(count[k]) for k in KEYS}) for size,count in counts.items()]

def run():
    parts=['test','fresh','hold','transfer']
    table=[];summary=[]
    for s in parts:
        for c in CAMS:
            g=load_data(c,s)
            for v in ['B7','B8']:table.extend(scan(c,s,v,g))
        for v,size in itertools.product(['B7','B8'],SIZES):
            group=[r for r in table if r['part']==s and r['method']==v and r['seconds']==size//10]
            assert len(group)==4
            r=dict(part=s,method=v,seconds=size//10,**{k:sum(q[k] for q in group) for k in KEYS})
            summary.append(r)
            if size==50:print('5s',r,flush=True)
        write_csv(B/'blocks_per_camera.csv',table)
        write_csv(B/'blocks.csv',summary)
    for sz,s,c in itertools.product(SIZES,parts,CAMS):
        pair=[r['windows'] for r in table if r['part']==s and r['cam']==c and r['seconds']==sz//10]
        assert len(pair)==2 and pair[0]==pair[1]
    print('BLOCKS COMPLETE',flush=True)

if __name__=='__main__':run()