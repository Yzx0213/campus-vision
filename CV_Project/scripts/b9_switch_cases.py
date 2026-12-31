"""Validate individual switch frames against motmetrics and locate illustrative contrasts.
Ground truth identities remain ephemeral. The export contains local predictions only.
"""
from b9_common import *
from src.evaluation.mot_metrics import mm,_xyxy_to_tlwh
from collections import defaultdict,Counter
S=N/'stable'
def evaluate(c,v,g):
    path={'B7':track_reference(c,'test'),'B8':lastfile(c,'test','B8'),'B9':lastfile(c,'test','B9'),'B9-S':S/f'tracks/test_{c}.json'}[v]
    tr=load(path)['tracklets']
    pred=defaultdict(list)
    for t in tr:
        for o in t['observations']:pred[o['frame_idx']].append((t['local_track_id'],o['bbox_xyxy']))
    acc=mm.MOTAccumulator(auto_id=True)
    for f in range(1200):
        q=g.get(f,[]);p=pred.get(f,[])
        a=[int(z['gt_id']) for z in q];b=[int(x[0]) for x in p]
        aa=np.array([_xyxy_to_tlwh(t['bbox_xyxy']) for t in q])
        bb=np.array([_xyxy_to_tlwh(t[1]) for t in p])
        cost=mm.distances.iou_matrix(aa,bb,max_iou=.5) if a and b else np.empty((len(a),len(b)))
        acc.update(a,b,cost)
    table=acc.events.reset_index()
    table=table[table.Type.isin(['MATCH','SWITCH'])]
    last={};points={};events=[]
    for r in table.itertuples():
        k=int(r.OId);tid=int(r.HId)
        if r.Type=='SWITCH':
            before,frame=last[k]
            events.append((r.FrameId,before,tid,k,frame))
        last[k]=(tid,r.FrameId)
        points[k,r.FrameId]=tid
    path=N/'switches_b7.csv' if v=='B7' else S/'switches.csv' if v=='B9-S' else N/'switches.csv'
    saved=Counter((int(t['frame']),int(t['before']),int(t['after'])) for t in rows(path) if t['part']=='test' and int(t['cam'])==c and t['version']==v)
    assert Counter(t[:3] for t in events)==saved,(c,v)
    print('EXACT',c,v,len(events),flush=True)
    return points,events
def run():
    cases=[];total=0
    for c in CAMS:
        g=truth(c,'test')
        tables={v:evaluate(c,v,g) for v in ['B7','B8','B9','B9-S']}
        total+=sum(len(data[1]) for data in tables.values())
        for v,w in [('B8','B9-S'),('B9-S','B8'),('B9','B8')]:
            points,events=tables[v];cmp=tables[w][0]
            eligible=[]
            for f,a,b,k,h in events:
                if f-h>15 or f<16 or f>1183:continue
                lo,hi=f-15,f+15
                same=cmp.get((k,f))
                if same is None or cmp.get((k,h))!=same:continue
                if sum(r[0]==f for r in events)>1:continue
                paths=[cmp.get((k,i)) for i in range(lo,hi+1)]
                covered=sum(t==same for t in paths)
                pre=sum(points.get((k,i))==a for i in range(lo,f))
                post=sum(points.get((k,i))==b for i in range(f,hi+1))
                quality=covered*3+min(pre,post)*2+pre+post-(f-h)
                eligible.append((quality,dict(cam=c,version=v,reference=w,frame=int(f),source=seq(c,'test')[f],
                    before=a,after=b,reference_id=same,previous=int(h),same_frames=covered,window=31,pre=pre,post=post)))
            if eligible:
                case=max(eligible,key=lambda t:t[0])[1]
                cases.append(case)
                print('CASE',c,v,w,case['frame'],case['same_frames'],flush=True)
    dump(N/'examples.json',dict(total_events=total,examples=cases))
    print('MOTMETRICS SWITCH AUDIT',total,flush=True)
if __name__=='__main__':run()
