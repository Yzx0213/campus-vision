"""Estimate the two fixed-camera route models from the public training spans only."""
from b8_common import *
from collections import defaultdict
SPANS=((20,960),(4480,6720))

def foot(p):
    x,y,r,b=p['bbox_xyxy']
    return [(x+r)/3840.,b/1080.,(b-y)/1080.]

def intervals(c,start,end):
    tracks=defaultdict(list)
    for f,people in gt(c,list(range(start,end))).items():
        for p in people:tracks[p['gt_id']].append([f*.1,*foot(p)])
    return {k:np.array(sorted(t)) for k,t in tracks.items() if len(t)>=3}

def routes():
    events=defaultdict(list)
    samples=[]
    for start,end in SPANS:
        a,b=[intervals(c,start,end) for c in PAIRS['corridor']]
        for k in sorted(a.keys()&b.keys()):
            first,second=a[k],b[k]
            if first[0,0]<second[0,0]:x,y=first[-1],second[0];way='out12'
            else:x,y=first[0],second[-1];way='out15'
            events[way].append([abs(x[0]-y[0]),*x[1:3],*y[1:3]])
        a,b=[intervals(c,start,end) for c in PAIRS['plaza']]
        for k in sorted(a.keys()&b.keys()):
            _,i,j=np.intersect1d(a[k][:,0],b[k][:,0],return_indices=True)
            samples.extend(np.column_stack([a[k][i,1:4],b[k][j,1:4]]))
    portal={name:dict(events=len(rows),median=np.median(rows,axis=0).round(6).tolist()) for name,rows in events.items()}
    xy=np.stack(samples)
    ok=(xy[:,[0,1,3,4]]>.01).all(axis=1)&(xy[:,[0,1,3,4]]<.99).all(axis=1)
    points=xy[ok]
    cv2.setRNGSeed(1229)
    H,inliers=cv2.findHomography(points[:,:2],points[:,3:5],cv2.RANSAC,.025,maxIters=5000,confidence=.999)
    assert np.isfinite(H).all() and np.linalg.matrix_rank(H)==3
    trans=cv2.perspectiveTransform(points[:,None,:2],H)[:,0,:]
    errors=np.linalg.norm(trans-points[:,3:5],axis=1)
    plaza=dict(forward=H.tolist(),pairs=len(points),inliers=int(inliers.sum()),error_25_50_75=np.percentile(errors,[25,50,75]).round(6).tolist())
    timing=load(E/'time_lock.json')
    return dict(spans=SPANS,portal=portal,plaza=plaza,time={k:v['prior'] for k,v in timing['study'].items()})

if __name__=='__main__':
    assert not (B/'route_lock.json').exists()
    result=routes()
    print(result)
    dump(B/'priors.json',result)