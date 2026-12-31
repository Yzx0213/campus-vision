"""Select one short sequence per candidate independently of retrieval or ground truth."""
from common10 import *
import cv2
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def select(t):
    obs=[x for x in t['observations'] if not x.get('interpolated')]
    if len(obs)<24:return []
    rows=[]
    for x in obs:
        l,y,r,z=x['bbox_xyxy']
        rows.append((x['source_frame'],min(1080,z)-max(0,y),min(1920,r)-max(0,l),
                    (l+r)/2,z,2<l and 2<y and r<1918 and z<1078))
    a=np.array(rows);best=None;result=[]
    if np.min(np.diff(a[:,0]))<=0:raise ValueError('non-monotone frames')
    for i,j in enumerate(np.searchsorted(a[:,0],a[:,0]+30)):
        if j-i<24:continue
        x=a[i:j]
        if np.diff(x[:,0]).max()>2 or x[:,5].mean()<.8:continue
        h=np.median(x[:,1])
        if h<80 or np.median(x[:,2])<24:continue
        if np.linalg.norm(np.median(x[-3:,3:5],axis=0)-np.median(x[:3,3:5],axis=0))<.25*h:continue
        score=(j-i,x[:,5].mean(),h,-x[0,0])
        if best is None or score>best:
            best=score;result=obs[i:j]
    return result
def plan(v,s,c):
    keys=feature_keys(v,s,c)
    group=read(tracks_path(v,s,c))['tracklets']
    d={f"cam_{c}:T{t['local_track_id']}":t for t in group}
    if len(keys)!=len(set(keys)) or not set(keys)<=d.keys():raise ValueError('stale keys')
    return {k:select(d[k]) for k in keys}
def stream(c,tasks):
    queue=deque()
    def decode(i):
        p=RAW/f'cam_{c}/image_{i}.jpg'
        im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape!=(1080,1920,3):raise ValueError(f'bad frame {i} cam {c}')
        return im
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in sorted(tasks):
            queue.append((i,pool.submit(decode,i)))
            if len(queue)>6:
                f,job=queue.popleft();yield f,job.result()
        while queue:
            f,job=queue.popleft();yield f,job.result()
def chips(c,d):
    jobs=defaultdict(list)
    for k,group in d.items():
        for x in group:jobs[x['source_frame']].append((k,x['bbox_xyxy']))
    for f,img in stream(c,jobs):
        for k,(l,t,r,b) in jobs[f]:
            w,h=r-l,b-t
            x0,y0=max(0,round(l-.15*w)),max(0,round(t-.15*h))
            x1,y1=min(1920,round(r+.15*w)),min(1080,round(b+.15*h))
            if x1<=x0 or y1<=y0:raise ValueError('empty ROI')
            box=np.array([max(0,l-x0),max(0,t-y0),min(x1,r)-x0,min(y1,b)-y0],float)
            yield img[y0:y1,x0:x1].copy(),(k,f,box)
def audit():
    verify_base()
    ref=rows(OUT.parent/'B10_步态实验设计_20261229/coverage.csv')
    expected={(r['version'],r['part'],r['scene']):int(r['motion_tracks']) for r in ref}
    counts=defaultdict(int);summary=[]
    for dev in [True,False]:
        for v,s,c in units(dev):
            d=plan(v,s,c);n=sum(bool(g) for g in d.values());count=sum(map(len,d.values()))
            scene='plaza' if c in PAIRS['plaza'] else 'corridor'
            counts[v,s,scene]+=n
            summary.append(dict(version=v,part=s,scene=scene,camera=c,tracks=len(d),chosen=n,crops=count,
                 raw_frames=len(set(o['source_frame'] for a in d.values() for o in a)),
                 tracks_sha256=sha(tracks_path(v,s,c)),descriptors_sha256=sha(desc_path(v,s,c))))
    if dict(counts)!=expected:raise RuntimeError('track selection changed')
    savecsv(RESULT/'inputs.csv',summary)
    print('Verified',len(summary),'inputs and',sum(counts.values()),'windows',sum(r['crops'] for r in summary),'crops')
if __name__=='__main__':audit()
