"""Render redacted local/global videos and small evidence thumbnails from the same predictions."""
from pathlib import Path
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
cv2.setNumThreads(1)

def redact(frame,boxes):
    h,w=frame.shape[:2]
    for box in boxes:
        x,y,r,b=map(int,box)
        if b-y<6 or r-x<3:continue
        y1=max(0,y-int(.04*(b-y)));y2=min(h,y+max(10,int(.31*(b-y))))
        x1=max(0,x-1);x2=min(w,r+2)
        if x2<=x1 or y2<=y1:continue
        area=frame[y1:y2,x1:x2]
        area[:]=cv2.resize(cv2.resize(area,(3,3),interpolation=cv2.INTER_AREA),
                            (x2-x1,y2-y1),interpolation=cv2.INTER_LINEAR)
    return frame

def shots(groups):
    plans=defaultdict(list)
    for label,tracks in groups.items():
        for t in tracks:
            rows=[o for o in t['observations'] if not o.get('interpolated')]
            if not rows:continue
            for i,part in enumerate(np.array_split(np.arange(len(rows)),min(3,len(rows)))):
                def utility(k):
                    o=rows[k];l,y,r,b=o['bbox_xyxy']
                    return (o['conf']+.1)*min(192,b-y)*(1 if l>4 and y>3 and r<1916 and b<1077 else .75)
                obs=rows[max(part,key=utility)]
                plans[obs['frame_idx']].append((label,t['local_track_id'],i,obs['bbox_xyxy']))
    return plans

def save_image(path,img):
    path.parent.mkdir(exist_ok=True,parents=True)
    ok,encoded=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,83])
    if not ok:raise ValueError(path)
    encoded.tofile(path)

def thumbnail(redacted,box):
    x,y,r,b=map(round,box)
    region=redacted[max(0,y):min(b,1080),max(0,x):min(r,1920)].copy()
    h,w=region.shape[:2]
    if not h or not w:raise ValueError(box)
    # Mask the head region again in every still, even if a detection was weak.
    region[:max(1,round(h*.29))]=[59,62,61]
    scale=min(94/w,170/h)
    im=cv2.resize(region,(max(1,round(scale*w)),max(1,round(scale*h))),interpolation=cv2.INTER_LINEAR)
    out=np.full((176,100,3),[36,39,38],np.uint8)
    h,w=im.shape[:2]
    y,x=(176-h)//2,(100-w)//2
    out[y:y+h,x:x+w]=im
    return out

def draw(frame,active,global_ids,dual,localized=False):
    for key,tid,o in active:
        x,y,r,b=map(round,o['bbox_xyxy'])
        tag=f'L{tid}' if localized else global_ids[key].replace('Anon-','A')
        color=(200,180,82) if localized else ((92,229,131) if key in dual else (65,200,247))
        if o.get('interpolated'):
            tag+='*';color=(170,170,170)
        cv2.rectangle(frame,(x,y),(r,b),color,2,cv2.LINE_AA)
        (w,h),_=cv2.getTextSize(tag,cv2.FONT_HERSHEY_DUPLEX,.57,1)
        x=min(x,frame.shape[1]-w-8);ty=max(h+7,y-1)
        cv2.rectangle(frame,(x,ty-h-7),(x+w+8,ty+1),color,-1)
        cv2.putText(frame,tag,(x+4,ty-4),cv2.FONT_HERSHEY_DUPLEX,.57,(25,33,30),1,cv2.LINE_AA)
    return frame

def render(c,groups,det,fetch,ids,global_ids,dual,out,proofs):
    active=defaultdict(list);regions=defaultdict(list)
    for t in groups['B8']:
        tid=t['local_track_id']
        for o in t['observations']:
            active[o['frame_idx']].append((f'cam_{c}:T{tid}',tid,o))
    for t in sum(groups.values(),[]):
        for o in t['observations']:regions[o['frame_idx']].append(o['bbox_xyxy'])
    for row in det:
        if row[5]>.13:regions[int(row[0])].append(row[1:5])
    plan=shots(groups)
    names=[out/f'phase1_tracking/tracked_cam_{c}.mp4',out/f'phase2_association/global_cam_{c}.mp4']
    partial=[name.with_suffix('.tmp.mp4') for name in names]
    writers=[cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10.,(1920,1080)) for path in partial]
    if not all(w.isOpened() for w in writers):raise IOError('mp4v encoder unavailable')
    try:
        def load(i):
            return redact(fetch(i),regions[i])
        with ThreadPoolExecutor(max_workers=2) as pool:
            queue=deque()
            for j in range(len(ids)+3):
                if j<len(ids):queue.append((j,pool.submit(load,j)))
                if j<3:continue
                i,f=queue.popleft()
                img=f.result()
                for label,tid,n,box in plan[i]:
                    save_image(proofs/label/f'{c}_{tid}_{n}_{i}.jpg',thumbnail(img,box))
                writers[0].write(draw(img.copy(),active[i],global_ids,dual,True))
                writers[1].write(draw(img,active[i],global_ids,dual,False))
                if i%300==299:print('Rendered',c,i+1,flush=True)
    finally:
        for w in writers:w.release()
    for p,q in zip(partial,names):
        cap=cv2.VideoCapture(str(p))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(ids) and cap.read()[0]
        cap.release()
        p.replace(q)
    return names