"""Full-image YOLOv8s plus four overlapping SAHI tiles, truncation filtering and global NMS."""
from b6_detect import *
sys.path.insert(0,str(ROOT/'.cache/sahi_deps'))
from sahi.slicing import get_slice_bboxes
from torchvision.ops import nms
from src.data_manager.schemas import Detection

def slice_inference(det,frame,full):
    H,W=frame.shape[:2]
    parts=get_slice_bboxes(image_height=H,image_width=W,slice_height=640,slice_width=1088,auto_slice_resolution=False,overlap_height_ratio=.2,overlap_width_ratio=.2)
    small=det.detect_batch([frame[t:b,l:r] for l,t,r,b in parts],conf=.001)
    items=[list(d) for d in full]
    for (l,t,r,b),boxes in zip(parts,small):
        for d in boxes:
            x1,y1,x2,y2=d.bbox_xyxy
            if (l>0 and x1<4) or (t>0 and y1<4) or (r<W and x2>r-l-4) or (b<H and y2>b-t-4): continue
            items.append([x1+l,y1+t,x2+l,y2+t,d.conf])
    if not items:return []
    a=torch.tensor(items,dtype=torch.float32)
    return [items[i] for i in nms(a[:,:4],a[:,4],.5).tolist()]

def main_slice():
    cv2.setNumThreads(1)
    path=ROOT/'weights/yolov8s.pt'
    det=YOLODetector(path,imgsz=640,conf=.05)
    out=B6/'cache/screen'
    for c in CAMS:
        q=out/f'sahi_{c}.npz'
        if q.is_file():continue
        raw=np.load(out/f's640_{c}.npz')
        memo=raw['boxes']
        which=ids('screen',c)
        assert list(raw['ids'])==which and str(raw['sha'])==hashlib.sha256(path.read_bytes()).hexdigest()
        torch.cuda.reset_peak_memory_stats()
        rows=[];start=time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for j,im in enumerate(pool.map(lambda f:read(c,f),which)):
                pred=slice_inference(det,im,memo[memo[:,0]==j,1:].tolist())
                rows.extend(([j,*row] for row in pred))
        dt=time.monotonic()-start+float(raw['seconds'])
        tmp=q.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,ids=which,boxes=np.asarray(rows).reshape(-1,6),sha=raw['sha'],seconds=dt,peak=torch.cuda.max_memory_allocated()/1048576,batch=4)
        tmp.replace(q)
        print('sahi',c,'sec (incl whole frame reference)',round(dt,1),'boxes',len(rows),flush=True)
if __name__=='__main__':main_slice()
