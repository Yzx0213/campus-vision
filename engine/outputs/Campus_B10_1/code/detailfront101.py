"""Optional second detector. It is never needed to open or reproduce the first experiment."""
from common101 import *
from copy import deepcopy
from vision101 import stream,CFG
HQFILE=W/'distance/distance_m.pt'
POLICY=D/'design/distance_policy.json'
def get_policy():
    info=load(POLICY)
    must(HQFILE,info['weights']);must(Path(__file__),info['front'])
    return info
def network(weight,size):
    from src.detection.yolo_detector import YOLODetector
    return YOLODetector(weight,imgsz=size,iou=.65,conf=.05,classes=[0],device='cuda:0',expected_sha256=sha(weight))
def batch_size(size):
    return 6 if size<=960 else 4 if size<=1280 else 3 if size<=1536 else 2
def detection(model,ids,fetch,size):
    """Detector as in the main experiment, retain the long confidence curve."""
    batch=[];rows=[];batchsize=batch_size(size)
    def flush():
        if not batch:return
        out=model.detect_batch([f for _,f in batch],conf=.001)
        assert len(out)==len(batch)
        for (i,_),boxes in zip(batch,out):
            rows.extend((i,*d.bbox_xyxy,d.conf) for d in boxes)
        batch.clear()
    for i,img in stream(range(len(ids)),fetch):
        if img.shape!=(1080,1920,3):raise ValueError('Unexpected image size')
        batch.append((i,img))
        if len(batch)>=batchsize:flush()
    flush()
    a=np.asarray(rows,dtype=np.float64).reshape(-1,6)
    if not np.isfinite(a).all():raise ValueError('Invalid model output')
    return a
def filtered(raw):
    return raw[(raw[:,5]>=.05)&(raw[:,3]-raw[:,1]>=2)&(raw[:,4]-raw[:,2]>=2)]
def statistic(raw,n):
    """Frequency of detected small pedestrians. Sample at most 24 distinct times."""
    if n<1:return 0.,0,0
    frames=np.unique(np.rint(np.linspace(0,n-1,min(n,24))).astype(int))
    a=raw[(raw[:,5]>=.20)&np.isin(raw[:,0],frames)]
    low=int(np.sum((a[:,4]-a[:,2])<80))
    # Ratio attenuated if only a couple of people appear.
    return float(low/(len(a)+.5*len(frames))),low,len(a)
def tracking(a,ids,c,policy='common'):
    import b8_tracker as core
    from b8_calibrate import calibrate
    if not len(a):return []
    if policy=='common':
        import vision101
        return vision101.track(a,ids,c)
    core.TEMP=CACHE/'byte_tmp'
    p,z=calibrate(a,len(ids),c,load(B8/'cal2.json'))
    cfg=deepcopy(CFG)
    if policy=='native':cfg.update(mix=0.,box=0.)
    elif policy=='lenient':
        cfg.update(mix=0.,box=0.);cfg['association'].update(high=.41,low=.14,birth=.51)
    else:raise ValueError(policy)
    return core.predict((a,p,z),ids,c,cfg,None)
