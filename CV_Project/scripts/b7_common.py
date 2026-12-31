"""Common routines for split-safe B7 comparisons. All arrays are float64, N x 6."""
from __future__ import annotations
from pathlib import Path
import json,hashlib,sys,os,time,csv
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,yaml
from b6_select import ap,write_csv,gt,dict_boxes,correct,CAMS,ROOT,D
from b7_data import frame_ids
from src.utils.env_setup import configure_f_drive_env
os.environ['CAMPUS_MTMCT_ROOT']=str(ROOT)
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
configure_f_drive_env(ROOT)
cv2.setNumThreads(1)
E=ROOT/'experiments/b7'
OLD=ROOT/'experiments/b6'
WEIGHT={'s':'campus_b7s.pt','m':'campus_b7m.pt'}
PAIRS={'corridor':(12,15),'plaza':(23,24)}
SPECS={'corridor':'scout_corridor_cam12_15.yaml','plaza':'scout_plaza_cam23_24.yaml'}
def load(f):return json.loads(Path(f).read_bytes())
def yaml_load(f):return yaml.safe_load(Path(f).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
    p=Path(p)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def mean(data,key):return round(float(np.mean([float(r[key]) for r in data])),8)
def finish_guard():
    if (E/'lock.json').is_file():raise FileExistsError('Published selection is frozen')
def frame_list(c,split):
    if split=='screen':return frame_ids(c,'val')
    if split=='val':
        start=1800 if c<20 else 3600
        return list(range(start,start+600))
    if split in ('test','fresh'):return frame_ids(c,split)
    raise ValueError(split)
def read_frame(root,c,ident):
    filename=root/f'images/sequence_2/cam_{c}/image_{ident}.jpg'
    frame=cv2.imdecode(np.fromfile(filename,dtype='uint8'),cv2.IMREAD_COLOR)
    if frame is None or frame.shape!=(1080,1920,3):raise ValueError(filename)
    return frame
def detector(filename,imgsz,iou):
    from src.detection.yolo_detector import YOLODetector
    w=ROOT/'weights'/filename
    return YOLODetector(w,imgsz=int(imgsz),iou=float(iou),conf=.05,classes=[0],device='cuda:0',expected_sha256=sha(w))
def cache(split,c,tag,model,root=D,batch=4):
    ids=frame_list(c,split)
    path=E/f'pred/{split}/{tag}_{c}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as d:
            assert d['ids'].tolist()==ids and str(d['sha'])==model.weights_sha256 and float(d['iou'])==model.iou and int(d['size'])==model.imgsz
            return d['boxes']
    start=time.monotonic()
    boxes=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        waiting={}
        for i in range(0,len(ids),batch):
            for j in range(i,min(len(ids),i+batch*2)):
                if j not in waiting:waiting[j]=pool.submit(read_frame,root,c,ids[j])
            ims=[waiting.pop(j).result() for j in range(i,min(len(ids),i+batch))]
            groups=model.detect_batch(ims,conf=.001)
            assert len(groups)==len(ims)
            for j,group in enumerate(groups):
                boxes.extend((i+j,*det.bbox_xyxy,det.conf) for det in group)
    arr=np.asarray(boxes,dtype='float64').reshape(-1,6)
    assert np.isfinite(arr).all()
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,boxes=arr,ids=ids,sha=model.weights_sha256,seconds=time.monotonic()-start,iou=model.iou,size=model.imgsz,batch=batch)
    tmp.replace(path)
    print(split,c,tag,len(ids),round(time.monotonic()-start,2),flush=True)
    return arr
def get_prediction(split,tag,c):
    with np.load(E/f'pred/{split}/{tag}_{c}.npz',allow_pickle=False) as d:
        assert d['ids'].tolist()==frame_list(c,split)
        return d['boxes']
def candidate_detector(tag):
    name,size,iou=tag.split('_')
    return detector(WEIGHT[name],int(size),int(iou)/100)
def tracking_score(tracks,c,split):
    from src.evaluation.mot_metrics import evaluate_single_cam_mot
    ids=frame_list(c,split)
    return evaluate_single_cam_mot(tracks,gt(c,ids),num_frames=len(ids))
def check_lock():
    lock=load(E/'lock.json')
    for name,digest in lock['sha'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Frozen file changed {name}')
    return lock
