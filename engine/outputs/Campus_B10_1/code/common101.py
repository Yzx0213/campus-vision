"""Paths, clip contracts and I/O shared by the offline benchmark and the demo."""
from pathlib import Path
import os,sys,time,json,csv,hashlib,numpy as np
from datetime import datetime
D=Path(__file__).resolve().parents[1]
ROOT=D.parents[1]
W=Path(os.getenv('B101_WORK',ROOT/'work/b101')).resolve()
PRE=Path(os.getenv('B10_BASE',D.parent/'Campus_MTMCT_v1.1.11/CV_Project')).resolve()
TEN=Path(os.getenv('B101_TEN',D.parent/'Campus_B10')).resolve()
LIB=Path(os.getenv('B10_WORK',ROOT/'work/b10/run')).resolve()
DS=Path(os.getenv('B101_DATA','F:/CV_Project/Datasets/SCOUT/scout')).resolve()
B8=PRE/'experiments/b8';B9=PRE/'experiments/b9';R=D/'results'
CACHE=W/'cache';FRAMES=W/'extracted'
SPLIT=D/'design/split.json'
for folder in (R,CACHE,W/'log',W/'ultra'):folder.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(PRE/'scripts'),str(PRE),str(TEN/'code')]
for key,val in dict(B10_BASE=PRE,B10_WORK=LIB,YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=W/'ultra',TORCH_HOME=LIB/'torch',MPLCONFIGDIR=LIB/'mpl').items():os.environ[key]=str(val)
def load(path):return json.loads(Path(path).read_bytes())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def must(path,digest):
    if sha(path)!=digest:raise ValueError(f'File changed: {Path(path).name}')
def save(path,payload):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part'+str(os.getpid()))
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)
def npz(path,**items):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part'+str(os.getpid())+'.npz')
    np.savez(tmp,**items);tmp.replace(path)
def table(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(path,rows):
    rows=list(rows)
    if not rows:raise ValueError('Empty table: '+str(path))
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part'+str(os.getpid()))
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    tmp.replace(path)
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
hold=load(SPLIT)['holdout']; PAIR=hold['pairs']
KNOWN=('plaza','corridor');DEV=('dev','fit');VAL=('val',)
HIST=tuple(load(TEN/'protocol.json')['split']['evaluation'])
FRESH=tuple(hold['test'])
SLICES={'boot':hold['bootstrap'],**hold['test']}
def labels_for(setname):
    return dict(dev=DEV,valid=VAL,supp=('other',),history=HIST,old=DEV+VAL+HIST,boot=('boot',),new=FRESH,allnew=('boot',)+FRESH)[setname]
def clips(setname):
    for s in labels_for(setname):
        for scene,cams in PAIR.items():
            if scene in KNOWN or s in SLICES:yield s,scene,cams
def seq(s):return 1 if s in SLICES else 2
def groupkey(c,tid):return f'cam_{c}:T{tid}'
def sample(s,c):
    if s in SLICES:return list(range(*SLICES[s]))
    if s=='other':return list(range(3000,4200)) if c<20 else list(range(1200,2400))
    if s in ('dev','val'):
        start=(1200 if c<20 else 3000)+(600 if s=='val' else 0)
        return list(range(start,start+600))
    if s=='fit':return list(range(5000,6000))
    if s=='hold':return list(range(2400,3000))
    if s in ('test','transfer'):
        start=7200 if (c<20)==(s=='test') else 8400
        return list(range(start,start+1200))
    if s=='fresh':return list(range(10000,11200))
    if s in ('early','gap','late'):return list(range(*load(B9/'protocol.json')['blind'][s]))
    if s in ('dawn','noon','end'):return list(range(*load(B9/'stable/protocol.json')['independent'][s]))
    raise KeyError(s)
def frame_dir(s,c):
    return (FRAMES if s in SLICES else DS/'images/sequence_2')/f'cam_{c}'
def frame_path(s,c,f):return frame_dir(s,c)/f'image_{f}.jpg'
def frame(s,c,f):
    import cv2
    filename=frame_path(s,c,f)
    img=cv2.imdecode(np.fromfile(filename,dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None or img.shape!=(1080,1920,3):raise ValueError(filename)
    return img
def tracks_path(s,c):
    if s in DEV+('early','gap','late'):return B9/f'base/{s}_{c}.json'
    if s in ('dawn','noon','end','other'):return B9/f'stable/baseline/{s}_{c}.json'
    if s in HIST+VAL:return B8/f'tracks/{s}_{c}.json'
    return CACHE/f'tracks/{s}_{c}.json'
def desc_path(s,c):
    if s in DEV+HIST+VAL:return PRE/f'.cache/b9/look/B8_{s}_{c}.npz'
    return CACHE/f'look/{s}_{c}.npz'
def tracks(s,c):
    rows=load(tracks_path(s,c))['tracklets']
    return {groupkey(c,r['local_track_id']):r for r in rows}
def desc(s,c):
    path=desc_path(s,c)
    with np.load(path,allow_pickle=False) as h:
        if str(h['sha'])!=sha(tracks_path(s,c)):raise RuntimeError('track cache mismatch')
        if str(h['code'])!=sha(PRE/'scripts/b9_descriptors.py'):raise RuntimeError('feature code changed')
        return dict(zip(h['keys'].tolist(),h['features']))
def selected(s,c):
    source=tracks(s,c);z=desc(s,c)
    if not set(z)<=set(source):raise ValueError('unmatched descriptors')
    return {k:r for k,r in source.items() if k in z}
def source_hash(s,c):
    if s in SLICES:return sha(FRAMES/f'{s}_{c}.json')
    return sha(tracks_path(s,c))
def calibrations(c):return load(DS/f'calibrations/cam_{c}.json')
def timestamp_key(s,c):
    return calibrations(c)['view_id'].rsplit('_',1)[0] if s in SLICES else f'cam{c}'
def record(s,c):
    f=sample(s,c);return dict(clip=s,cam=c,n=len(f),sequence=seq(s),first=f[0],stop=f[-1]+1)
