"""B10 offline experiment. No import of identity annotations in feature generation."""
from __future__ import annotations
import hashlib, json, csv, os, sys, time
from pathlib import Path
import numpy as np

CODE=Path(__file__).resolve().parent
OUT=CODE.parent
BASE=Path(os.environ.get("B10_BASE",OUT.parent/"Campus_MTMCT_v1.1.11/CV_Project")).resolve()
WORK=Path(os.environ.get("B10_WORK",OUT.parents[1]/"work/b10/run")).resolve()
RAW=Path(os.environ.get("B10_FRAMES","F:/CV_Project/Datasets/SCOUT/scout/images/sequence_2"))
RESULT=OUT/"results"
TEMP=WORK/"cache"
for folder in (TEMP,WORK/'ref',WORK/'test',WORK/'log',WORK/'models',WORK/'ultra',RESULT):
    folder.mkdir(exist_ok=True,parents=True)
for key,value in dict(YOLO_CONFIG_DIR=str(WORK/"ultra"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                      MPLCONFIGDIR=str(WORK/"mpl"),TORCH_HOME=str(WORK/"torch")).items():
    os.environ[key]=value
sys.path.insert(0,str(WORK/'lib'))
PAIRS={'plaza':(23,24),'corridor':(12,15)}
DEV=('dev','val')
B8=BASE/'experiments/b8'
B9=BASE/'experiments/b9'
ST=B9/'stable'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(p,expected):
    if sha(p)!=expected:raise RuntimeError(f"File hash mismatch {p}")
def dump(p,x):
    p=Path(p)
    f=p.with_suffix(p.suffix+'.partial')
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    f.replace(p)
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savecsv(p,data):
    if not data:raise ValueError('empty table')
    p=Path(p);tmp=p.with_suffix('.partial.csv')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    tmp.replace(p)
def save_npz(p,**a):
    f=p.with_suffix('.partial.npz')
    np.savez_compressed(f,**a);f.replace(p)
def stamp():
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")
PROTOCOL=read(OUT/'protocol.json')
TEST=tuple(PROTOCOL['split']['evaluation'])
def verify_base():
    for name,expected in read(OUT/'reference_sha256.json').items():require(BASE/name,expected)
def tracks_path(v,s,c):
    if v=='B9-S':return ST/f'tracks/{s}_{c}.json'
    if v!='B8':raise ValueError(v)
    if s in ['dawn','noon','end']:return ST/f'baseline/{s}_{c}.json'
    if s in ['early','gap','late','dev']:return B9/f'base/{s}_{c}.json'
    return B8/f'tracks/{s}_{c}.json'
def desc_path(v,s,c):return BASE/f'.cache/b9/look/{v}_{s}_{c}.npz'
def feature_keys(v,s,c):
    p=tracks_path(v,s,c)
    with np.load(desc_path(v,s,c),allow_pickle=False) as a:
        if str(a['sha'])!=sha(p) or str(a['code'])!=sha(BASE/'scripts/b9_descriptors.py'):
            raise ValueError(f'Stale appearance cache {v} {s} {c}')
        return a['keys'].tolist()
def units(dev=False,versions=('B8','B9-S'),scenes=('plaza','corridor')):
    for v in versions:
        if dev and v!='B8':continue
        for scene in scenes:
            for s in (DEV if dev else TEST):
                for c in PAIRS[scene]:yield v,s,c
def slot(v,s,c):return f'{v}_{s}_{c}'
def mask_path(v,s,c):return TEMP/('sil_'+slot(v,s,c)+'.npz')
def vector_path(v,s,c):return TEMP/('feat_'+slot(v,s,c)+'.npz')
def rank_path(v,s,scene):return TEMP/('rank_'+slot(v,s,scene)+'.npz')
def digest_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def check_lock():
    spec=read(OUT/'frozen.json')
    for name,digest in spec['files'].items():require(OUT/name,digest)
    verify_base()
    return spec
