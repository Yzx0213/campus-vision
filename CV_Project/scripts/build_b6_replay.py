"""Generate independent B6 replays from original frames using the production application."""
from __future__ import annotations
import os,sys,hashlib,time,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['CAMPUS_MTMCT_ROOT']=str(ROOT)
E=ROOT/'experiments/b6'
CFG=ROOT/'configs/b6_selected.yaml'
SPECS={'corridor':('scout_corridor_cam12_15.yaml',(12,15)),'plaza':('scout_plaza_cam23_24.yaml',(23,24))}
def build(scene,tag='scout',video=True):
    import yaml
    from src.pipeline import run_pipeline
    import cv2
    cv2.setNumThreads(2)
    lock=json.loads((E/'frozen.json').read_bytes())
    assert hashlib.sha256(CFG.read_bytes()).hexdigest()==lock['config_sha256']
    cfg=yaml.safe_load(CFG.read_text(encoding='utf8'))
    assert hashlib.sha256((ROOT/'weights'/cfg['detector']['model']).read_bytes()).hexdigest()==lock['sha256']
    name,cams=SPECS[scene]
    target=ROOT/f'outputs/{tag}_{scene}_b6'
    if target.exists():raise FileExistsError(f'Output already exists: {target}. Choose another prefix.')
    s=run_pipeline(CFG,ROOT/'configs'/name,target,blur_head=True,save_video=video,retain_raw_crops=False,use_real_timestamps=True)
    assert s['calibrated_cameras']==[f'cam_{k}' for k in cams]
    assert all(r['processed_frames']==1200 for r in s['cameras'])
    assert s['blur_head'] and not s['retain_raw_crops']
    assert not s['geometry_enabled']
    print('READY',scene,s['total_links'],s['calibrated_cameras'],s['total_elapsed_sec'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',default='scout')
    p.add_argument('--scene',choices=['corridor','plaza','both'],default='both')
    p.add_argument('--after-cache',action='store_true')
    p.add_argument('--no-video',action='store_true')
    a=p.parse_args()
    if not a.prefix.replace('_','').isalnum() or len(a.prefix)>32:raise ValueError('Invalid prefix')
    if a.after_cache:
        deadline=time.monotonic()+1200
        lock=json.loads((E/'frozen.json').read_bytes())
        while not all((E/'cache/test'/f"{lock['tag']}_{k}.npz").exists() for k in (12,15,23,24)):
            if time.monotonic()>deadline:raise TimeoutError('Waiting for test sweep')
            time.sleep(2)
    for sc in (SPECS if a.scene=='both' else [a.scene]):
        build(sc,a.prefix,not a.no_video)
