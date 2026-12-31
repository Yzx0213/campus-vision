"""Rerun the numerical B6 study in a fresh, isolated directory; never write to published outputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PUBLISHED=ROOT/'experiments/b6'
TAGS=['s640','s960','s1280','m640','m960','m1280','l640','l960','l1280']
CAMS=(12,15,23,24)

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('--from-cache',action='store_true',help='Use original detector outputs. Re-fit on validation and re-evaluate only after freezing.')
    opt=p.parse_args()
    os.environ['CAMPUS_B6_RUN_ID']=opt.run_id
    os.environ['CAMPUS_MTMCT_ROOT']=str(ROOT)
    from b6_paths import E,CONFIG
    if E==PUBLISHED or E.parent.resolve()!=PUBLISHED.resolve()/'reproductions':
        raise ValueError('Expected a separate non-empty run ID')
    E.mkdir(exist_ok=False,parents=True)
    print('Output',E,flush=True)
    def step(*args):
        print('Running',*args,flush=True)
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/args[0]),*args[1:]],cwd=ROOT,check=True)
    def data(split,tags):
        if not opt.from_cache:
            step('b6_detect.py',split,*tags)
            if split=='screen':step('b6_sahi.py')
            return
        import numpy as np
        dest=E/'cache'/split
        dest.mkdir(exist_ok=True,parents=True)
        for tag in tags+(['sahi'] if split=='screen' else []):
            model=ROOT/f'weights/yolov8{tag[0]}.pt'
            digest=hashlib.sha256(model.read_bytes()).hexdigest()
            for c in CAMS:
                src=PUBLISHED/f'cache/{split}/{tag}_{c}.npz'
                with np.load(src,allow_pickle=False) as z:
                    start=(7200 if c<20 else 8400) if split=='test' else (1200 if c<20 else 3000)
                    off=([k+i for k in (0,384,768,1152) for i in range(48)] if split=='screen' else range(1200))
                    if str(z['sha'])!=digest or z['ids'].tolist()!=[start+i for i in off]:
                        raise ValueError('Invalid cache '+src.name)
                shutil.copyfile(src,dest/src.name)
    data('screen',TAGS)
    step('b6_select.py')
    selected=json.loads((E/'selected_detector.json').read_bytes())['choice']
    if (selected['tag'],selected['stage'])!=('m960','cal'):
        raise ValueError('Could not reproduce the validation selection. Do not proceed to test.')
    data('val',['m960','s640'])
    step('b6_tracker_selection.py')
    step('b6_light_control.py')
    lock=json.loads((E/'frozen.json').read_bytes())
    if lock['config_sha256']!=hashlib.sha256(CONFIG.read_bytes()).hexdigest():
        raise ValueError('Frozen selection changed')
    data('test',[lock['tag']])
    step('b6_test.py')
    step('b6_supplement.py')
    step('b6_block_counts.py')
    names=['val_mot_ranking.csv','val_ap_holdout.csv','test_detection.csv','test_metrics.csv','test_scenarios.csv','supplement.csv','supplement_per_camera.csv','light_control.csv','alignment_val.csv','paired_counts.json']
    original=(ROOT/'configs/b6_selected.yaml').read_bytes()
    diff={name:(E/name).read_bytes()==(PUBLISHED/name).read_bytes() for name in names}
    diff['b6_selected.yaml']=CONFIG.read_bytes()==original
    (E/'byte_comparison.json').write_text(json.dumps(diff,indent=2),encoding='utf-8')
    print('Matches published files',sum(diff.values()),'of',len(diff),flush=True)
    if not all(diff.values()):raise SystemExit('Inspect byte_comparison.json for differences.')
if __name__=='__main__':run()
