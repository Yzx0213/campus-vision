"""Prepare an isolated reproduction of B7 in a new directory, using authorized images in place."""
from __future__ import annotations
import argparse,os,re,shutil,subprocess,sys,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'experiments/b7'
def setup(run_id,source,*,train=False):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}',run_id):raise ValueError('Invalid run ID')
    if not source.is_dir():raise FileNotFoundError(source)
    dest=ROOT/'.cache'/'b7_replica'/run_id
    if not dest.resolve().is_relative_to(ROOT):raise ValueError('Use an isolated project folder')
    for c in (12,15,23,24):
        folder=source/f'images/sequence_2/cam_{c}'
        check=[10000,11199,1200 if c<20 else 3000,7200 if c<20 else 8400]
        if train:check+=[20,4480]
        if any(not (folder/f'image_{n}.jpg').is_file() for n in check):raise FileNotFoundError(f'Incomplete source {c}')
        if not (source/f'annotations/mot_format/sequence_2/cam_{c}.txt').is_file():raise FileNotFoundError('Missing annotations')
    dest.mkdir(parents=True,exist_ok=False)
    def copy(rel):
        orig=ROOT/rel
        if not orig.is_file():raise FileNotFoundError(orig)
        (dest/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(orig,dest/rel)
    for folder in ('src','scripts'):
        shutil.copytree(ROOT/folder,dest/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.cache'))
    for name in ('base_config.yaml','b6_selected.yaml','scout_corridor_cam12_15.yaml','scout_plaza_cam23_24.yaml'):
        copy('configs/'+name)
    for name in ('MANIFEST.json','yolov8m.pt','yolov8s.pt'):
        copy('weights/'+name)
    for path in (ROOT/'weights').glob('osnet*.pth'):copy(path.relative_to(ROOT))
    for rel in ('geo_stage1/configs/base_plaza_a3.yaml','geo_stage0/val_plaza/val_geometry_params.json',
                'b6/supplement_per_camera.csv','b6/test_metrics.csv','b6/frozen.json','b7/protocol.json',
                'b7/time_protocol.json','b7/offline/plan.json'):
        copy('experiments/'+rel)
    for c in (12,15,23,24):
        for split in ('val','test'):copy(f'experiments/b6/cache/{split}/m960_{c}.npz')
        copy(f'experiments/b6/test/B6_cam_{c}.json')
    if not train:
        for fam in 'sm':
            copy(f'weights/campus_b7{fam}.pt')
            for name in (f'training_{fam}.json',f'epochs_{fam}.csv'):copy('experiments/b7/'+name)
        copy('experiments/b7/split.json')
    # In the isolated copy only, point the legacy data reader to the existing full data.
    # The split, model selection, and evaluation code are identical to the published run.
    p=dest/'scripts/b6_select.py'
    text=p.read_text(encoding='utf8')
    line="D=ROOT/'Datasets/SCOUT/scout'"
    if text.count(line)!=1:raise RuntimeError('Check source binding')
    p.write_text(text.replace(line,"D=Path("+repr(str(source.resolve()))+")"),encoding='utf8')
    return dest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--train',action='store_true',help='Prepare for retraining from base weights, omitting B7 checkpoints')
    p.add_argument('--run',action='store_true',help='Immediately redo the main numerical experiment with frozen checkpoints')
    a=p.parse_args()
    if a.train and a.run:p.error('Use --train by itself to prepare training')
    dest=setup(a.run_id,a.source.resolve(),train=a.train)
    print('Isolated root:',dest)
    if a.run:
        env=dict(os.environ,CAMPUS_MTMCT_ROOT=str(dest),PROJECT_ROOT=str(dest),CAMPUS_B6_RUN_ID='')
        subprocess.run([sys.executable,'scripts/reproduce_b7.py','--mode','all','--source',str(a.source.resolve())],env=env,cwd=dest,check=True)

if __name__=='__main__':main()
