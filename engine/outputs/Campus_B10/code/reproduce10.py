"""Re-run B10 in a new work area using authorized local assets. No writes to the original release."""
import argparse, os, shutil, subprocess, sys, hashlib, json
from pathlib import Path
from datetime import datetime

ORIGINAL=Path(__file__).resolve().parents[1]
ROOT=ORIGINAL.parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=ORIGINAL.parent/'Campus_MTMCT_v1.1.11/CV_Project')
    parser.add_argument('--frames',type=Path,default=Path('F:/CV_Project/Datasets/SCOUT/scout/images/sequence_2'))
    parser.add_argument('--assets',type=Path,default=ROOT/'work/b10/run')
    parser.add_argument('--parent',type=Path,default=ROOT/'work/b10/reproductions')
    args=parser.parse_args()
    parent=args.parent.resolve();base=args.base.resolve();source=args.frames.resolve();assets=args.assets.resolve()
    assert (base/'.cache/b9/look/B8_dev_23.npz').is_file(), 'Missing reference project or cached descriptors'
    assert all((source/f'cam_{c}/image_8400.jpg').is_file() for c in (12,15,23,24)), 'Missing team frames'
    spec=json.loads((ORIGINAL/'protocol.json').read_bytes())['model']
    required={'models/DeepGaitV2-60000.pt':spec['gait_sha256'],'models/yolo11s-seg.pt':spec['seg_sha256'],
              'ref/OpenGait.zip':'898cc1bee43cc2b6756c762b6900f7881c125e422063304bfeebc147440c6fd8'}
    for name,digest in required.items():
        with (assets/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise RuntimeError('Unexpected file '+name)
    here=parent/('repeat_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if here.resolve().parent!=parent:raise ValueError(here)
    here.mkdir(parents=True,exist_ok=False)
    out=here/'outputs/Campus_B10';work=here/'scratch';code=out/'code'
    for d in [work,code,out/'results',here/'outputs/B10_步态实验设计_20261229']:d.mkdir(parents=True,exist_ok=True)
    for name in ('protocol.json','reference_sha256.json','experiment_notes.json','trajectory_precheck.csv','trajectory_summary.csv'):
        shutil.copyfile(ORIGINAL/name,out/name)
    shutil.copyfile(out/'trajectory_precheck.csv',here/'outputs/B10_步态实验设计_20261229/coverage.csv')
    for f in (ORIGINAL/'code').iterdir():
        if f.is_file() and f.suffix in ('.html','.py'):shutil.copyfile(f,code/f.name)
    for name in required:
        dst=work/name;dst.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(assets/name,dst)
        except OSError:shutil.copyfile(assets/name,dst)
    env=os.environ.copy()
    env.update(B10_BASE=str(base),B10_FRAMES=str(source),B10_WORK=str(work),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(assets/'lib')+os.pathsep+env.get('PYTHONPATH',''))
    def run(name,*opts):
        print('Running',name,*opts,flush=True)
        subprocess.run([sys.executable,'-B','-u',str(code/(name+'.py')),*opts],env=env,cwd=work,check=True)
    print('New isolated output',out,flush=True)
    try:
        for task in ('windows10','network10','test_integrity10','test_qa_agen','validate_math10','calibrate10'):run(task)
        for task in ('sil10','features10','infer10'):run(task,'dev')
        run('pooled10')
        original=json.loads((ORIGINAL/'results/qc_notes.json').read_bytes())
        qc={'kind':'Reproduction only. No new human labels or manual QC asserted.',
            'original_qc':original,'same_calibration':json.loads((out/'scales.json').read_bytes())==json.loads((ORIGINAL/'scales.json').read_bytes())}
        (out/'results/qc_notes.json').write_text(json.dumps(qc,indent=2),encoding='utf8')
        run('lock10')
        for task in ('sil10','features10','infer10'):run(task,'eval')
        run('score10');run('diagnose10');run('verify10');run('render10');run('writeup10')
        print('New report',out/'00_B10_跨镜步态实验.html')
    finally:
        cache=work/'cache'
        if cache.exists() and cache.resolve().parent==work.resolve() and work.resolve().parent==here.resolve():
            for f in cache.glob('*.npz'):
                if f.name.startswith(('feat_','rank_','sil_')) and not f.is_symlink() and f.resolve().parent==cache.resolve():
                    f.unlink()
if __name__=='__main__':main()
