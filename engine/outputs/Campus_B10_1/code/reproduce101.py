"""Replay the fixed sequence-1 protocol in a new, isolated folder.

Only the sequence-1 cameras are required, together with frozen choices and the
provided team runtime. No legacy query, track or identity vectors are copied
into a fresh experiment. The optional cached replay uses only local intermediate
observations from the specified, authorized research workspace. It does not
reuse any retrieval matrix, prediction, label mapping or reported score.
"""
import argparse,json,os,shutil,sys,subprocess,time,hashlib
from pathlib import Path
from runtime101 import D,ROOT,BASE,TEN,LIB,W,DS,digest,inspect,read

def stages(features=False,extension=False,curves=False,full=True):
    if not features:
        yield 'extract_subset'
        yield 'vision101 new'
        yield 'appearance101 new'
        for size in ['320','512']:
            yield 'silhouette101 new --size '+size
            yield 'gait101 new --size '+size
        yield 'partial101 mask new'
        yield 'partial101 gait new'
    yield 'stable101'
    if full:
        yield 'seal_follow101'
        yield 'seal_selfmap101'
        yield 'adaptive_metric101'
        yield 'stress101 predict'
    yield 'predict101 new'
    yield 'evaluate101 new'
    if full:
        yield 'score_selfmap101'
        yield 'score_metric101'
        yield 'score_stress101'
        yield 'diagnose101 new'
        yield 'trackcheck101'
        yield 'score_follow101'
        yield 'scalecheck101 new'
        yield 'localization101 new'
    if curves:
        yield 'curve101 new --infer'
        yield 'curve101 new'
    if extension:
        if not features:
            for part in ['extract','vision','appearance','mask','gait','verify']:
                yield 'expand101 '+part
        yield 'adaptive_metric101 --extension'
        yield 'stress101 predict --extension'
        yield 'transfer101'
        yield 'score_transfer101'
        yield 'score_metric101 --extension'
        yield 'score_stress101 --extension'
        yield 'score_transfer101 --mot'
        yield 'scalecheck101 extension'
        yield 'localization101 extension'
        yield 'funnel101'
        yield 'verify_adapter101'
        if curves:
            yield 'curve101 extension --infer'
            yield 'curve101 extension'

def copy(src,dest):
    if not src.is_file() or src.is_symlink():raise ValueError('Missing file or symbolic link '+str(src))
    dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dest)
    if digest(src)!=digest(dest):raise ValueError('Copy verification failed '+str(src))
def check_inputs(ds,archive,features,extension):
    needed=[ds/'timestamps/timestamps_sequence_1.json',BASE/'experiments/b9/stable/lock.json',TEN/'protocol.json']
    for key in ['','extension_'][:2 if extension else 1]:
        plan=read(D/f'design/{key}split.json')['holdout']
        for c in sum(plan['pairs'].values(),[]):
            needed.extend([ds/f'calibrations/cam_{c}.json',ds/f'annotations/mot_format/sequence_1/cam_{c}.txt'])
    if not features:needed.append(archive)
    else:needed.append(features/'extract_status.json')
    for f in needed:
        if not f.is_file():raise SystemExit('缺少复算输入  '+str(f))
    for name,h in read(needed[1])['sha'].items():
        if digest(BASE/name)!=h:raise SystemExit('原跟踪配置有变化  '+name)
def prepare(out,ds,archive,features=None,extension=False):
    if out.exists() or any(q==out or q in out.parents for q in [D,BASE,TEN,W,LIB,ds]):
        raise SystemExit('输出目录必须是独立的新目录，请在工程和数据文件夹外选取。')
    check_inputs(ds,archive,features,extension)
    out.mkdir(parents=True);root=out/'outputs/Campus_B10_1';work=out/'work/b101'
    log=out/'logs';log.mkdir();work.mkdir(parents=True)
    for k in ['design','code']:
        for f in (D/k).glob('*'):
            if f.suffix.lower() in ['.py','.html','.json']:copy(f,root/k/f.name)
    tables={'metric_folds.csv'}
    for name in ['selfmap','temporal_choice','stress']:
        for f in read(D/f'design/{name}.json').get('tables',{}):
            tables.add(f+'.csv' if name=='stress' else f)
    for f in tables:
        if Path(f).name!=f:raise ValueError(f)
        copy(D/'results'/f,root/'results'/f)
    if features:
        for extra in range(1+int(extension)):
            planfile='extension_split' if extra else 'split'
            status='extension/extract_status.json' if extra else 'extract_status.json'
            if read(features/status)['sha256']!=digest(D/f'design/{planfile}.json'):raise ValueError(status)
            copy(features/status,work/status)
            h=read(D/f'design/{planfile}.json')['holdout']
            for s in h['test']:
                for c in sum(h['pairs'].values(),[]):
                    name=f'{s}_{c}'
                    for sub in ['receipts','tracks','look','det','dino','gait320','mask320']+([] if extra else ['gait512','mask512','partial_mask','partial_gait']):
                        ext='.json' if sub in ['receipts','tracks'] else '.npz'
                        path=Path('cache')/sub/(name+ext)
                        copy(features/path,work/path)
                    path=Path('extracted')/(name+'.json')
                    copy(features/path,work/path)
    else:
        for name in read(D/'design/dino.json')['files']:
            copy(W/'dino'/name,work/'dino'/name)
    env=os.environ.copy()
    env.update(B101_WORK=str(work),B101_DATA=str(ds),B101_TAR=str(archive),B10_BASE=str(BASE),B101_TEN=str(TEN),
               B10_WORK=str(LIB),PATH=os.environ.get('PATH',''),PYTHONPATH=os.pathsep.join(map(str,[W/'pylib',LIB/'lib'])),
               PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
               YOLO_CONFIG_DIR=str(work/'ultra'),TORCH_HOME=str(LIB/'torch'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    return root,work,log,env
def main():
    if not __debug__:raise RuntimeError('Do not disable assertions')
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--data',type=Path,default=DS)
    pa.add_argument('--archive',type=Path,default=Path(os.getenv('B101_TAR','F:/CV_Project/Datasets/scout.tar.gz')))
    pa.add_argument('--features',type=Path,help='Local B101_WORK with matching raw detections and feature tensors')
    pa.add_argument('--output',type=Path)
    pa.add_argument('--extension',action='store_true')
    pa.add_argument('--curves',action='store_true')
    pa.add_argument('--primary-only',action='store_true')
    pa.add_argument('--run',action='store_true')
    opt=pa.parse_args()
    if opt.features and opt.curves:pa.error('The low-score curve step needs images, omit --features')
    if opt.primary_only and opt.extension:pa.error('Choose a core replay or the full extension, not both')
    seq=list(stages(bool(opt.features),opt.extension,opt.curves,not opt.primary_only))
    print('计划步骤',len(seq),flush=True)
    if not opt.run:
        for s in seq:print(s)
        print('仅列出步骤。指定 --run 和 --output 后才会执行。');return
    if opt.output is None:pa.error('--output is required')
    out=opt.output.resolve()
    if not opt.features:inspect(True)
    root,work,log,env=prepare(out,opt.data.resolve(),opt.archive.resolve(),opt.features.resolve() if opt.features else None,opt.extension)
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for i,args in enumerate(seq):
        name,*opts=args.split();start=time.monotonic()
        print(f'{i+1}/{len(seq)}',args,flush=True)
        with (log/f'{i+1:02d}_{name}.log').open('wb') as stream:
            p=subprocess.run([sys.executable,'-B','-u',str(root/'code'/(name+'.py')),*opts],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if p.returncode:raise SystemExit('失败，请检查  '+str(stream.name))
        print('耗时',round(time.monotonic()-start,2),'s',flush=True)
    for k in ['new','extension'][:2 if opt.extension else 1]:
        actual=root/f'results/{k}/summary.csv';expected=D/f'results/{k}/summary.csv'
        if expected.is_file():
            print(k,'汇总表与交付结果逐字节相同' if digest(actual)==digest(expected) else '汇总表存在差异，应逐项复查',flush=True)
    print('结果目录',root/'results')
if __name__=='__main__':main()
