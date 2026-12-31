"""Replay six follow-up periods in an isolated directory, using the exact team weights."""
from replay_distance101 import duplicate,inspect,D,BASE,LIB,TEN,DS,W,digest,read,sys,os,Path,subprocess,argparse
import shutil,hashlib
F=D/'results/repeat'
def pipeline(cached):
    if not cached:
        for model in ('old','far'):
            yield 'repeat101 detect '+model
            for step in ('osnet','dino','mask','gait'):yield 'repeat101 '+model+' '+step
    yield 'repeat101 seal'
    yield 'repeat_score101 retrieval'
    yield 'repeat_score101 front'
def copy_features(cache,folder):
    prior=read(F/'seal.json')
    if prior['policy']!=digest(D/'design/replication_policy.json'):raise ValueError('Policy changed')
    for item in prior['cameras']:
        s,c,m,side=(item[k] for k in ('clip','camera','arm','side'))
        n=f'detections/{s}_{c}_{m}{side}.npz'
        duplicate(cache/n,folder/n,item['boxes'])
        for file,ref in item['track'].items():
            n=f'frames_out/{m}/{s}_{c}/{file}'
            duplicate(cache/n,folder/n,ref)
def main():
    if not __debug__:raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__);inputs=p.add_mutually_exclusive_group()
    inputs.add_argument('--features',type=Path);inputs.add_argument('--archive',type=Path)
    p.add_argument('--data',type=Path,default=DS);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args();steps=list(pipeline(bool(args.features)))
    if not args.run:
        if not args.features:print('repeat_data101 --collect')
        print(*steps,sep='\n');return
    if not args.output or not (args.archive or args.features):p.error('Need --output and either --archive or --features')
    out=args.output.resolve();ds=args.data.resolve()
    if out.exists() or any(out.is_relative_to(x.resolve()) for x in [D,BASE,TEN,LIB,W,ds,args.features] if x):p.error('Use a new isolated directory')
    if args.archive and not args.archive.is_file():raise FileNotFoundError(args.archive)
    if args.features and not args.features.is_dir():raise FileNotFoundError(args.features)
    info=read(D/'design/replication.json');policy=read(D/'design/distance_policy.json')
    for c in sum(info['holdout']['pairs'].values(),[]):
        for f in (ds/f'calibrations/cam_{c}.json',ds/f'annotations/mot_format/sequence_1/cam_{c}.txt'):
            if not f.is_file():raise FileNotFoundError(f)
    if not args.features:inspect()
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    root=out/'outputs/Campus_B10_1';work=out/'work/b101';cache=work/'repeat';logs=out/'logs'
    logs.mkdir(parents=True)
    for sub in ('design','code'):
        for f in (D/sub).glob('*'):
            if f.suffix in ('.json','.py','.html'):duplicate(f,root/sub/f.name)
    for f in [*policy['val'],'training.json','tracking_dev.csv']:duplicate(D/'results/distance'/f,root/'results/distance'/f)
    duplicate(W/'distance/distance_m.pt',work/'distance/distance_m.pt',policy['weights'])
    env=os.environ.copy();env.update(B101_WORK=str(work),B101_DATA=str(ds),B10_BASE=str(BASE),B101_TEN=str(TEN),B10_WORK=str(LIB),
        PYTHONPATH=os.pathsep.join(map(str,[W/'pylib',LIB/'lib'])),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='1',YOLO_CONFIG_DIR=str(work/'ultra'),TORCH_HOME=str(LIB/'torch'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    def stage(i,step):
        name,*par=step.split();where=logs/f'{i:02d}_{name}.txt';print(i,step,flush=True)
        with where.open('wb') as stream:
            code=subprocess.call([sys.executable,'-u','-B',str(root/'code'/(name+'.py')),*par],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if code:raise SystemExit('See '+str(where))
    if args.features:copy_features(args.features.resolve(),cache)
    else:
        for f,h in read(D/'design/dino.json')['files'].items():duplicate(W/'dino'/f,work/'dino'/f,h)
        env['B101_TAR']=str(args.archive.resolve())
        stage(0,'repeat_data101 --collect')
        # Verify actual images against the original receipt, preserve both timestamps.
        src=read(F/'subset.json')
        for file in (cache/'complete.json',root/'results/repeat/subset.json'):
            new=read(file)
            for k in ('plan','count','bytes','records'):
                if new[k]!=src[k]:raise ValueError('Subset mismatch '+k)
            file.rename(file.with_suffix('.replayed.json'))
    for f in (cache/'complete.json',root/'results/repeat/subset.json'):duplicate(F/'subset.json',f)
    for i,step in enumerate(steps,1):stage(i,step)
    for file in ['old/summary.csv','far/summary.csv','pipeline.csv','funnel.csv','front.csv']:
        print(file,'一致' if digest(F/file)==digest(root/'results/repeat'/file) else '结果存在差异，请比较逐组数据')
    print('结果目录',root/'results/repeat')
if __name__=='__main__':main()
