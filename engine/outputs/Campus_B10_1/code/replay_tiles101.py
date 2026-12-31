"""Recompute the final unseen camera check without refitting or overwriting previous results."""
from replay_distance101 import duplicate,inspect,D,BASE,LIB,TEN,DS,W,digest,read,sys,os,Path,subprocess,argparse
import csv
F=D/'results/tiles'
def jobs(q,cached=False):
    if not cached:
        yield 'tile_data101 collect'
        for m in q['sources_used']:yield 'tile_detect101 test '+m
        for a in ['base',q['method']]:yield 'tile_run101 predict '+a
        yield 'tile_run101 seal'
    yield 'tile_score101 2'
    yield 'verify_tiles101'
def copy_predictions(source,target,results):
    z=read(F/'seal.json')
    if digest(F/'seal.json')!=read(F/'receipt.json')['seal']:raise ValueError('Inconsistent prediction digest')
    for r in z['cameras']:
        s,c,a=r['clip'],r['camera'],r['arm']
        base=f'pred/{a}/{s}_{c}'
        for f,h in [(f'detect/{s}_{c}_{a}.npz',r['det']),(base+'/tracks.json',r['track'])]:
            duplicate(source/f,target/f,h)
        if 'osnet' in r:duplicate(source/base/'osnet.npz',target/base/'osnet.npz',r['osnet'])
    for r in z['pairs']:
        path=f"order/{r['arm']}/{r['clip']}_{r['scene']}.npz"
        duplicate(source/path,target/path,r['sha256'])
    duplicate(F/'seal.json',results/'seal.json')
    for f in [target/'complete.json',results/'subset.json']:duplicate(F/'subset.json',f,z['subset'])
def common_csv(file):
    with file.open(encoding='utf-8-sig') as h:return [{k:v for k,v in z.items() if k!='seconds'} for z in csv.DictReader(h)]
def main():
    if not __debug__:raise RuntimeError('Disable -O')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--archive',type=Path);g.add_argument('--cache',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--data',type=Path,default=DS);p.add_argument('--run',action='store_true')
    args=p.parse_args()
    plan=read(D/'design/tiles.json');policy=read(D/'design/tile_policy.json')
    steps=list(jobs(policy,bool(args.cache)))
    if not args.run:print(*steps,sep='\n');return
    if not args.output or not (args.archive or args.cache):p.error('Supply --output and either --archive or --cache')
    workdir=args.output.resolve();ds=args.data.resolve()
    if workdir.exists() or any(workdir.is_relative_to(p.resolve()) for p in [D,BASE,TEN,W,LIB,ds,args.cache] if p):p.error('Use a fresh isolated directory')
    if args.archive:
        if not args.archive.is_file():raise FileNotFoundError(args.archive)
        inspect()
    if args.cache and not args.cache.is_dir():raise FileNotFoundError(args.cache)
    cfg=plan['holdout']
    for c in cfg['unseen']+sum(cfg['pairs'].values(),[]):
        item=ds/f'annotations/mot_format/sequence_1/cam_{c}.txt'
        if not item.is_file():raise FileNotFoundError(item)
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    root=workdir/'outputs/Campus_B10_1';target=workdir/'work/b101';logs=workdir/'logs';output=root/'results/tiles';work=target/'tiles'
    for folder in [logs,work,output]:folder.mkdir(parents=True)
    for sub in ['design','code']:
        for x in (D/sub).glob('*'):
            if x.suffix in ('.json','.py','.html'):duplicate(x,root/sub/x.name)
    for f,h in plan['prior'].items():duplicate(D/'results'/f,root/'results'/f,h)
    for f,h in policy['development'].items():duplicate(F/f,output/f,h)
    env=os.environ.copy()
    env.update(B101_WORK=str(target),B101_DATA=str(ds),B10_BASE=str(BASE),B101_TEN=str(TEN),B10_WORK=str(LIB),
        PYTHONPATH=os.pathsep.join(map(str,[W/'pylib',LIB/'lib'])),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',YOLO_CONFIG_DIR=str(target/'ultra'),TORCH_HOME=str(LIB/'torch'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    if args.cache:copy_predictions(args.cache.resolve(),work,output)
    else:
        env['B101_TAR']=str(args.archive.resolve())
        duplicate(W/'distance/distance_m.pt',target/'distance/distance_m.pt',read(D/'design/distance_policy.json')['weights'])
    for i,job in enumerate(steps):
        script,*opts=job.split();where=logs/f'{i:02d}_{script}.txt';print(i,job,flush=True)
        with where.open('wb') as f:
            status=subprocess.call([sys.executable,'-u','-B',str(root/'code'/f'{script}.py'),*opts],cwd=target,stdout=f,stderr=subprocess.STDOUT,env=env)
        if status:raise SystemExit('See '+str(where))
        if script=='tile_data101':
            original,replayed=map(read,[F/'subset.json',output/'subset.json'])
            for k in ('plan','count','bytes','records'):
                if original[k]!=replayed[k]:raise RuntimeError('Input files differ '+k)
    differs=[]
    for k in read(F/'receipt.json')['tables']:
        if common_csv(F/k)!=common_csv(output/k):differs.append(k)
        print(k,'不同' if k in differs else '一致',flush=True)
    print('复算结果目录',output,flush=True)
    if differs:raise SystemExit('Compare tables: '+str(differs))
if __name__=='__main__':main()
