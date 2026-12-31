"""Recompute the independent distance holdout, with no tuning and no overwrite.
Use a new directory. --archive is the original SCOUT .tar.gz, --images is the
local directory with s1/cam_*/image_*.jpg, --features is a prior b101/distance
working folder. The last route skips image inference and reconstructs rankings.
"""
from runtime101 import D,BASE,ROOT,LIB,W,TEN,DS,digest,read,inspect
from pathlib import Path
import sys,shutil,json,time,os,subprocess,argparse,re,gzip,tarfile,hashlib
F=D/'results/distance'
def sequence(cached):
    if not cached:
        for model in ('old','far','stock'):
            for size in ('--size 960',''):
                yield ('distance_detect101 test --model '+model+' '+size).strip()
        yield 'distance_link101 common track'
        for stage in ['osnet','dino','mask','gait']:
            for arm in ('old','far'):yield f'distance_link101 {arm} {stage}'
    yield 'distance_link101 seal'
    for kind in ['retrieval','det','mot']:yield 'distance_score101 '+kind
    yield 'localization101 distance'
def duplicate(src,dest,ref=None):
    if not src.is_file():raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    shutil.copyfile(src,dest)
    if ref is not None and digest(dest)!=ref:raise ValueError(f'Unexpected cache digest in {src.name}')
def images(folder,expected,periods,store,archive):
    ids={i for a,b in periods.values() for i in range(a,b)}
    want={(c,f) for f in ids for c in expected};seen={}
    def save(c,f,buf):
        if (c,f) in seen:raise ValueError('Duplicate image')
        if len(buf)<1000 or len(buf)>=12000000:raise ValueError('Image size')
        name=folder/f'frames/s1/cam_{c}/image_{f}.jpg';name.parent.mkdir(parents=True,exist_ok=True)
        name.write_bytes(buf);seen[c,f]=digest(name)
        if len(seen)%720==0:print('Images verified',len(seen),flush=True)
    if store:
        for c,f in sorted(want):save(c,f,(store/f's1/cam_{c}/image_{f}.jpg').read_bytes())
    else:
        pattern=re.compile(r'(?:^|/)images/sequence_1/(?:cam_|camera_)([0-9]+)/(?:image_|frame_)?([0-9]+)\.(?:jpg|jpeg|png)$',re.I)
        with archive.open('rb',buffering=2097152) as raw,gzip.GzipFile(fileobj=raw) as g,tarfile.open(fileobj=g,mode='r|',bufsize=1048576) as stream:
            start=time.monotonic()
            for a in stream:
                if len(stream.members)>256:stream.members.clear()
                if time.monotonic()-start>=60:
                    print('GB',round(raw.tell()/1.e9,2),'images',len(seen),flush=True);start=time.monotonic()
                if not a.isfile():continue
                match=pattern.search(a.name)
                if not match:continue
                key=tuple(map(int,match.groups()))
                if key in want:
                    if a.size>=12000000:raise ValueError('Image size')
                    save(*key,stream.extractfile(a).read())
                if len(seen)==len(want):break
    if set(seen)!=want:raise ValueError('The complete holdout was not found')
    for c in expected:
        v=hashlib.sha256(''.join(seen[c,i] for i in sorted(ids)).encode()).hexdigest()
        if v!=expected[c]['sha256']:raise ValueError(f'Camera {c} has different images')
def copy_features(src,folder,policy):
    seal=read(F/'seal.json')
    if seal['choice']!=digest(D/'design/distance_policy.json'):raise ValueError('Policy changed')
    for row in seal['cameras']:
        s,c=row['clip'],row['camera']
        for model in ('old','far','stock'):
            for size in (960,policy['side']):
                name=f'detections/{s}_{c}_{model}{size}.npz'
                duplicate(src/name,folder/name,row['det'][model+str(size)])
        for arm,files in row['track'].items():
            for f,h in files.items():
                name=f'frames_out/{arm}/{s}_{c}/{f}';duplicate(src/name,folder/name,h)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument('--archive',type=Path);inputs.add_argument('--images',type=Path);inputs.add_argument('--features',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--data',type=Path,default=DS);p.add_argument('--run',action='store_true')
    args=p.parse_args();steps=list(sequence(args.features is not None))
    if not args.run:
        for step in steps:print(step)
        print('仅列计划。实际执行还需 --run、独立输出目录和一种输入来源。');return
    if not args.output or not (args.archive or args.images or args.features):p.error('Missing input or output')
    out=args.output.resolve();ds=args.data.resolve()
    if out.exists() or any(out.is_relative_to(x.resolve()) for x in [D,BASE,TEN,LIB,W,ds,args.images,args.features] if x):
        p.error('Use a new isolated output directory')
    hold=read(D/'design/distance.json')['holdout']
    policy=read(D/'design/distance_policy.json');manifest=read(F/'subset.json')
    expected={r['camera']:r for r in manifest['groups'] if r['sequence']==1}
    for c in expected:
        for f in (ds/f'calibrations/cam_{c}.json',ds/f'annotations/mot_format/sequence_1/cam_{c}.txt'):
            if not f.is_file():raise FileNotFoundError(f)
    if not args.features:inspect()
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    root=out/'outputs/Campus_B10_1';work=out/'work/b101';logs=out/'logs';logs.mkdir(parents=True);b=work/'distance'
    for sub in ['design','code']:
        for f in (D/sub).glob('*'):
            if f.suffix in ['.json','.py','.html']:duplicate(f,root/sub/f.name)
    for f in [*policy['val'],'tracking_dev.csv','training.json','training_data.csv','epochs.csv','subset.json']:
        duplicate(F/f,root/'results/distance'/f)
    duplicate(F/'subset.json',b/'complete.json')
    duplicate(W/'distance/distance_m.pt',b/'distance_m.pt',policy['weights'])
    for c,r in expected.items():(b/f's1_{c}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.features:copy_features(args.features.resolve(),b,policy)
    else:
        for f,h in read(D/'design/dino.json')['files'].items():duplicate(W/'dino'/f,work/'dino'/f,h)
        images(b,expected,hold['test'],args.images,args.archive)
    env=os.environ.copy();env.update(B101_WORK=str(work),B101_DATA=str(ds),B10_BASE=str(BASE),B101_TEN=str(TEN),B10_WORK=str(LIB),
        PYTHONPATH=os.pathsep.join(map(str,[W/'pylib',LIB/'lib'])),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='1',YOLO_CONFIG_DIR=str(work/'ultra'),TORCH_HOME=str(LIB/'torch'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    for i,step in enumerate(steps,1):
        name,*par=step.split();where=logs/f'{i:02d}_{name}.txt';print(f'{i}/{len(steps)}',step,flush=True)
        with where.open('wb') as stream:
            code=subprocess.call([sys.executable,'-u','-B',str(root/'code'/(name+'.py')),*par],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if code:raise SystemExit('See '+str(where))
    print('结果目录',root/'results/distance',flush=True)
if __name__=='__main__':main()
