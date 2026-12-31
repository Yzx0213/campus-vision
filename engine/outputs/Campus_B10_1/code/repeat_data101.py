"""Diagnostic replication after the six extra-camera pairs had been scored."""
from common101 import *
import re,gzip,tarfile,shutil,ctypes
PLAN=D/'design/replication.json';BASE=W/'repeat';RESULT=R/'repeat'
INPUT=BASE/'frames';RECEIPT=BASE/'complete.json'
def declare():
    if PLAN.exists():raise RuntimeError('Already registered')
    assert (R/'extension/summary.csv').exists() and not (R/'distance/seal.json').exists()
    # All intervals are disjoint from all sets used by earlier evaluations.
    clips={f'R{k+1}':t for k,t in enumerate([(80,400),(800,1160),(3600,4160),(6000,6360),(6800,7160),(9680,10160)])}
    a=load(SPLIT)['holdout'];b=load(D/'design/extension_split.json')['holdout']
    d=load(D/'design/distance.json')['holdout'];pairs={'road20':[20,21],'turn13':[13,14]}
    prior=[a['bootstrap'],*a['test'].values(),*b['test'].values(),*d['test'].values()]
    assert all(y<=c or x>=q for x,y in clips.values() for c,q in prior)
    assert all(pairs[k]==b['pairs'][k] for k in pairs)
    tr=load(D/'design/distance.json')['training']
    assert set(sum(pairs.values(),[]))&set(tr['original']+tr['small'])=={14}
    save(PLAN,dict(created=now(),origin='Post-hoc choice of two pairs. Results of the original extension and small-object study may not be pooled with this diagnostic. No new fitting.',
         rationale='20/21 accounted for six of the seven additional hits in the prior extension. 13/14 had 66 jointly present person-periods but no eligible queries. The tests below are locked before viewing labels on the new times.',
         holdout=dict(sequence=1,test=clips,pairs=pairs,topology={k:b['topology'][k] for k in pairs}),
         primary='20/21 under original B7 and B8: original routed+ordered multi-window 320 gait vs routed on exactly the same eligible queries at .30 support. Confirm at .50, compare still and five shuffles. Count wins/losses and per-segment changes. Repeated people possible, cluster by SCOUT identifier.',
         secondary='13/14: count jointly present person-periods that map to both sides before and after detector change. Camera 14 is used by the new model in sequence 2. This is a partial adaptation check, not an unseen pair. Neither 20 nor 21 was used to fit any detector. Report height opportunities, tracking and unconditional first-hit counts even if there are no eligible ranking queries. No selection on any of the new times.',
         optional='Frozen learned weights with part-based gait will also be reported on the independent distance periods as a secondary comparison. These weights were learned only on the original sequence-2 training subset, before either earlier test was scored.',
         saved={'extension':sha(R/'extension/summary.csv'),'extension_people':sha(R/'extension/pipeline.csv'),'metric':sha(D/'design/metric.json'),
                'code':sha(Path(__file__))}))
def spec():
    obj=load(PLAN);must(Path(__file__),obj['saved']['code']);return obj
def image_path(c,f):return INPUT/f'cam_{c}/image_{f}.jpg'
def collect():
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    cfg=spec()['holdout'];expected={f for v in cfg['test'].values() for f in range(*v)}
    cams=sum(cfg['pairs'].values(),[]);count=len(expected)*len(cams)
    assert count==9760
    if RECEIPT.exists():raise RuntimeError('Already collected')
    for c in cams:image_path(c,0).parent.mkdir(parents=True,exist_ok=True)
    elapsed=time.monotonic();stamp=elapsed;seen={};size=0
    file=Path(os.getenv('B101_TAR','F:/CV_Project/Datasets/scout.tar.gz'))
    pattern=re.compile(r'(?:^|/)images/sequence_1/(?:cam_|camera_)([0-9]+)/(?:image_|frame_)?([0-9]+)\.(?:jpg|jpeg|png)$',re.I)
    with file.open('rb',buffering=2097152) as raw,gzip.GzipFile(fileobj=raw) as g,tarfile.open(fileobj=g,mode='r|',bufsize=1048576) as tar:
        for a in tar:
            if len(tar.members)>256:tar.members.clear()
            if time.monotonic()-stamp>75:
                stamp=time.monotonic()
                print('REPEAT',round(stamp-elapsed),round(raw.tell()/1.e9,2),'GB',len(seen),round(size/1e9,2),'written GB',flush=True)
            if not a.isfile():continue
            q=pattern.search(a.name)
            if not q:continue
            c,f=map(int,q.groups())
            if c not in cams or f not in expected:continue
            if (c,f) in seen or not 1000<a.size<12000000:raise ValueError('Unexpected frame')
            if len(seen)%40==0 and shutil.disk_usage(INPUT).free<8*1024**3:raise RuntimeError('storage reserve')
            buf=tar.extractfile(a).read()
            assert len(buf)==a.size and buf.startswith(b'\xff\xd8')
            file=image_path(c,f);h=hashlib.sha256(buf).hexdigest()
            if not file.exists():file.write_bytes(buf)
            must(file,h);seen[c,f]=h;size+=a.size
            if len(seen)==count:break
    assert len(seen)==count
    manifest=[]
    for name,t in cfg['test'].items():
        for c in cams:
            h=''.join(seen[c,i] for i in range(*t))
            manifest.append(dict(clip=name,camera=c,frames=t[1]-t[0],signature=hashlib.sha256(h.encode()).hexdigest()))
    save(RECEIPT,dict(completed=now(),count=len(seen),bytes=size,plan=sha(PLAN),records=manifest))
    save(RESULT/'subset.json',load(RECEIPT));must(RESULT/'subset.json',sha(RECEIPT))
    print('Verified repeat frames',len(seen),size,now(),flush=True)
if __name__=='__main__':
    if '--register' in sys.argv:declare()
    if '--collect' in sys.argv:collect()
