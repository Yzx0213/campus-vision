"""Follow-up on small pedestrian boxes. Sample by a written schedule, not by predictions."""
from common101 import *
from collections import Counter
import re,gzip,tarfile,shutil,ctypes
BASE=W/'distance';BASE.mkdir(exist_ok=True,parents=True)
PLAN=D/'design/distance.json'
INPUT=BASE/'frames'
RECEIPT=BASE/'complete.json'
RESULT=R/'distance'
def declare():
    if PLAN.exists() or (R/'extension_seal.json').exists():raise RuntimeError('Do not replace a committed study')
    times={'D1':[3200,3560],'D2':[6400,6760],'D3':[9280,9640]}
    pairs={'plaza':[23,24],'corridor':[12,15],'new34':[3,4],'new67':[6,7],'sibling':[9,10],'oblique':[18,19]}
    holdout={'sequence':1,'test':times,'pairs':pairs}
    a=load(SPLIT)['holdout'];b=load(D/'design/extension_split.json')['holdout']
    prior=[a['bootstrap'],*a['test'].values(),*b['test'].values()]
    assert all(d<=x or c>=y for c,d in times.values() for x,y in prior)
    training=dict(sequence=2,small=[0,2,8,11,14,16],original=[12,15,23,24],
        small_train=[[100,4200,32],[4620,8200,32]],small_val=[[8800,9400,18],[9880,10480,18]],
        original_train=[[20,956,32],[4480,6720,40]],original_val={str(k):[[1200,1800,30]] if k<20 else [[3000,3600,30]] for k in [12,15,23,24]},
        calibration=[0,2,8,14],calibration_range=[10700,10860])
    assert not set(training['small'])&set(sum(pairs.values(),[]))
    save(PLAN,dict(created=now(),origin='Follow-up after seeing the original S1A-D result. It is an additional evaluation, not part of the primary analysis. The original plans are left in effect.',
      hypothesis='Underrepresentation of small pedestrians in the four B7 training views is a bottleneck. Compare the same B7 detector at 960 vs an increased input size, then specialize for small people using only sequence 2 and compare at matched size.',
      training=training,holdout=holdout,
      scopes={'known':['plaza','corridor'],'distant':['new34','new67'],'other':['sibling','oblique'],'unseen':['new34','new67','sibling','oblique'],'overall':list(pairs)},
      endpoints='Primary outcome is camera-by-period macro AP50 on ALL valid boxes in eight project-held-out cameras. Also report AP50:95, heights, B8 tracking IDF1, MOTA, switches, five-second continuity, and successful retrieval as a fraction of all jointly present people. Conditional Rank-1 does not compare the same queries when the detector changes.',
      identification='Comparison uses the fixed B8 tracker and OSNet as common downstream references. Additional adaptation, if performed, must be fixed from sequence 2 before evaluation. Never tune using results on D1-D3. Keep the four familiar views separate.',
      transfer='The four far views had disappointing results on different periods in the primary. Four further cameras from the supplementary study are evaluated on new times. None of the eight are used for detection training. Sequence-2 small cameras 8,11,14,16 also occur in the separately frozen earlier supplementary experiment, whose weights never change.',
      image_sizes='Original B7 960, higher resolution chosen on sequence 2 among 1280, 1536 and 1920 subject to memory, new fine-tune compared with B7 at the same higher resolution. A same-resolution 960 cross-check should be included if feasible.',
      original_detector=sha(PRE/'weights/campus_b7m.pt'),code=sha(Path(__file__))))
def spec():
    z=load(PLAN);must(Path(__file__),z['code']);must(PRE/'weights/campus_b7m.pt',z['original_detector'])
    return z
def requested(info):
    tr=info['training'];plan={}
    for kind in ['small','original']:
        for c in tr[kind]:
            a=tr[kind+'_val']
            f1=sum([list(range(*b)) for b in tr[kind+'_train']],[])
            f2=sum([list(range(*b)) for b in (a if kind=='small' else a[str(c)])],[])
            u={f:'train' for f in f1};u.update({f:'val' for f in f2})
            extra=list(range(*tr['calibration_range'])) if c in tr['calibration'] else []
            u.update({f:'calibration' for f in extra})
            assert len(u)==len(f1)+len(f2)+len(extra)
            plan[2,c]=u
    h=info['holdout']
    for c in sum(h['pairs'].values(),[]):
        plan[1,c]={i:s for s,p in h['test'].items() for i in range(*p)}
        assert len(plan[1,c])==1080
    return plan
def image_path(seq,c,f):
    return INPUT/f's{seq}'/f'cam_{c}'/f'image_{f}.jpg'
def signed(file,data):
    if not 1000<len(data)<12_000_000 or not data.startswith(b'\xff\xd8'):raise ValueError('image contents')
    h=hashlib.sha256(data).hexdigest()
    if file.exists():must(file,h)
    else:
        out=file.with_suffix('.writing'+str(os.getpid()))
        with out.open('xb') as f:f.write(data)
        out.replace(file)
    return h
def collect():
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    info=spec();plan=requested(info)
    if RECEIPT.exists():raise RuntimeError('Already extracted')
    train=info['training']
    for s,c in plan:
        x=image_path(s,c,0).parent;x.mkdir(parents=True,exist_ok=True)
        if INPUT.resolve() not in x.resolve().parents:raise RuntimeError('destination')
    digests={};length=0;beg=time.monotonic()
    counts=Counter();expected=sum(map(len,plan.values()))
    print('DISTANCE',expected,Counter(t for a in plan.values() for t in a.values()),flush=True)
    def accept(s,c,f,buf):
        nonlocal length
        key=s,c,f
        if key in digests:raise ValueError('duplicate')
        if len(digests)%40==0 and shutil.disk_usage(INPUT).free<12*1024**3:raise RuntimeError('space headroom')
        digests[key]=signed(image_path(s,c,f),buf)
        length+=len(buf);counts[s,c]+=1
        if counts[s,c]==len(plan[s,c]):
            rec=dict(sequence=s,camera=c,n=len(plan[s,c]),sha256=hashlib.sha256(''.join(digests[s,c,t] for t in sorted(plan[s,c])).encode()).hexdigest())
            save(BASE/f's{s}_{c}.json',rec)
            print('READY',s,c,len(digests),round(length/1.e9,2),flush=True)
    for c in train['original']:
        for f in plan[2,c]:accept(2,c,f,(DS/f'images/sequence_2/cam_{c}/image_{f}.jpg').read_bytes())
    rg=re.compile(r'(?:^|/)images/sequence_([12])/(?:cam_|camera_)([0-9]+)/(?:image_|frame_)?([0-9]+)\.(?:jpg|jpeg|png)$',re.I)
    file=Path(os.getenv('B101_TAR','F:/CV_Project/Datasets/scout.tar.gz'))
    stamp=beg
    with file.open('rb',buffering=2097152) as raw,gzip.GzipFile(fileobj=raw) as g,tarfile.open(fileobj=g,mode='r|',bufsize=1048576) as archive:
        for a in archive:
            if len(archive.members)>256:archive.members.clear()
            if not a.isfile():continue
            if time.monotonic()-stamp>45:
                stamp=time.monotonic()
                print('scan',round(stamp-beg),round(raw.tell()/1.e9,2),'GB','selected',len(digests),'saved',round(length/1.e9,2),flush=True)
            mat=rg.search(a.name)
            if not mat:continue
            s,c,f=map(int,mat.groups())
            if s==2 and c in train['original']:continue
            if (s,c) not in plan or f not in plan[s,c]:continue
            if not 1000<a.size<12_000_000:raise ValueError('invalid file size')
            buf=archive.extractfile(a).read()
            if len(buf)!=a.size:raise ValueError('truncated image')
            accept(s,c,f,buf)
            if len(digests)==expected:break
    assert len(digests)==expected,(len(digests),expected,counts)
    save(RECEIPT,dict(created=now(),protocol=sha(PLAN),frames=len(digests),bytes=length,seconds=round(time.monotonic()-beg,2),
        groups=[load(BASE/f's{s}_{c}.json') for s,c in plan]))
    print('COMPLETE DISTANCE',len(digests),length,flush=True)
def verify(sequence):
    z=spec();plan=requested(z)
    for (s,c),frames in plan.items():
        if s!=sequence:continue
        h=hashlib.sha256(''.join(sha(image_path(s,c,t)) for t in sorted(frames)).encode()).hexdigest()
        assert h==load(BASE/f's{s}_{c}.json')['sha256']
    print('Verified sequence',sequence,sum(len(f) for (s,c),f in plan.items() if s==sequence),flush=True)
if __name__=='__main__':
    if '--register' in sys.argv:declare()
    if '--collect' in sys.argv:collect()
    if '--verify' in sys.argv:verify(1);verify(2)
