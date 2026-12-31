"""Fifth study. Earlier material is frozen. Open unused times for one test only."""
from common101 import *
import gzip,tarfile,shutil,re,ctypes
P=D/'design/tiles.json'
B=W/'tiles';T=R/'tiles';receipt=B/'complete.json'
def camera_groups():
    groups=load(D/'design/distance.json')['holdout']['pairs']
    pairs={k:groups[k] for k in ('new34','new67','sibling','oblique')}
    pairs['road20']=load(D/'design/replication.json')['holdout']['pairs']['road20']
    used=set()
    for name in ['split','extension_split','distance','replication']:
        used.update(sum(load(D/f'design/{name}.json')['holdout']['pairs'].values(),[]))
    cfg=load(D/'design/distance.json')['training']
    used.update(cfg['original']+cfg['small'])
    return sorted(set(range(25))-used),pairs
def register():
    if P.exists():raise RuntimeError('Already registered')
    x,p=camera_groups();assert x==[1,5,22]
    spans={'V1':[2000,2200],'V2':[7980,8180],'V3':[9050,9250]}
    used=[load(SPLIT)['holdout']['bootstrap']]
    for key in ['split','extension_split','distance','replication']:
        used.extend(load(D/f'design/{key}.json')['holdout']['test'].values())
    for a,b in spans.values():
        assert all(b+30<=i or a>=j+30 for i,j in used)
        used.append([a,b])
    save(P,dict(created=now(),reason='Further study prompted by weak detection on small people. All previous studies kept intact. Same campus and sequence; not necessarily different pedestrians.',
        holdout=dict(sequence=1,unseen=x,pairs=p,test=spans),
        groups='Primary: all three remaining cameras outside prior evaluation and both detector adaptation camera lists. Secondary: five pairs from previous S1 tests outside the ten fine-tuning cameras, different times. Report separately. No earlier-S1 pooled number.',
        candidates='Base = far 1280. Tile = four overlapping 1088 x 640 corner crops, far 1280 on each crop, retain box centers in their ownership quadrants. Generic = stock 1920. Compare base, tile and generic alone; base+tile, base+generic and all three via confidence-aware fusion. One alternative is chosen using sequence 2 only. The test may contain additional single-scale controls, never choose a model from them.',
        choice='Same 488 S2 validation images and 640 S2 tracking calibration frames as distance. Equal camera means within each detection group. Detection score = .50 all AP50 + .20 all AP50:95 + .30 small AP50, skipping empty small groups. Weight new 6 / old 4 as .8 / .2. Combine .6 detection, .25 tracking IDF1 and .15 MOTA. Among non-base options within .002 of the highest alternative score select lowest mean inference time. No tracking retuning. S2 eligibility for optional integration requires score gain >= .005 and calibration IDF1 loss <= .005. No silent default change.',
        primary='AP50 all boxes, threshold .001, equal weight per camera and period; three new cameras, selected alternative minus far at 1280. Report each camera and all available periods. Auxiliary: AP50:95, small AP50 (<50px), IDF1, MOTA, switches and true 5s continuity.',
        secondary='Separate ten-camera test, same procedures. Compare fixed OSNet cosine with the same frozen B8 lenient tracker, both sides eligible only at .30 (sensitivity .50) and actual hits over all jointly present person-periods. No gait adjustment, no camera calibration and no tuning on these held-out outcomes. Score a hit when at least one direction selects the correct counterpart. Optional use only if unseen-three AP50 improves, and on the other ten IDF1 and actual recovered people both do not decrease.',
        frozen={f:sha(D/f'design/{f}.json') for f in ['split','extension_split','replication','distance','distance_policy','generic_detector']},
        prior={f:sha(R/f) for f in ['distance/summary.csv' if (R/'distance/summary.csv').exists() else 'distance/detection.csv','distance/pipeline.csv','repeat/pipeline.csv']},script=sha(Path(__file__))))
def spec():
    a=load(P);must(Path(__file__),a['script'])
    for f,h in a['frozen'].items():must(D/f'design/{f}.json',h)
    for f,h in a['prior'].items():must(R/f,h)
    return a['holdout']
def cameras(cfg):return cfg['unseen']+sum(cfg['pairs'].values(),[])
def pic(c,i):return B/f'frames/cam_{c}/image_{i}.jpg'
def collect():
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    cfg=spec();ids={i for v in cfg['test'].values() for i in range(*v)};cams=cameras(cfg)
    count=len(ids)*len(cams)
    assert count==7800 and len(set(cams))==13 and not receipt.exists()
    for c in cams:pic(c,0).parent.mkdir(parents=True,exist_ok=True)
    source=Path(os.getenv('B101_TAR','F:/CV_Project/Datasets/scout.tar.gz'))
    pattern=re.compile(r'(?:^|/)images/sequence_1/(?:cam_|camera_)([0-9]+)/(?:image_|frame_)?([0-9]+)\.(?:jpg|jpeg|png)$',re.I)
    elapsed=stamp=time.monotonic();seen={};size=0
    with source.open('rb',buffering=2097152) as raw,gzip.GzipFile(fileobj=raw) as g,tarfile.open(fileobj=g,mode='r|',bufsize=1048576) as tar:
        for a in tar:
            if len(tar.members)>256:tar.members.clear()
            if time.monotonic()-stamp>60:
                stamp=time.monotonic()
                print('tiles',round(stamp-elapsed),round(raw.tell()/1.e9,2),'GB',len(seen),round(size/1.e9,2),'GB on disk',flush=True)
            if not a.isfile():continue
            q=pattern.search(a.name)
            if not q:continue
            c,f=map(int,q.groups())
            if c not in cams or f not in ids:continue
            if (c,f) in seen or not 1000<a.size<12000000:raise ValueError('Unexpected frame')
            if len(seen)%40==0 and shutil.disk_usage(B).free<7*1024**3:raise RuntimeError('storage reserve')
            img=tar.extractfile(a).read()
            assert len(img)==a.size and img.startswith(b'\xff\xd8')
            file=pic(c,f);h=hashlib.sha256(img).hexdigest()
            if not file.exists():file.write_bytes(img)
            must(file,h);seen[c,f]=h;size+=a.size
            if len(seen)==count:break
    assert len(seen)==count
    records=[]
    for tag,interval in cfg['test'].items():
        for c in cams:
            joined=''.join(seen[c,i] for i in range(*interval))
            records.append(dict(clip=tag,camera=c,frames=interval[1]-interval[0],signature=hashlib.sha256(joined.encode()).hexdigest()))
    save(receipt,dict(completed=now(),count=count,bytes=size,plan=sha(P),records=records))
    save(T/'subset.json',load(receipt));must(T/'subset.json',sha(receipt))
    print('Verified tile input',count,size,now(),flush=True)
if __name__=='__main__':
    if 'register' in sys.argv:register()
    if 'collect' in sys.argv:collect()
