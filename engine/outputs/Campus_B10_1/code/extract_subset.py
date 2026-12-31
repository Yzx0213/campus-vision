"""Stream only the declared SCOUT frames to the local team scratch area, never archive-supplied paths."""
import json,re,gzip,tarfile,shutil,os,time,sys,hashlib,ctypes
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parents[1]
W=Path(os.environ.get('B101_WORK',D.parents[1]/'work/b101'))
S=D/'design/split.json'
folder=W/'extracted'
def receipt(fn,content):
    q=fn.with_suffix('.partial')
    q.write_text(json.dumps(content,indent=2),encoding='utf-8')
    q.replace(fn)
def main():
    file=Path(os.environ.get('B101_TAR','F:/CV_Project/Datasets/scout.tar.gz'))
    plan=json.loads(S.read_bytes())['holdout']
    assert plan['sequence']==1
    cams=sorted({i for a in plan['pairs'].values() for i in a})
    batches={'boot':plan['bootstrap'],**plan['test']}
    idx={i:k for k,(a,b) in batches.items() for i in range(a,b)}
    assert len(idx)==sum(b-a for a,b in batches.values())
    counts=Counter();chk={};sz=0
    for c in cams:
        d=folder/f'cam_{c}';d.mkdir(exist_ok=True,parents=True)
        assert d.resolve().parent==folder.resolve() and not d.is_symlink()
    expected=len(cams)*len(idx)
    started=time.monotonic();last=started;reports={};groups=set()
    pattern=re.compile(r'(?:^|/)images/sequence_1/(?:cam_|camera_)([0-9]+)/(?:image_|frame_)?([0-9]+)\.(?:jpg|jpeg|png)$',re.I)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with file.open('rb',buffering=2097152) as raw,gzip.GzipFile(fileobj=raw) as g,tarfile.open(fileobj=g,mode='r|',bufsize=1048576) as tar:
        for m in tar:
            if len(tar.members)>256:tar.members.clear()
            if not m.isfile():continue
            name=m.name
            if time.monotonic()-last>20:
                last=time.monotonic()
                print('sec',round(last-started),'input_GB',round(raw.tell()/1e9,2),'selected',len(chk),'of',expected,'saved_GB',round(sz/1e9,2),'section','/'.join(name.split('/')[:4]),flush=True)
            if 'images/sequence_1/' not in name:continue
            group=name.rsplit('/',1)[0]
            if group not in groups:
                print('section',group,'sample',name.rsplit('/',1)[1],flush=True);groups.add(group)
            mat=pattern.search(name)
            if not mat:continue
            c,f=map(int,mat.groups())
            if c not in cams or f not in idx:continue
            if (c,f) in chk:raise ValueError('duplicate selected image')
            if not 1000<m.size<12_000_000:raise ValueError('invalid image size')
            if len(chk)%80==0 and shutil.disk_usage(folder).free<18*1024**3:raise RuntimeError('workspace free space too low')
            buf=tar.extractfile(m).read()
            if len(buf)!=m.size or not buf.startswith(b'\xff\xd8'):raise ValueError('expected JPEG')
            dst=folder/f'cam_{c}'/f'image_{f}.jpg'
            h=hashlib.sha256(buf).hexdigest()
            if dst.exists():
                if dst.is_symlink() or hashlib.sha256(dst.read_bytes()).hexdigest()!=h:raise ValueError('conflicting existing content')
            else:
                tmp=dst.with_suffix('.jpg.writing')
                with tmp.open('xb') as out:out.write(buf)
                tmp.replace(dst)
            sz+=len(buf);chk[c,f]=h;batch=idx[f];counts[c,batch]+=1
            a,b=batches[batch]
            if counts[c,batch]==b-a:
                rec=dict(cam=c,block=batch,n=b-a,sha256=hashlib.sha256(''.join(chk[c,i] for i in range(a,b)).encode()).hexdigest())
                reports[f'{batch}_{c}']=rec
                receipt(folder/f'{batch}_{c}.json',rec)
                print('READY',c,batch,len(chk),round(sz/1e9,2),flush=True)
            if len(chk)==expected:break
        assert len(chk)==expected,(len(chk),expected,counts)
        receipt(W/'extract_status.json',dict(sha256=hashlib.sha256(S.read_bytes()).hexdigest(),seconds=round(time.monotonic()-started,2),scanned=raw.tell(),selected=len(chk),bytes=sz,groups=reports))
    print('COMPLETE',len(chk),sz,flush=True)
if __name__=='__main__':main()
