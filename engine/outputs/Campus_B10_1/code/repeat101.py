"""Six additional S1 periods. Do not load pedestrian identity labels in this file.
Each operation has a fresh interpreter. The post-hoc camera selection is documented
in design/replication.json. All choices and the analysis code are pinned before inference.
"""
from repeat_data101 import *
import cv2
import distance_detect101 as detector
import distance_link101 as link
from transfer_metrics101 import save_prediction
from detailfront101 import network,detection,HQFILE,POLICY
LOCK=D/'design/replication_policy.json';SEAL=RESULT/'seal.json'
ARMS=('old','far')
def blocks(info,subset='test'):
    if subset!='test':raise ValueError('no tuning here')
    h=info['holdout']
    for s,bounds in h['test'].items():
        for c in sum(h['pairs'].values(),[]):
            yield s,c,list(range(*bounds))
def photo(sequence,c,f):
    if sequence!=1:raise ValueError(sequence)
    a=cv2.imdecode(np.fromfile(image_path(c,f),dtype=np.uint8),1)
    if a is None or a.shape!=(1080,1920,3):raise ValueError((c,f))
    return a
def prepare():
    # Reuse the unmodified comparison code, using a separate image provider and cache.
    detector.BASE=BASE
    link.BASE=BASE;link.SEAL=SEAL;link.spec=spec;link.find_ids=blocks;link.photo=photo
def signatures():
    rec=load(RECEIPT);must(RESULT/'subset.json',sha(RECEIPT));must(PLAN,rec['plan'])
    indices={(r['clip'],r['camera']):r for r in rec['records']}
    assert len(indices)==24 and rec['count']==9760
    return indices
def lock():
    if LOCK.exists() or SEAL.exists():raise RuntimeError('Already locked')
    cfg=detector.check()
    a=spec();signs=signatures();must(D/'design/metric.json',a['saved']['metric'])
    must(R/'extension/summary.csv',a['saved']['extension']);must(R/'extension/pipeline.csv',a['saved']['extension_people'])
    for s,c,ids in blocks(a):
        row=signs[s,c]
        h=hashlib.sha256(''.join(sha(image_path(c,i)) for i in ids).encode()).hexdigest()
        assert h==row['signature'] and row['frames']==len(ids)
        assert not any(link.file_for(s,c,model,sz).exists() for model,sz in [('old',960),('far',cfg['side'])])
        print('checked',s,c,len(ids),flush=True)
    save(LOCK,dict(created=now(),choice=sha(POLICY),design=sha(PLAN),subset=sha(RECEIPT),
          original=sha(detector.OLD),trained=sha(HQFILE),arms={'old':960,'far':cfg['side']},
          scripts={n:sha(D/f'code/{n}.py') for n in ['repeat101','repeat_data101','repeat_score101','funnel101']},
          calendar='All periods are additional, no labels used for model adaptation. 20/21 is the replication. 13/14 is a diagnosis. Results remain separate from earlier tests.'))
def check():
    cfg=detector.check();a=load(LOCK)
    for path,field in [(PLAN,'design'),(POLICY,'choice'),(RECEIPT,'subset'),(detector.OLD,'original'),(HQFILE,'trained')]:must(path,a[field])
    for n,h in a['scripts'].items():must(D/f'code/{n}.py',h)
    return cfg
def run(arm):
    if SEAL.exists():raise RuntimeError('Already sealed')
    if arm not in ARMS:raise ValueError(arm)
    cfg=check();sz=960 if arm=='old' else cfg['side']
    weights=detector.OLD if arm=='old' else HQFILE
    net=None;signs=signatures()
    for s,c,ids in blocks(spec()):
        file=link.file_for(s,c,arm,sz);signature=sha(LOCK)+signs[s,c]['signature']
        if file.exists():
            with np.load(file,allow_pickle=False) as q:assert q['ids'].tolist()==ids and str(q['signature'])==signature
            continue
        if net is None:net=network(weights,sz)
        t=time.monotonic();a=detection(net,ids,lambda j:photo(1,c,ids[j]),sz)
        sec=round(time.monotonic()-t,3)
        npz(file,ids=ids,boxes=a,signature=signature,seconds=sec)
        print('REPEAT',arm,sz,s,c,len(ids),len(a),sec,flush=True)
def seal():
    if SEAL.exists():raise RuntimeError('Already sealed')
    cfg=check();link.check_spec(load(link.CONFIG))
    h=spec()['holdout'];signs=signatures()
    cameras=[];pairs=[]
    for s,c,ids in blocks(spec()):
        for arm in ARMS:
            side=960 if arm=='old' else cfg['side']
            file=link.file_for(s,c,arm,side)
            with np.load(file,allow_pickle=False) as q:
                assert q['ids'].tolist()==ids and str(q['signature'])==sha(LOCK)+signs[s,c]['signature']
            p=link.folder(arm,s,c);rec=load(p/'tracks.json')
            assert rec['policy']==sha(POLICY) and rec['source']==sha(file)
            for k in ['osnet','dino','mask','gait']:
                with np.load(p/f'{k}.npz',allow_pickle=False) as q:assert str(q['token'])==link.checked_digests(p,k)
            track={k:sha(p/k) for k in ['tracks.json','osnet.npz','dino.npz','gait.npz','mask.npz']}
            cameras.append(dict(clip=s,camera=c,arm=arm,side=side,boxes=sha(file),track=track))
    for s in h['test']:
        for sc,cams in h['pairs'].items():
            for arm in ARMS:
                groups=[link.inputs(link.folder(arm,s,c),c) for c in cams]
                keys,ranks,gates,avail,enabled=link.match(*[list(x) for x in zip(*groups)],cams,[calibrations(c) for c in cams],h['topology'][sc])
                f=link.rankfile(arm,s,sc)
                save_prediction(f,keys,ranks,gates,available=avail,enabled=np.asarray(enabled))
                pairs.append(dict(clip=s,scene=sc,arm=arm,sha256=sha(f),rows=list(map(len,keys))))
                print('sealed',s,sc,arm,pairs[-1]['rows'],flush=True)
    assert len(cameras)==48 and len(pairs)==24
    save(SEAL,dict(completed=now(),policy=sha(LOCK),cameras=cameras,pairs=pairs))
if __name__=='__main__':
    prepare()
    if sys.argv[1:] == ['lock']:lock()
    elif sys.argv[1:] == ['seal']:seal()
    elif sys.argv[1]=='detect':run(sys.argv[2])
    elif sys.argv[1] in ARMS and sys.argv[2] in ('osnet','dino','mask','gait'):
        check();link.run_front(*sys.argv[1:])
    else:raise SystemExit('lock | detect old/far | old/far osnet/dino/mask/gait | seal')
