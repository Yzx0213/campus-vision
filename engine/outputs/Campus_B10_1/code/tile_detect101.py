"""Prepare six candidates without access to any sequence-1 evaluation outcomes."""
from tile_data101 import *
import tile_front101 as front
import distance_detect101 as old
import cv2
from detailfront101 import tracking,filtered
from src.evaluation.scout_gt import load_scout_mot_gt,load_scout_mot_gt_with_ignore
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from curve101 import exact
cv2.setNumThreads(1)
RULE=D/'design/tile_policy.json'
SEAL=T/'seal.json'
RAW=('base','stock','tile')
def blocks(stage):
    h=spec()
    if stage=='dev':
        for name in ['val','calibration']:
            yield from old.find_ids(old.spec(),name)
    elif stage=='test':
        for c in cameras(h):
            for s,p in h['test'].items():yield s,c,list(range(*p))
    else:raise ValueError(stage)
def boxfile(s,c,name):return B/f'detect/{s}_{c}_{name}.npz'
def grab(s,c,ids,i):
    if s in ['val','calibration']:return old.photo(2,c,ids[i])
    return cv2.imdecode(np.fromfile(pic(c,ids[i]),dtype=np.uint8),1)
def read(s,c,name,ids):
    with np.load(boxfile(s,c,name),allow_pickle=False) as z:
        assert z['ids'].tolist()==ids and str(z['source'])==sha(D/'code/tile_front101.py')
        return z['boxes'],float(z['seconds'])
def check_input(s,c,ids,meta):
    key=next(v['signature'] for v in meta['records'] if v['camera']==c and v['clip']==s)
    assert key==hashlib.sha256(''.join(sha(pic(c,i)) for i in ids).encode()).hexdigest()
    return key
def infer(stage,source):
    assert source in RAW and not SEAL.exists()
    if stage=='dev':
        if RULE.exists():raise RuntimeError('development closed')
        files=None
    else:
        validate();must(receipt,sha(T/'subset.json'));files=load(receipt);must(P,files['plan'])
    weight,size=front.weights(source);net=None
    code=sha(D/'code/tile_front101.py')
    for s,c,ids in blocks(stage):
        loc=boxfile(s,c,source)
        origin=sha(old.BASE/f's2_{c}.json') if files is None else check_input(s,c,ids,files)
        signature=sha(weight)+origin+code+str(size)+source
        if loc.exists():
            with np.load(loc,allow_pickle=False) as z:
                assert z['ids'].tolist()==ids and str(z['token'])==signature and str(z['source'])==code
            continue
        if source=='base' and files is None:
            orig=old.file_for(s,c,'far',size)
            with np.load(orig,allow_pickle=False) as z:
                assert str(z['signature'])==sha(weight)+sha(D/'code/detailfront101.py')+origin
            a,t=old.read_output(s,c,'far',size,ids)
        else:
            if net is None:net=front.network(weight,size)
            t0=time.monotonic();a=front.raw_pass(net,source,ids,lambda i:grab(s,c,ids,i))
            t=time.monotonic()-t0
        assert np.isfinite(a).all() and a.shape[1]==6 and np.all(np.diff(a[:,0])>=0)
        npz(loc,token=signature,source=code,boxes=a,seconds=round(t,3),ids=ids)
        print(stage,source,s,c,len(ids),len(a),round(t,2),flush=True)
def get(s,c,ids,method):
    parts=front.ARMS[method];f=boxfile(s,c,method)
    if len(parts)==1:return read(s,c,method,ids)
    token=sha(D/'code/tile_front101.py')+''.join(sha(boxfile(s,c,m)) for m in parts)
    if f.exists():
        with np.load(f,allow_pickle=False) as z:assert str(z['token'])==token
        return read(s,c,method,ids)
    if SEAL.exists():raise RuntimeError('prediction set locked')
    pairs=[read(s,c,m,ids) for m in parts];start=time.monotonic()
    a=front.fusion([q[0] for q in pairs],len(ids))
    t=round(sum(q[1] for q in pairs)+time.monotonic()-start,3)
    npz(f,token=token,source=sha(D/'code/tile_front101.py'),boxes=a,seconds=t,ids=ids)
    return a,t
def truth(seq,c,ids):
    p=DS/f'annotations/mot_format/sequence_{seq}/cam_{c}.txt'
    full=load_scout_mot_gt(p,source_frame_ids=ids)
    tall,small=load_scout_mot_gt_with_ignore(p,source_frame_ids=ids,ignore_below_h=50.)
    return full,tall,small
def detectscore(z,info,n):
    full,tall,small=info
    d=exact(z,full,None,n,op=.35)
    k=sum(map(len,small.values()))
    return dict(**d,small_gt=k,small_ap=exact(z,small,tall,n,op=.35)['AP50'] if k else None)
def tune():
    if RULE.exists() or SEAL.exists():raise RuntimeError('locked')
    r=[];updated=old.spec()['training']['small']
    for s,c,ids in blocks('dev'):
        gt=truth(2,c,ids)
        for method in front.ARMS:
            z,t=get(s,c,ids,method)
            item=dict(group='added' if c in updated else 'known',phase=s,camera=c,method=method,
               frames=len(ids),seconds=t,AP50=None,AP50_95=None,small_ap=None,small_gt=None,
               idf1=None,mota=None,switches=None,misses=None,false=None)
            if s=='val':
                scores=detectscore(z,gt,len(ids))
                for key in ('AP50','AP50_95','small_gt','small_ap'):item[key]=scores[key]
            else:
                p=B/f'calib/{s}_{c}_{method}.json'
                save(p,dict(tracklets=tracking(filtered(z),ids,c,'lenient')))
                v=evaluate_single_cam_mot(p,gt[0],num_frames=len(ids))
                item.update(idf1=v['IDF1'],mota=v['MOTA'],misses=v['FN'],false=v['FP'],switches=v['IDSW'])
            r.append(item)
        print('scored',s,c,flush=True)
    emit(T/'development_camera.csv',r)
    results=[]
    for method in front.ARMS:
        rows=[z for z in r if z['method']==method]
        def avg(k,group=None):
            nums=[z[k] for z in rows if z[k] is not None and (not group or z['group']==group)]
            return sum(nums)/len(nums) if nums else None
        def det(g):
            ap,ap95,small=[avg(k,g) for k in ('AP50','AP50_95','small_ap')]
            return .50*ap+.20*ap95+.30*(small if small is not None else ap)
        a=.80*det('added')+.20*det('known');b=avg('idf1');e=avg('mota')
        candidate=dict(method=method,added=avg('AP50','added'),known=avg('AP50','known'),small=avg('small_ap','added'),detection=a,idf1=b,mota=e,
            seconds=sum(z['seconds'] for z in rows),score=.60*a+.25*b+.15*e)
        results.append(candidate);print(candidate,flush=True)
    emit(T/'development.csv',results)
def validate():
    policy=load(RULE);must(P,policy['design'])
    for f,h in policy['sources'].items():must(D/f'code/{f}.py',h)
    for f,h in policy['development'].items():must(T/f,h)
    return policy
if __name__=='__main__':
    if sys.argv[1]=='tune':tune()
    else:infer(*sys.argv[1:])
