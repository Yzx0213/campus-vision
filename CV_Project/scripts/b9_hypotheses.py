"""Generate forward and reverse association hypotheses. Calibration and tracker inputs are identical across comparisons."""
from b9_common import *
from b8_calibrate import calibrate,boxes,load_calibrated
from b8_tracker import run_byte,predict
from src.tracking.continuous import to_arrays,records
from src.tracking.offline_refine import iou

CFG=load(B/'tracking_lock.json')['config']
FRONT={'open':dict(mix=.53,box=.75,high=.38,low=.12,birth=.49,mem=34,match=.85),
       'loose':dict(mix=.62,box=.82,high=.28,low=.095,birth=.385,mem=26,match=.84),
       'moderate':dict(mix=.33,box=.65,high=.47,low=.16,birth=.58,mem=45,match=.85)}
def calibrate_input(c,s):
    if s not in BLIND:return load_calibrated(c,s,'cal2')
    a=dets(c,s);dest=CACHE/f'cal_{s}_{c}.npz'
    if dest.exists():
        with np.load(dest) as d:
            assert matrix_hash(a)==str(d['key']) and str(d['model'])==sha(B/'cal2.json')
            return a,d['p'],d['z']
    p,z=calibrate(a,len(seq(c,s)),c,load(B/'cal2.json'))
    tmp=dest.with_suffix(f'.{os.getpid()}.npz')
    np.savez_compressed(tmp,key=matrix_hash(a),model=sha(B/'cal2.json'),p=p,z=z)
    tmp.replace(dest)
    return a,p,z

def run_pass(x,ids,c,prm,reverse=False):
    data=boxes(*x,prm['mix'],prm['box'])
    order=ids
    if reverse:
        order=ids[::-1]
        data[:,0]=len(ids)-1-data[:,0]
        data=data[np.argsort(data[:,0],kind='stable')]
    tracks=run_byte(data,order,c,dict(track_high_thresh=prm['high'],track_low_thresh=prm['low'],new_track_thresh=prm['birth'],
        match_thresh=prm['match'],min_track_frames=3,track_buffer=prm['mem'],fuse_score=True))
    if reverse:
        for t in tracks:
            t['observations'].reverse()
            for o in t['observations']:o['frame_idx']=len(ids)-o['frame_idx']-1
    return tracks

def cached(c,s,family,rev=False,x=None):
    folder=CACHE/'front';folder.mkdir(exist_ok=True)
    if family=='base':
        p=lastfile(c,s,'B8')
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            if x is None:x=calibrate_input(c,s)
            out=predict(x,seq(c,s),c,CFG,None)
            dump(p,dict(tracklets=out,stats=dict(detector_input=matrix_hash(x[0]),processed_frames=len(seq(c,s)),model='B8')))
        return load(p)['tracklets']
    prm=FRONT[family]
    path=folder/f'{family}_{int(rev)}_{s}_{c}.json'
    if path.exists():
        obj=load(path)
        if obj['params']==prm and obj['source']==sha(detpath(c,s)):return obj['tracks']
    if x is None:x=calibrate_input(c,s)
    out=run_pass(x,seq(c,s),c,prm,rev)
    dump(path,dict(source=sha(detpath(c,s)),params=prm,tracks=out))
    return out

def prepare(parts,modes):
    for s in parts:
        for c in [15,12,23,24]:
            begin=time.monotonic()
            x=calibrate_input(c,s)
            for tag in modes:
                tracks=cached(c,s,tag.strip('-'),tag.endswith('-'),x)
            print(s,c,','.join(modes),round(time.monotonic()-begin,2),flush=True)
    print('FRONT READY',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parts',nargs='+',default=['val','fit','dev'])
    p.add_argument('--modes',nargs='+',default=['base','open','open-','loose','moderate'])
    args=p.parse_args()
    prepare(args.parts,args.modes)