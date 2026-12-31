"""No identity labels here. Every checkpoint sees the exact same sets of real and transformed silhouettes."""
from probe_models import *
from features10 import controls
import cv2
from collections import defaultdict
STAGES=('dev','fit')+TEST
CONDITIONS=('full','still','shuffle0','shuffle1','shuffle2','shuffle3','shuffle4','stride0','stride1','middle','duplicate','coarse')
def masks(s,c):
    for retry in (0,1):
        if retry and s not in TEST:continue
        p=mask_path('B8',s,c) if not retry else SBOX/f'alt_B8_{s}_{c}.npz'
        with np.load(p,allow_pickle=False) as data:
            for key,ok,frames,sil in zip(data['keys'],data['gate'],data['frames'],data['sil']):
                if ok:
                    f=frames[frames>=0]
                    assert len(f)>=24 and np.diff(f).max()<=2
                    yield retry,str(key),f,sil[:len(f)]
def variants(arr,track):
    k=len(arr)//2;start=(len(arr)-k)//2
    coarse=np.stack([cv2.resize(cv2.resize(x,(22,32),interpolation=cv2.INTER_AREA),(44,64),interpolation=cv2.INTER_LINEAR) for x in arr])
    y=[*controls(arr,track),arr[:2*k:2],arr[1:2*k:2],arr[start:start+k],np.repeat(arr,2,axis=0),coarse]
    assert len(y)==len(CONDITIONS) and all(len(t)==k for t in y[7:10])
    return y
def run():
    validate_release();reg=init_code()
    entries=[];bins=defaultdict(list);ref={};counts=[];sigs={}
    for s in STAGES:
        for c in PAIRS['plaza']:
            with np.load(vector_path('B8',s,c),allow_pickle=False) as z:expected=dict(zip(z['keys'],z['z']))
            seen=set()
            for retry,key,frames,it in masks(s,c):
                assert key not in seen;seen.add(key)
                idx=len(entries);entries.append((s,c,retry,key))
                if not retry:ref[idx]=expected[key]
                arrs=variants(it,f'{slot("B8",s,c)}/{key}')
                for j,arr in enumerate(arrs):bins[len(arr)].append((idx,j,arr))
                k=len(frames)//2;start=(len(frames)-k)//2
                tags=dict(full=frames,stride0=frames[:2*k:2],stride1=frames[1:2*k:2],middle=frames[start:start+k])
                for name,ts in tags.items():
                    counts.append(dict(part=s,camera=c,retry=retry,condition=name,frames=len(ts),
                        span_frames=int(ts[-1]-ts[0]+1),effective_hz=round(float(10*(len(ts)-1)/(ts[-1]-ts[0])),6)))
            assert set(expected).issubset(seen)
    assert len(set(entries))==len(entries)==157 and len(ref)==140
    savecsv(EVID/'sampling.csv',counts)
    dump(EVID/'input_lock.json',dict(created=stamp(),design=sha(ADIR/'design.json'),code={p.name:sha(p) for p in ADIR.joinpath('code').glob('*.py')},
         original=sha(TEN/'MANIFEST.json'),models=sha(EVID/'official_weights.json'),masks={p.name:sha(p) for pat in ('sil*','alt*') for p in sorted(SBOX.glob(pat))}))
    time_rows=[]
    for code in ORDER:
        model,_=load_model(code,reg);start=time.monotonic()
        vec=np.full((len(entries),len(CONDITIONS),256,16),np.nan,dtype='float32')
        for length,task in sorted(bins.items()):
            bs=min(16,400//length)
            for j in range(0,len(task),bs):
                items=task[j:j+bs];res=embed(model,np.stack([v for ii,jj,v in items]))
                for (ii,jj,_),val in zip(items,res):vec[ii,jj]=val
        assert np.isfinite(vec).all()
        delta=max(float(np.max(np.abs(vec[i,:7]-t))) for i,t in ref.items()) if code=='deep_g3' else None
        if delta is not None:assert delta<.002,delta
        inv=float(np.max(np.abs(vec[:,2:7]-vec[:,0:1])))
        dst=SBOX/('study_'+code+'.npz')
        np.savez(dst,entries=np.array(entries),features=vec,conditions=np.array(CONDITIONS))
        time_rows.append(dict(model=code,all_windows=len(vec),variants=len(CONDITIONS),seconds=round(time.monotonic()-start,3),
                              max_ref_diff=delta,shuffle_max_feature_difference=inv,fp='float32',sha256=sha(dst)))
        savecsv(EVID/'feature_checks.csv',time_rows)
        print('OK',time_rows[-1],flush=True);del model,vec;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run()
