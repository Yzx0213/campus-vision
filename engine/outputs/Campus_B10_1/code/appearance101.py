"""Optional frozen self-supervised appearance branch with robust multi-frame body pooling."""
from common101 import *
sys.path.insert(0,str(W/'pylib'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['USE_TF']='0'
import cv2,argparse,torch
from quality101 import crowd_map
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
def model():
    from transformers import Dinov2Model
    for k,h in load(D/'design/dino.json')['files'].items():must(W/'dino'/k,h)
    net,info=Dinov2Model.from_pretrained(str(W/'dino'),use_safetensors=True,local_files_only=True,
                  output_loading_info=True,attn_implementation='sdpa')
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError(info)
    return net.eval().requires_grad_(False).to('cuda')
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
@torch.inference_mode()
def network(net,bgr):
    frames=torch.tensor(np.stack(bgr),device='cuda').permute(0,3,1,2).float().div_(255)
    mu=frames.new_tensor([.485,.456,.406])[None,:,None,None]
    sd=frames.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.float16):
        feat=net(pixel_values=(frames-mu)/sd).last_hidden_state.float()
    patches=feat[:,1:].reshape(len(bgr),16,8,384)
    panels=[feat[:,0],patches[:,1:15,1:7].mean((1,2)),
          patches[:,3:8,2:6].mean((1,2)),patches[:,8:13,2:6].mean((1,2)),patches[:,12:15,1:7].mean((1,2))]
    result=unit(torch.stack(panels,dim=1).cpu().numpy())
    if not np.isfinite(result).all():raise RuntimeError('nonfinite transformer')
    return result
def tasks_for(items,c):
    work=defaultdict(list);occ=crowd_map(items)
    pri=load(TEN/'results/projected_box_dev.json')
    dx={row['camera']:row['dx'][1] for row in pri}.get(c,0.)
    for key,t in items.items():
        obs=[r for r in t['observations'] if not r.get('interpolated',False)]
        if not obs:continue
        groups=np.array_split(np.arange(len(obs)),min(9,max(2,int(len(obs)/10.)),len(obs)))
        for group in groups:
            best=None
            for i in group:
                o=obs[i];fr=o['source_frame'];l,y,r,b=o['bbox_xyxy'];w=r-l;h=b-y
                if h<32 or w<13:continue
                cen=(l+r)*.5+dx*w*.60
                width=min(1.02*w,max(.45*h,.68*w))
                box=(max(0,round(cen-.5*width)),max(0,round(y)),min(1920,round(cen+.5*width)),min(1080,round(b)))
                if box[0]>=box[2] or box[1]>=box[3]:continue
                edge=1. if min(l,y,1920-r,1080-b)>2 else .55
                score=(.18+.82*float(o['conf']))*min(1.1,h/120)**.5*edge*max(.12,1-.9*occ[key].get(fr,0))
                if best is None or score>best[0]:best=(score,fr,box)
            if best:
                q,fr,box=best;work[fr].append((key,box,q))
    return work
def extract(net,items,c,fetch):
    tasks=tasks_for(items,c)
    pending=deque();batch=[];parts=defaultdict(list)
    def flush():
        if not batch:return
        out=network(net,[im for k,q,im in batch])
        for (key,q,_),v in zip(batch,out):parts[key].append((q,v))
        batch.clear()
    def add(ix,img):
        for key,(l,t,r,b),q in tasks[ix]:
            roi=cv2.resize(img[t:b,l:r],(112,224),interpolation=cv2.INTER_CUBIC)[:,:,::-1].copy()
            batch.append((key,q,roi))
            if len(batch)>=40:flush()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in sorted(tasks):
            pending.append((i,pool.submit(fetch,i)))
            if len(pending)>5:
                j,f=pending.popleft();add(j,f.result())
        while pending:
            j,f=pending.popleft();add(j,f.result())
    flush();vectors={}
    for k,rows in parts.items():
        q,z=zip(*rows);a=np.stack(z);w=np.asarray(q)
        agreement=(a[:,0]@a[:,0].T).mean(axis=1)
        weights=w*np.exp(4*(agreement-agreement.max()))
        pooled=unit(np.average(a,axis=0,weights=weights))
        vectors[k]=pooled.astype('float32')
    return vectors,sum(map(len,parts.values()))
def cache_path(s,c):return CACHE/f'dino/{s}_{c}.npz'
def run(parts):
    cv2.setNumThreads(1);net=None
    for stage in parts:
        for s,scene,cams in clips(stage):
            for c in cams:
                while s in SLICES and not (CACHE/f'receipts/{s}_{c}.json').exists():time.sleep(8)
                path=cache_path(s,c)
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        assert str(z['code'])==sha(Path(__file__)) and str(z['tracks'])==sha(tracks_path(s,c))
                    continue
                if net is None:net=model()
                begin=time.monotonic()
                items=selected(s,c)
                vs,n=extract(net,items,c,lambda f:frame(s,c,f))
                z=np.stack(list(vs.values())) if vs else np.empty((0,5,384),'float32')
                npz(path,code=sha(Path(__file__)),tracks=sha(tracks_path(s,c)),keys=np.array(list(vs),dtype='U64'),z=z,count=n)
                print('VISUAL',s,c,len(items),len(vs),n,round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('parts',nargs='+');args=a.parse_args()
    run(args.parts)
