"""Quality-weighted temporal views and coarse region histograms. No crops written to disk."""
from b9_common import *
from b8_features import convert,frame_stream,setup_net
from src.reid.osnet_extractor import compute_crop_quality,pool_tracklet_embeddings,_sample_observation_indices

def unit(a):
    return a/np.maximum(1e-9,np.linalg.norm(a,axis=-1,keepdims=True))

def color_parts(crop):
    im=cv2.resize(crop,(40,80),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    result=[]
    for y,b in ((19,38),(36,53),(54,71)):
        for src,dims,bins,limits in ((hsv,[0,1],[10,3],[0,180,0,256]),
               (lab,[1,2],[7,7],[79,177,79,177]),(lab,[0],[9],[0,256])):
            h=cv2.calcHist([src[y:b,8:32]],dims,None,bins,limits).ravel()
            result.append(np.sqrt(h/np.maximum(h.sum(),1.)))
    return unit(np.concatenate(result))

def extract(net,tracks,fetch):
    tasks=defaultdict(list)
    for t in tracks:
        obs=t.observations
        for i in _sample_observation_indices(len(obs),16):
            o=obs[i];tasks[o.frame_idx].append((t.tracklet_key,o))
    buckets=defaultdict(list);crops=[];keys=[]
    def flush():
        if not crops:return
        z=net.extract_crops(crops,flip_tta=False)
        for (k,q,color),vec in zip(keys,z):buckets[k].append((q,vec,color))
        crops.clear();keys.clear()
    for f,image in frame_stream(sorted(tasks),fetch):
        for key,o in tasks[f]:
            l,t,r,b=map(round,o.bbox_xyxy);l=max(0,l);t=max(0,t);r=min(r,1920);b=min(b,1080)
            if r-l<16 or b-t<32:continue
            crop=image[t:b,l:r].copy()
            quality=compute_crop_quality(crop_bgr=crop,bbox_xyxy=(l,t,r,b),frame_wh=(1920,1080),det_conf=float(o.conf))
            crops.append(crop);keys.append((key,quality,color_parts(crop)))
            if len(keys)>=64:flush()
    flush()
    items={}
    for k,obs in buckets.items():
        q,z,color=zip(*obs)
        z=np.stack(z)
        w=np.maximum(1e-4,np.asarray(q))
        pooled=pool_tracklet_embeddings(z,qualities=q,mode='quality_weighted')
        spans=np.array_split(np.arange(len(z)),min(4,len(z)))
        views=np.stack([unit(np.average(z[sl],axis=0,weights=w[sl])) for sl in spans])
        views=views[np.rint(np.linspace(0,len(views)-1,4)).astype(int)]
        robust=unit(np.average(np.stack(color),axis=0,weights=w))
        items[k]=np.concatenate([pooled,views.ravel(),robust]).astype(np.float32)
    return items

def descriptor_path(c,s,version):
    return CACHE/'look'/f'{version}_{s}_{c}.npz'
def features(c,s,version,net=None,source=D):
    p=lastfile(c,s,version);ids=seq(c,s)
    tracks=convert(c,load(p)['tracklets'],ids);digest=sha(p)
    dest=descriptor_path(c,s,version)
    before=time.monotonic()
    if dest.exists():
        with np.load(dest,allow_pickle=False) as cache:
            if str(cache['sha'])==digest and str(cache['code'])==sha(Path(__file__)):
                return tracks,dict(zip(cache['keys'].tolist(),cache['features']))
    if net is None:raise FileNotFoundError(dest)
    items=extract(net,tracks,lambda i:read_frame(source,c,ids[i]))
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,keys=list(items),features=list(items.values()),sha=digest,code=sha(Path(__file__)))
    tmp.replace(dest)
    print('Described',version,s,c,len(items),round(time.monotonic()-before,1),flush=True)
    return tracks,items
def scene_data(scene,s,v):
    groups={};desc={}
    for c in PAIRS[scene]:
        tr,z=features(c,s,v)
        groups[f'cam_{c}']=tr;desc.update(z)
    return groups,desc

if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('--parts',nargs='+',default=['val','dev','fit'])
    pp.add_argument('--versions',nargs='+',default=['B8'])
    pp.add_argument('--source',type=Path,default=D)
    args=pp.parse_args()
    check_lock()
    model=setup_net()
    for s in args.parts:
        for v in args.versions:
            for c in CAMS:
                src=lastfile(c,s,v)
                for _ in range(900):
                    if src.exists():break
                    time.sleep(2)
                features(c,s,v,model,args.source)
    print('DESCRIPTORS COMPLETE')