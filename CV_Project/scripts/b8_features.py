"""Frozen OSNet extraction. Produces descriptors only. No annotated identities enter this path."""
from b8_common import *
from collections import defaultdict
from src.data_manager.schemas import Tracklet,TrackObservation
from src.reid.osnet_extractor import compute_crop_quality,pool_tracklet_embeddings,_sample_observation_indices
from b7_time_search import setup_net

def convert(c,source,ids):
    tracks=[]
    for d in source:
        obs=[]
        for row in d['observations']:
            i=row['frame_idx']
            assert ids[i]==row['source_frame']
            obs.append(TrackObservation(frame_idx=i,source_frame=ids[i],timestamp_sec=i/10,bbox_xyxy=tuple(row['bbox_xyxy']),conf=row['conf']))
        tracks.append(Tracklet(camera_id=f'cam_{c}',local_track_id=d['local_track_id'],observations=obs))
    return tracks

def frame_stream(indices,fetch):
    from collections import deque
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue=deque()
        for i in indices:
            queue.append((i,pool.submit(fetch,i)))
            if len(queue)>4:
                j,v=queue.popleft()
                yield j,v.result()
        while queue:
            j,v=queue.popleft()
            yield j,v.result()

def extract(net,tracks,fetch):
    schedule=defaultdict(list)
    for t in tracks:
        obs=t.observations
        for j in _sample_observation_indices(len(obs),16):
            schedule[obs[j].frame_idx].append((t.tracklet_key,obs[j]))
    buckets=defaultdict(list)
    crops=[];keys=[]
    def flush():
        if not crops:return
        vectors=net.extract_crops(crops,flip_tta=False)
        for (key,q),v in zip(keys,vectors):buckets[key].append((q,v))
        keys.clear();crops.clear()
    for i,frame in frame_stream(sorted(schedule),fetch):
        h,w=frame.shape[:2]
        for key,o in schedule[i]:
            x,y,r,b=map(round,o.bbox_xyxy)
            x=max(0,x);y=max(0,y);r=min(r,w);b=min(b,h)
            if r-x<16 or b-y<32:continue
            crop=frame[y:b,x:r].copy()
            q=compute_crop_quality(crop_bgr=crop,bbox_xyxy=(x,y,r,b),frame_wh=(w,h),det_conf=float(o.conf))
            crops.append(crop);keys.append((key,q))
            if len(keys)==64:flush()
    flush()
    embeddings={}
    for key,items in buckets.items():
        q,v=zip(*items)
        embeddings[key]=pool_tracklet_embeddings(np.stack(v),qualities=q,mode='quality_weighted')
    return embeddings

def path_for(c,s,version):
    if version=='B7':return track_reference(c,s)
    if version=='B8':return B/f'tracks/{s}_{c}.json'
    return B/f'screen_cal/{version}_{c}.json'

def feature_path(c,s,version):
    return TEMP/'osnet'/f'{version}_{s}_{c}.npz'

def one(c,s,version,net=None,source=D):
    path=path_for(c,s,version)
    if version=='B7' and not path.exists():
        from b8_tracker import reference
        reference(c,s)
    tr=load(path)['tracklets']
    ids=ids_for(c,s)
    tracks=convert(c,tr,ids)
    out=feature_path(c,s,version)
    digest=sha(path)
    if out.exists():
        with np.load(out,allow_pickle=False) as d:
            if str(d['sha'])==digest:
                return tracks,dict(zip(d['keys'].tolist(),d['vectors']))
    if net is None:raise FileNotFoundError(out)
    embeddings=extract(net,tracks,lambda i:read_frame(source,c,ids[i]))
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,keys=list(embeddings.keys()),vectors=list(embeddings.values()),sha=digest)
    tmp.replace(out)
    print(version,c,s,len(tracks),len(embeddings),flush=True)
    return tracks,embeddings

def data(scene,s,version):
    tr={};emb={}
    for c in PAIRS[scene]:
        tr[f'cam_{c}'],em=one(c,s,version)
        emb.update(em)
    return tr,emb

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parts',nargs='+',default=['val','test','fresh','hold','transfer'])
    p.add_argument('--versions',nargs='+',default=['B7'])
    p.add_argument('--source',type=Path,default=D)
    a=p.parse_args()
    check_lock()
    assert not M['flip_tta']
    net=setup_net()
    for s in a.parts:
        for v in a.versions:
            for c in CAMS:one(c,s,v,net,a.source)
    print('FEATURES COMPLETE')