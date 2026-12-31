"""Advisory same-view reacquisition after a track ends. Suggestions never relabel the prediction."""
from __future__ import annotations
import numpy as np

def endpoint(track,last):
    group=track.observations[-18:] if last else track.observations[:18]
    z=np.array([[o.frame_idx,*o.bbox_xyxy] for o in group])
    t=z[:,0]-z[:,0].mean()
    centers=(z[:,1:3]+z[:,3:5])/2
    xy=centers[-1 if last else 0]
    wh=np.maximum(z[-1 if last else 0,3:5]-z[-1 if last else 0,1:3],3.)
    speed=(t@centers)/max(1.,t@t)
    return xy,wh,speed

def suggestions(group,desc,*,horizon=80,max_results=3):
    hits={}
    if not group:return {}
    if len({t.camera_id for t in group})>1:raise ValueError('Expected a single camera')
    starts=[endpoint(t,False) for t in group]
    ends=[endpoint(t,True) for t in group]
    for i,t in enumerate(group):
        rows=[];a,wa,va=ends[i];ka=t.tracklet_key
        for j,u in enumerate(group):
            gap=u.start_frame-t.end_frame
            if not 1<=gap<=horizon:continue
            kb=u.tracklet_key;b,wb,vb=starts[j]
            scale=(wa+wb)*.5
            mismatch=float(np.linalg.norm(np.log(wb/wa)))
            if mismatch>.9:continue
            delta=(b-a)/scale
            error=np.linalg.norm(delta-(va+vb)/scale*min(gap*.5,16))
            still=np.linalg.norm(delta)
            distance=min(error,.13+still)
            if distance>1.2+.17*gap or still>.6+.25*gap:continue
            consistent=np.linalg.norm((vb-va)/scale)
            motion=np.exp(-.5*(distance/(.38+.058*gap))**2-1.4*mismatch-2.9*consistent)
            vision=ka in desc and kb in desc
            if vision:
                da=desc[ka];db=desc[kb]
                sim=float(np.dot(da[:512],db[:512]));palette=float(np.dot(da[2560:],db[2560:]))
                appearance=.78*np.clip((sim-.5)/.45,0.,1.)+.22*palette
            else:sim=palette=None;appearance=.15
            rank=.50*appearance+.39*motion+.11*np.exp(-gap/28.)
            if rank<.34 or motion<.045:continue
            rows.append(dict(key=kb,gap_frames=gap-1,gap_seconds=round((gap-1)/10.,2),
                score=round(float(rank),6),motion=round(float(motion),6),
                appearance=round(sim,6) if vision else None,color=round(palette,6) if vision else None,
                evidence='supported' if vision and rank>=.61 and motion>=.32 and sim>=.70 else 'weak'))
        rows.sort(key=lambda r:(-r['score'],r['key']))
        hits[ka]=rows[:max_results]
    return hits
