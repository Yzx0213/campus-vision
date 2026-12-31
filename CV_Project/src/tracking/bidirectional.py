"""Label-free short-track recovery, reverse consensus and conservative boundary stitching."""
from __future__ import annotations
from collections import defaultdict,Counter
from copy import deepcopy
import numpy as np
from scipy.optimize import linear_sum_assignment
from .offline_refine import iou,refine
from .continuous import records,to_arrays

def frame_index(tracks):
    out=defaultdict(list)
    for k,t in enumerate(tracks):
        for o in t['observations']:out[o['frame_idx']].append((k,o))
    return out
def overlaps(first,second):
    """For every first-box, return the best overlapping auxiliary observation and IoU."""
    a,b=map(frame_index,(first,second))
    table={}
    for f,left in a.items():
        right=b.get(f)
        if not right:continue
        z=iou([o['bbox_xyxy'] for k,o in left],[o['bbox_xyxy'] for k,o in right])
        for i,j in enumerate(z.argmax(axis=1)):
            if z[i,j]>.01:table[(left[i][0],f)]=(*right[j],float(z[i,j]))
    return table
def geometry(track,tail,width=15):
    obs=track['observations'][-width:] if tail else track['observations'][:width]
    t=np.array([o['frame_idx'] for o in obs],float)
    boxes=np.array([o['bbox_xyxy'] for o in obs])
    dt=t-t.mean()
    vel=dt@boxes/max(1.,float(dt@dt))
    v=(vel[:2]+vel[2:])*.5
    end=boxes[-1 if tail else 0]
    center=(end[:2]+end[2:])*.5
    size=np.maximum(2.,end[2:]-end[:2])
    return center,v,size

def join_edges(tracks,*,max_gap=32,penalty=.38,bridge=None):
    """Estimate missing movement using both ends. Include dummy assignments and avoid overlaps in time."""
    if not tracks:return []
    n=len(tracks)
    begin=np.array([t['observations'][0]['frame_idx'] for t in tracks])
    end=np.array([t['observations'][-1]['frame_idx'] for t in tracks])
    gaps=begin[None,:]-end[:,None]
    cand=np.argwhere((gaps>0)&(gaps<=max_gap+1))
    info=[[geometry(t,tail) for t in tracks] for tail in [False,True]]
    score=np.zeros((n,n));trail={}
    if bridge:
        hits=overlaps(tracks,bridge)
        for k,t in enumerate(tracks):
            for tail in (False,True):
                obs=t['observations'][-12:] if tail else t['observations'][:12]
                matches=[hits[(k,o['frame_idx'])] for o in obs if (k,o['frame_idx']) in hits]
                d=Counter(j for j,v,w in matches if w>.52)
                if d:
                    j,ct=d.most_common(1)[0]
                    if ct>=min(4,len(obs)) and ct>=.5*len(obs):trail[k,tail]=j
    for i,j in cand:
        a,va,sa=info[1][i];b,vb,sb=info[0][j]
        g=gaps[i,j];scale=.5*(sa+sb)
        depth=float(np.abs(np.log(sa/sb)).sum())
        same=(i,True) in trail and trail[i,True]==trail.get((j,False))
        shift=b-a
        spread=.23+.028*g
        residual=np.linalg.norm((shift-.5*(va+vb)*g)/scale)
        speed=np.linalg.norm((vb-va)/scale)
        displacement=np.linalg.norm(shift/scale)
        if depth>.85 or displacement>1+.18*g or speed>.24:continue
        error=min(residual,.95*displacement+.12) if g<15 else residual
        motion=np.exp(-.6*(error/spread)**2-1.10*depth-3.8*speed-.012*g)
        score[i,j]=motion+(.35 if same else 0.)
    # Keep a link only if plausible and unambiguous at both ends.
    a=np.sort(np.c_[score,np.zeros(n)],axis=1)[:,-2]
    b=np.sort(np.c_[score.T,np.zeros(n)],axis=1)[:,-2]
    gain=score-np.maximum(penalty,.055+np.maximum(a[:,None],b[None,:]))
    r,c=linear_sum_assignment(-np.c_[gain,np.zeros((n,n))])
    return [(int(i),int(j),float(score[i,j])) for i,j in zip(r,c) if j<n and gain[i,j]>0]
def merge(tracks,edges,fill):
    after={i:(j,score) for i,j,score in edges}
    incoming={j for _,j,_ in edges}
    if len(after)!=len(edges) or len(incoming)!=len(edges):raise ValueError('branching track')
    kept=[];sources=[]
    for i,t in enumerate(tracks):
        if i in incoming:continue
        obs=list(t['observations']);k=i;src=[k]
        while k in after:
            k,aff=after[k]
            if obs[-1]['frame_idx']>=tracks[k]['observations'][0]['frame_idx']:raise ValueError('invalid time order')
            obs.extend(tracks[k]['observations']);src.append(k)
        kept.append(dict(local_track_id=len(kept)+1,observations=obs));sources.append(src)
    if len(kept)+len(edges)!=len(tracks):raise ValueError('cycle')
    if fill:kept,_=refine(kept,max_link_gap=0,fill_gap=fill)
    return kept,sources
def consensus(main,aux,*,counter=.5,extend=10,extra=.0,minimum=9,guard=.47):
    """Extend at most one compatible start/end for each primary, and recover disjoint portions."""
    res=deepcopy(main);pair=overlaps(aux,main);evidence=[]
    for i,t in enumerate(aux):
        obs=t['observations']
        votes=Counter()
        for o in obs:
            q=pair.get((i,o['frame_idx']))
            if q and q[2]>=.52:votes[q[0]]+=1
        if votes:
            j,h=votes.most_common(1)[0]
            if h>=min(8,len(obs)) and h>=.3*len(obs):evidence.append((h,i,j))
    busy=defaultdict(list)
    for f,items in frame_index(res).items():busy[f]=[o['bbox_xyxy'] for _,o in items]
    used=set();new_frames=0
    for _,i,j in sorted(evidence,reverse=True):
        if j in used:continue
        used.add(j)
        obs=aux[i]['observations']
        dest=res[j]['observations']
        start=dest[0]['frame_idx'];end=dest[-1]['frame_idx']
        source={o['frame_idx']:o for o in obs}
        if counter:
            for u in dest:
                f=u['frame_idx'];o=source.get(f)
                if not o:continue
                q=pair.get((i,f))
                if q and q[0]==j and q[2]>=.52:
                    amount=counter*min(1.,o['conf']/max(.01,u['conf']))
                    u['bbox_xyxy']=[round(float(l+amount*(r-l)),2) for l,r in zip(u['bbox_xyxy'],o['bbox_xyxy'])]
        for sign,bound in [(-1,start),(1,end)]:
            if extend<=0:continue
            last=dest[0 if sign<0 else -1]
            for z in range(1,extend+1):
                f=bound+sign*z
                if f not in source:break
                o=source[f];box=o['bbox_xyxy']
                if o['conf']<.16:break
                if busy[f] and iou([box],busy[f]).max()>guard:break
                if iou([box],[last['bbox_xyxy']])[0,0]<.34:break
                u=dict(o,recovered='reverse')
                if sign<0:dest.insert(0,u)
                else:dest.append(u)
                busy[f].append(box);new_frames+=1;last=u
    next_id=max((t['local_track_id'] for t in res),default=0)+1
    new_tracks=0
    if extra>0:
        for i,t in enumerate(aux):
            part=[]
            for o in t['observations']+[None]:
                ok=False
                if o is not None:
                    f=o['frame_idx'];box=o['bbox_xyxy']
                    q=pair.get((i,f))
                    ok=(not q or q[2]<guard) and (not busy[f] or iou([box],busy[f]).max()<guard)
                if part and (not ok or f-part[-1]['frame_idx']>3):
                    if len(part)>=minimum and np.mean([o['conf'] for o in part])>=extra:
                        res.append(dict(local_track_id=next_id,observations=[dict(o,recovered='weak') for o in part]))
                        for u in part:busy[u['frame_idx']].append(u['bbox_xyxy'])
                        new_frames+=len(part);new_tracks+=1;next_id+=1
                    part=[]
                if ok:part.append(o)
    return res,dict(extra_frames=new_frames,extra_tracks=new_tracks)

def smooth_pass(raw,*,length,quality,radius=10,fill=11):
    # Infer the ordered source frame convention through the first known observation.
    if not raw:return []
    mx=max(t['observations'][-1]['frame_idx'] for t in raw)
    o=raw[0]['observations'][0];start=o['source_frame']-o['frame_idx']
    return records(to_arrays(raw),range(start,start+mx+1),minimum=length,quality=quality,
        strength=.94,span=radius,fill=fill,repair=0)
