"""Compare several off-line tracking rules on sequence_2 validation only.
This auxiliary experiment never replaces the common B8 candidate gallery.
"""
from temporal101 import *
from src.tracking.continuous import to_arrays
from scipy.ndimage import uniform_filter1d
def configs():
    base=dict(family='bridge',mix=.90,high=.40,low=.18,birth=.49,lost=18,gate=.29,minimum=7,quality=.48,span=7,strength=.89,repair=14,fill=10)
    return dict(balanced=base,
      longer={**base,'lost':30,'quality':.43,'low':.12,'birth':.40,'gate':.25,'minimum':11,'fill':14,'repair':22},
      reliable={**base,'birth':.60,'quality':.57,'gate':.31,'minimum':10,'span':10,'repair':20},
      raw={**base,'mix':.0,'high':.40,'low':.14,'birth':.46,'quality':.42},
      extended={**base,'mix':.65,'high':.35,'low':.13,'birth':.45,'quality':.46,'minimum':10,'repair':18},
      recall={**base,'mix':1.,'high':.33,'low':.14,'birth':.36,'quality':.34,'minimum':8,'repair':21},
      motion={**base,'family':'motion','gate':.25,'minimum':8,'repair':18},
      byte={**base,'family':'byte','low':.14,'birth':.48,'lost':30,'minimum':10,'span':10,'repair':20,'fill':14})
def join(a,n,high,low,birth,lost,gate):
    """One-to-one, motion-aware bipartite assignment with optional abstention."""
    a=a[a[:,5]>=low];ids=np.searchsorted(a[:,0],range(n+1))
    tr=[];live=[];last=[];velocity=[];quality=[]
    for f in range(n):
        live=[k for k in live if f-last[k][0]<=min(lost,2+3*len(tr[k]))]
        now=a[ids[f]:ids[f+1]]
        if not len(now):continue
        c=now[:,5];boxes=now[:,1:5]
        used=np.zeros(len(c),bool)
        if live:
            p=np.asarray([last[k] for k in live]);step=f-p[:,0]
            vel=np.asarray([velocity[k] for k in live])
            age=np.minimum(1,np.asarray([len(tr[k]) for k in live])/6.)
            weight=np.asarray([quality[k] for k in live])
            prev=p[:,1:5];shift=vel*np.minimum(step,8.)[:,None]*.90
            future=prev+np.tile(shift,2)
            ov=iou(future,boxes);past=iou(prev,boxes)
            wh1=np.maximum(2.,prev[:,2:]-prev[:,:2]);wh2=np.maximum(2.,boxes[:,2:]-boxes[:,:2])
            scale=(wh1[:,None,:]+wh2[None,:,:])*.50
            shape=np.abs(np.log(wh1[:,None,:]/wh2[None,:,:])).sum(axis=2)
            center1=(future[:,:2]+future[:,2:])*.5;center2=(boxes[:,:2]+boxes[:,2:])*.5
            distance=np.linalg.norm((center1[:,None,:]-center2[None,:,:])/scale,axis=2)
            dt=step[:,None];active=age[:,None]
            extra=np.exp(-distance**2/(.145+.052*np.minimum(dt,7))-.87*shape)
            primary=.57*ov+.11*past+.32*extra
            similarity=np.maximum(primary,.81*past)
            evidence=similarity+.135*(c[None,:]-.5)+.055*(weight[:,None]-.50)+.065*(active-.60)
            evidence-=.027*np.minimum(5,dt-1)+.007*np.maximum(dt-6,0.)
            allowed=(shape<1.15)&((dt<=3)|(c[None,:]>=high))&((distance<.65+.06*dt)|(past>.29))
            score=np.where(allowed,evidence-gate,-1.)
            row,col=linear_sum_assignment(-np.maximum(0.,score))
            for v,j in zip(row,col):
                if score[v,j]<=0:continue
                k=live[v];obj=now[j]
                ref=tr[k][max(0,len(tr[k])-4)]
                disp=((obj[1:3]+obj[3:5])-(ref[1:3]+ref[3:5]))*.5/max(1.,f-ref[0])
                factor=(.6 if len(tr[k])>2 else .45)
                velocity[k]=(1.-factor)*velocity[k]+factor*disp
                tr[k].append(obj);last[k]=obj;quality[k]=.8*quality[k]+.2*obj[5]
                used[j]=True
        for j in np.argsort(-c):
            if c[j]<birth:break
            if used[j]:continue
            if used.any() and iou(boxes[[j]],boxes[used]).max()>.61:continue
            live.append(len(tr));tr.append([now[j]]);last.append(now[j]);velocity.append(np.zeros(2));quality.append(c[j]);used[j]=True
    return [np.array(t) for t in tr if len(t)>=3]
def blend(a,p,mix):
    b=a.copy()
    b[:,5]=mix*p+(1.-mix)*np.clip((a[:,5]-.055)*1.76,0.,1.)
    return b
def predict(a,p,ids,c,cfg):
    if not len(a):return []
    opts=cfg.copy()
    aa=blend(a,p,opts.pop('mix'))
    family=opts.pop('family')
    front={k:opts.pop(k) for k in ['high','low','birth','lost','gate']}
    if family=='byte':
        from b8_tracker import run_byte
        data=run_byte(aa,ids,c,dict(track_high_thresh=front['high'],track_low_thresh=front['low'],
                     new_track_thresh=front['birth'],match_thresh=.82,min_track_frames=3,track_buffer=front['lost'],fuse_score=True))
        chains=to_arrays(data)
    elif family=='motion':chains=motion_chains(aa,len(ids),**front)
    elif family=='bridge':chains=join(aa,len(ids),**front)
    else:raise ValueError(family)
    return records(chains,ids,**opts)
def audit_tracks(items,ids):
    assert len(set(int(t['local_track_id']) for t in items))==len(items)
    for t in items:
        frames=[o['frame_idx'] for o in t['observations']]
        assert frames==sorted(set(frames))
        assert all(ids[o['frame_idx']]==o['source_frame'] for o in t['observations'])
        assert all(np.isfinite(o['bbox_xyxy']).all() for o in t['observations'])
