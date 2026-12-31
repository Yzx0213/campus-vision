"""Endpoint kinematics for non-overlapping views. Only cameras 12 and 15 have these priors."""
from common101 import *
import cv2
def endpoints(items,h):
    starts=[];stops=[]
    for tr in items.values():
        obs=[o for o in tr['observations'] if not o.get('interpolated')]
        if not obs:obs=tr['observations']
        l,t,r,b=np.asarray([o['bbox_xyxy'] for o in obs],float).T
        uv=np.c_[(l+r)/3840.,b/1080.]
        xy=cv2.perspectiveTransform(uv[:,None,:],h)[:,0]
        time=np.asarray([o['source_frame'] for o in obs])/10.
        valid=(l>1.)&(r<1919)&(b<1079)&np.isfinite(xy).all(1)
        for rev,dst in ((False,starts),(True,stops)):
            idx=np.arange(len(obs))
            if rev:idx=idx[::-1]
            end=time[idx[0]]
            ix=idx[valid[idx]& (np.abs(time[idx]-end)<3.2)]
            if len(ix)<3:ix=idx[:16]
            ts=time[ix];y=xy[ix]
            # A robust two-pass local fit limits large positional jumps near clipped track ends.
            wt=1./(1+((ts-end)/1.8)**2)
            for iteration in range(2):
                u0=np.average(ts,weights=wt);x0=np.average(y,axis=0,weights=wt);dt=ts-u0
                speed=(dt*wt)@y/max(.22,np.dot(dt*wt,dt))
                errors=np.linalg.norm(y-(x0+dt[:,None]*speed),axis=1)
                if not iteration:wt/=np.maximum(1.,errors/.85)
            mag=np.linalg.norm(speed)
            p=x0+speed*np.clip(end-u0,-1.25,1.25)
            trust=np.clip(np.ptp(ts)/1.5,0.,1.)*np.exp(-.75*np.median(errors))*np.exp(-1.4*abs(ts[0]-end))
            trust*=np.clip(3.5-mag,0,1)
            dst.append([end,*p,*speed,trust])
    return np.asarray(starts).reshape(-1,6),np.asarray(stops).reshape(-1,6)
def transfer(items,prior):
    aa,bb=[endpoints(x,np.array(prior['transforms'][str(c)]['transform'])) for x,c in zip(items,(12,15))]
    a0,a1=aa;b0,b1=bb
    forward=(b0[None,:,0]-a1[:,None,0])>=(a0[:,None,0]-b1[None,:,0])
    a=np.where(forward[:,:,None],a1[:,None],a0[:,None])
    b=np.where(forward[:,:,None],b0[None,:],b1[None,:])
    sign=np.where(forward,1.,-1.)
    time=(b[:,:,0]-a[:,:,0])*sign
    delta=b[:,:,1:3]-a[:,:,1:3];distance=np.linalg.norm(delta,axis=2)
    unit=delta/np.maximum(1.,distance[:,:,None])
    axis=np.asarray(prior['direction'])
    direction=np.clip(unit@axis,0,1)
    trust=a[:,:,5]+b[:,:,5]
    va=((a[:,:,3:5]*unit).sum(2))*sign
    vb=((b[:,:,3:5]*unit).sum(2))*sign
    mu=prior['median_speed']
    corrected=(mu*1.65+a[:,:,5]*np.clip(va,.80,2.1)+b[:,:,5]*np.clip(vb,.80,2.1))/(1.65+trust)
    eta=distance/corrected
    loc=.5*(np.linalg.norm(a[:,:,1:3]-np.asarray(prior['origin']),axis=2)+
            np.linalg.norm(b[:,:,1:3]-np.asarray(prior['destination']),axis=2))
    # Longer gaps are less precise. Severe overlap and reverse order remain in the gallery at a penalty.
    dt=(time-eta)/(.88+.16*eta)
    chron=1./(1.+dt**2)
    heading=np.clip(va,-1.4,1.4)*a[:,:,5]+np.clip(vb,-1.4,1.4)*b[:,:,5]
    reliability=np.clip((.5*trust),0,1)
    aligned=np.exp(np.minimum(0.,.55*heading-.40*trust))
    affinity=chron*(.26+.74*direction**2)*aligned*(.74+.26*reliability)*(.64+.36/(1+(loc/7)**2))
    reverse=np.clip(-heading/1.9,0.,1.)
    excess=np.clip((eta*.55-time-1.)/3.,0,1)
    slow=np.clip((time-eta*1.65-2.)/7.,0.,1.)
    penalty=np.maximum.reduce([reverse,excess,.45*slow])
    return dict(journey=affinity,implausible=penalty,flight=time,eta=eta,speed=corrected,meters=distance,heading=heading)
def for_clip(s):
    cams=PAIR['corridor']
    return transfer([selected(s,c) for c in cams],load(D/'design/travel_prior.json'))
def transit(base,z,cfg):
    return ((1.-cfg['blend'])*base['reference']+cfg['blend']*base['proposed']+
             cfg['weight']*z['journey']-cfg['penalty']*z['implausible'])
