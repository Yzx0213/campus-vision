"""Additional transfer controls. Calibration implies synchronized clocks and common metric extrinsics."""
from matrix101 import geometry_input
from context101 import bridge
import numpy as np
def endpoints(seq):
    pairs=[]
    for rows in seq:
        good=np.isfinite(rows[:,2:4]).all(axis=1)&(rows[:,4]>=40)
        pair=[]
        for side in [0,1]:
            t=rows[-1 if side else 0,1]
            seg=rows[good&(np.abs(rows[:,1]-t)<=2.8)]
            if len(seg)<4:
                pair.append((t,np.zeros(2),np.zeros(2),0.))
                continue
            dt=seg[:,1]-t;xy=seg[:,2:4]
            weight=np.clip(seg[:,4]/115.,.15,1.)*np.exp(-.5*np.abs(dt))
            for _ in range(3):
                time=np.average(dt,weights=weight)
                p=np.average(xy,axis=0,weights=weight)
                v=((dt-time)*weight)@xy/max(.24,np.dot(weight,(dt-time)**2))
                err=np.linalg.norm(xy-p-v*(dt-time)[:,None],axis=1)
                weight=weight/np.maximum(1.,err/.95)
            speed=np.linalg.norm(v)
            confidence=np.clip(np.ptp(dt)/1.2,0.,1.)*np.exp(-.46*np.median(err)-.65*min(abs(dt)))
            confidence*=np.clip(4.-speed,0.,1.)
            p=p-v*np.clip(time,-1.25,1.25)
            pair.append((t,p,v*min(1.,2.50/max(speed,.1)),confidence))
        pairs.append(pair)
    return pairs
def direction(u,v):
    nu=np.linalg.norm(u);nv=np.linalg.norm(v)
    return np.clip(np.dot(u,v)/(max(.3,nu)*max(.3,nv)),-1,1)
def journey(a,b,median):
    t,p,u,k=a;end,q,v,h=b
    if end<t-.3:return 0.
    gap=max(.06,end-t)
    line=q-p;d=np.linalg.norm(line)
    expected_speed=median
    for w,s in [(u,k),(v,h)]:
        speed=np.linalg.norm(w)
        if .40<speed<2.6:expected_speed+=.16*s*(speed-median)
    tau=d/max(.6,expected_speed)
    dev=(gap-tau)/(1.45+.28*tau)
    movement=.50+.25*(direction(u,line)+direction(v,line))
    agreement=.18+.67*movement+.15*(.5+.5*direction(u,v))
    return float(np.sqrt(h*k)*agreement/(1+dev*dev))
def kinetics(items,cals,speed):
    paths=[geometry_input(q,c,None) for q,c in zip(items,cals)]
    x,y=map(endpoints,paths)
    travel=np.zeros((len(x),len(y)));motion=np.zeros_like(travel)
    for i,row in enumerate(x):
        a=paths[0][i]
        for j,col in enumerate(y):
            b=paths[1][j]
            travel[i,j]=max(journey(row[1],col[0],speed),journey(col[1],row[0],speed))
            f,ia,ib=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
            if len(f)<10:continue
            va=a[ia,2:4];vb=b[ib,2:4];good=np.isfinite(va+vb).all(axis=1)
            if good.sum()<10:continue
            va=va[good];vb=vb[good];times=f[good]
            duration=(times[-1]-times[0])/10.
            block=max(3,int(len(times)*.25))
            disp=[np.median(z[-block:],axis=0)-np.median(z[:block],axis=0) for z in (va,vb)]
            median_dist=np.median(np.linalg.norm(va-vb,axis=1))
            near=1./(1.+(median_dist/2.)**2)
            concordant=.50+.50*direction(*disp)
            err=np.linalg.norm(disp[0]-disp[1])
            motion[i,j]=min(1.,duration/2.5)*near*(.6*concordant+.4/(1.+(err/(.80+duration*.5))**2))
    return travel,motion
def rules(z,items,visual,config,topology,calibs,speed):
    gap=z['gap'];is_transit=topology=='transit'
    timing=1./(1.+((gap-5.)/4.)**2) if is_transit else 1./(1.+(np.maximum(gap,0)/2.)**2)
    def connect(x):return bridge(x,z,config['bridge'])
    core=visual+config['tm']*timing
    timebase=connect(core)
    if not calibs:return timebase,timebase,timebase
    travel,motion=kinetics(items,calibs,speed)
    if is_transit:
        penalty=.22*np.clip(-gap/2.,0.,1.)
        physical=connect(core+.27*travel-penalty)
        rich=connect(visual+.11*timing+.39*travel-penalty)
    else:
        ref=core+config['space']*z['world']+config['sync']*z['sync']
        physical=connect(ref)
        rich=connect(ref+.15*travel+.14*motion-.07*np.clip(z['visible']/35.,0.,1.)*np.clip(1.-z['world']/.24,0.,1.))
    return timebase,physical,rich
