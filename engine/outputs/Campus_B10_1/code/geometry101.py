"""Soft two-view evidence for synchronized cameras. No fitted ground elevation.
Given two image rays, a physical correspondence must be close to their common
epipolar plane. A large score only supplies supporting evidence: the constraint
alone is ambiguous in crowds and near an epipole.
"""
import cv2,numpy as np
def rays(items,calibration):
    K,R,T,dist=(np.array(calibration[k],float) for k in ['K','R','T','dist'])
    center=-R.T@T.ravel()
    rows=[];out=[{} for _ in items]
    for i,tr in enumerate(items.values()):
        for p in tr['observations']:
            if p.get('interpolated'):continue
            x,y,r,b=p['bbox_xyxy']
            h=b-y
            if min(x,y)<1 or r>1919 or b>1079 or h<30 or r-x<10:continue
            rows.append([i,p['source_frame'],(x+r)/2,y+.53*h,h])
    if rows:
        a=np.array(rows,float)
        basis=cv2.undistortPoints(a[:,2:4].copy().reshape(-1,1,2),K,dist).reshape(-1,2)
        u=np.c_[basis,np.ones(len(basis))]@R
        u=u/np.maximum(1.e-9,np.linalg.norm(u,axis=1,keepdims=True))
        scale=(.12*a[:,4]+3.0)/K[1,1]
        for (i,t,*_),v,z in zip(rows,u,scale):
            out[i][int(t)]=[*v,z]
    return center,out
def consistency(left,right,cal):
    c,a=rays(left,cal[0]);d,b=rays(right,cal[1])
    gap=d-c;span=np.linalg.norm(gap);shape=(len(a),len(b))
    support=np.zeros(shape);frames=np.zeros(shape,dtype=int)
    if span<.15:return support,frames
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            common=sorted(x.keys()&y.keys())
            if len(common)<4:continue
            if len(common)>32:common=[common[k] for k in np.unique(np.rint(np.linspace(0,len(common)-1,32)).astype(int))]
            aa=np.asarray([x[f] for f in common]);bb=np.asarray([y[f] for f in common])
            u,v=aa[:,:3],bb[:,:3]
            normal_a=np.cross(gap,u);normal_b=np.cross(gap,v)
            sa=np.linalg.norm(normal_a,axis=1);sb=np.linalg.norm(normal_b,axis=1)
            good=(sa>.08*span)&(sb>.08*span)
            if good.sum()<4:continue
            # A point behind either camera is not a physical match. Near-parallel rays
            # carry poor depth precision: avoid extracting numerical depth there.
            dot=np.einsum('ij,ij->i',u,v);det=1.-dot*dot
            p=u@gap;q=v@gap
            along=(p-dot*q)/np.maximum(det,1.e-8)
            back=(dot*p-q)/np.maximum(det,1.e-8)
            valid=(det<.0025)|((along>0)&(back>0))
            err=np.abs(np.einsum('ij,ij->i',normal_a,v))
            sigma=np.sqrt((aa[:,3]*sb)**2+(bb[:,3]*sa)**2)
            score=valid/(1.+(err/np.maximum(1.e-6,sigma))**2)
            strength=.50*np.median(score[good])+.50*score[good].mean()
            frames[i,j]=int(good.sum())
            support[i,j]=strength*min(1.,good.sum()/13.)
    return support,frames
def soft_route(z,items,visual,cal,config,topology,physical):
    if topology!='overlap' or not cal or not visual.size:return physical
    from context101 import bridge
    votes,observed=consistency(*items,cal)
    # A weak, bounded adjustment to visual ranking. No single flat-floor assumption.
    time=1./(1.+(np.maximum(z['gap'],0)/2.)**2)
    delta=.15*votes+.035*z['sync']+.035*np.minimum(1.,observed/12.)
    return bridge(visual+config['tm']*time+delta,z,config['bridge'])
def learned_route(z,portable,physical,velocity,model,mode):
    terms=[z[k] for k in ['raw','os','dino_raw','dino','palette']]+[portable]
    if mode=='calibrated':terms+=[physical,velocity]
    return np.stack(terms,axis=-1)@np.asarray(model[mode]['image']['beta'])
