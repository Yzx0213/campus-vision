"""Unsupervised adaptation to one projected track. No recognition or gallery information."""
import numpy as np

def track_reference(window,prior):
    # Centres and dimensions in units of the ORIGINAL projected box.
    matches=[]
    for _,b,result in window:
        if not len(result.boxes):continue
        z=result.boxes.xyxy.numpy()
        wh=np.maximum(1,b[2:]-b[:2])
        delta=((z[:,:2]+z[:,2:])-(b[:2]+b[2:]))*.5/wh
        ratio=(z[:,2:]-z[:,:2])/wh
        keep=(np.abs(delta[:,0])<.32)&(np.abs(delta[:,1])<=.18)&(ratio[:,1]>=.70)&(ratio[:,1]<=1.25)&(ratio[:,0]>=.20)&(ratio[:,0]<=1.18)
        if keep.sum()!=1:continue
        matches.append(np.r_[ratio[keep][0],delta[keep][0]])
    if len(matches)<12:return prior
    center=np.median(matches,axis=0)
    if np.median(np.abs(matches-center),axis=0)[2]>.12:return prior
    center[:2]=np.clip(center[:2],[.40,.75],[.95,1.05])
    center[2:]=np.clip(center[2:],[-.245,-.13],[.245,.13])
    return .80*center+.20*prior
def fill_upper_holes(mask):
    """Fill completely enclosed holes only above the lower 40 percent of a silhouette."""
    import cv2
    a=mask.astype(np.uint8)
    ys=np.flatnonzero(a.any(axis=1))
    if len(ys)<2:return mask
    last=round(ys[0]+.60*(ys[-1]-ys[0]+1))
    bg=np.pad(a,1)
    cv2.floodFill(bg,None,(0,0),2)
    inside=bg[1:-1,1:-1]==0
    count,labels,stats,_=cv2.connectedComponentsWithStats(inside.astype('uint8'),connectivity=8)
    for i in range(1,count):
        x,y,w,h,n=stats[i]
        if y+h<=last:a[labels==i]=1
    return a>0
