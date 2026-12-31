"""One full-frame pass, an optional second scale and a pretrained control.
No scene IDs, label files or frame numbers are needed to combine detections.
"""
from common101 import *
from detailfront101 import detection,network,HQFILE,stream
from src.tracking.offline_refine import iou
ARMS={'base':('base',),'tile':('tile',),'stock':('stock',),'dual':('base','tile'),
      'blend':('base','stock'),'triple':('base','tile','stock')}
def weights(source):
    if source=='stock':
        meta=load(D/'design/generic_detector.json')
        f=PRE/meta['weights'];must(f,meta['sha256']);return f,1920
    if source in ('base','tile'):
        must(HQFILE,load(D/'design/distance_policy.json')['weights']);return HQFILE,1280
    raise ValueError(source)
def suppress(a,limit=.65):
    """Greedy, stable, CPU non-maximum suppression with no GPU tie breaking."""
    if len(a)<2:return a
    import torch
    from torchvision.ops import nms
    # Stable rank becomes the score for NMS; never feed a modified order onward.
    order=np.argsort(-a[:,5],kind='stable')
    scores=torch.arange(len(a),0,-1,dtype=torch.float64)
    x=torch.from_numpy(np.ascontiguousarray(a[order,1:5],dtype=np.float64))
    kept=nms(x,scores,limit).numpy()
    return a[order[kept]]
ORIGINS=((0,0),(832,0),(0,440),(832,440))
def cropped(model,ids,fetch):
    output=[]
    for i,im in stream(range(len(ids)),fetch):
        if im.shape!=(1080,1920,3):raise ValueError('Input must be letterboxed first')
        parts=[np.ascontiguousarray(im[y:y+640,x:x+1088]) for x,y in ORIGINS]
        groups=model.detect_batch(parts,conf=.001)
        assert len(groups)==4
        raw=[]
        for (x,y),pred in zip(ORIGINS,groups):
            for d in pred:
                a,b,c,e=d.bbox_xyxy
                # Only the tile owning the centre submits a detection. Reject boxes
                # cut off at interior seams, but allow truncation at the true border.
                if ((x+(a+c)/2>=960)!=(x>0)) or ((y+(b+e)/2>=540)!=(y>0)):continue
                if (x and a<1) or (y and b<1) or (not x and c>1087) or (not y and e>639):continue
                raw.append([i,a+x,b+y,c+x,e+y,d.conf])
        if raw:output.append(suppress(np.asarray(raw,dtype=float)))
    return np.vstack(output) if output else np.empty((0,6),float)
def raw_pass(net,source,ids,fetch):
    if source=='tile':return cropped(net,ids,fetch)
    return detection(net,ids,fetch,1920 if source=='stock' else 1280)
def fusion(blocks,n):
    """Reward agreement between distinct views of one frame, never across time.
    An unsupported detection keeps 90% of its confidence, a corroborated box gets
    the mean support of the other models. Coordinates follow the winning box.
    """
    if len(blocks)==1:return blocks[0]
    limits=[np.searchsorted(a[:,0],range(n+1)) for a in blocks]
    output=[]
    for j in range(n):
        groups=[a[l[j]:l[j+1]] for a,l in zip(blocks,limits)]
        support=[np.zeros(len(x)) for x in groups]
        for k,z in enumerate(groups):
            if not len(z):continue
            for r in range(k):
                p=groups[r]
                if not len(p):continue
                ok=iou(z[:,1:5],p[:,1:5])>=.55
                support[k]+=np.where(ok,p[None,:,5],0.).max(1)
                support[r]+=np.where(ok,z[:,None,5],0.).max(0)
        rescored=[]
        for a,b in zip(groups,support):
            if not len(a):continue
            x=a.copy();p=x[:,5];bonus=b/(len(blocks)-1)
            x[:,5]=np.clip(p*(.90+.10*bonus)+.18*(1.-p)*np.minimum(p,bonus),.001,1.)
            rescored.append(x)
        if rescored:output.append(suppress(np.vstack(rescored),.55))
    return np.vstack(output) if output else np.empty((0,6),float)
def run(method,ids,fetch,report=lambda s:None):
    import gc,torch
    blocks=[]
    for name in ARMS[method]:
        report(name)
        weight,size=weights(name)
        net=network(weight,size)
        blocks.append(raw_pass(net,name,ids,fetch))
        del net
        gc.collect();torch.cuda.empty_cache()
    return fusion(blocks,len(ids))
