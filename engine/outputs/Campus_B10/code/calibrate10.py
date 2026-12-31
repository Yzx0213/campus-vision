"""Measure predicted tight person box relative to the projected tracking box, dev only."""
from sil10 import *
def collect():
    verify_base()
    p=WORK/'models/yolo11s-seg.pt';require(p,PROTOCOL['model']['seg_sha256'])
    model=YOLO(str(p),task='segment')
    stats=[]
    for c in (23,24,12,15):
        pairs=[]
        d=plan('B8','dev',c)
        subset={k:[g[i] for i in np.rint(np.linspace(0,len(g)-1,10)).astype(int)] for k,g in d.items() if g}
        stream=iter(chips(c,subset))
        from itertools import islice
        while True:
            pack=list(islice(stream,BS))
            if not pack:break
            images,meta=zip(*pack)
            out=model.predict(list(images),device=0,imgsz=SIZE,rect=False,retina_masks=True,classes=[0],conf=CONF,
                              iou=.65,max_det=8,batch=BS,verbose=False,save=False,quantize=16)
            for obj,(_,_,b) in zip(out,meta):
                if not len(obj.boxes):continue
                z=obj.boxes.xyxy.cpu().numpy()
                wh=b[2:]-b[:2]
                delta=((z[:,:2]+z[:,2:])-(b[:2]+b[2:]))*.5/wh
                ratio=(z[:,2:]-z[:,:2])/wh
                ok=(abs(delta[:,0])<=.20)&(abs(delta[:,1])<=.18)&(ratio[:,1]>=.70)&(ratio[:,1]<=1.25)
                if ok.sum()!=1:continue
                pairs.append(np.r_[ratio[ok][0],delta[ok][0]])
        if not pairs:raise RuntimeError(c)
        values=np.asarray(pairs)
        r=dict(camera=c,n=len(pairs),**{k:list(np.round(np.quantile(values[:,i],[.1,.5,.9]),5)) for i,k in enumerate(('width','height','dx','dy'))})
        print(r,flush=True);stats.append(r)
        dump(RESULT/'projected_box_dev.json',stats)
if __name__=='__main__':collect()
