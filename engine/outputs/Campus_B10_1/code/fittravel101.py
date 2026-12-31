"""Fit a two-camera floor transform using only the original B8 route-training frame ranges."""
from common101 import *
from src.evaluation.scout_gt import load_scout_mot_gt
import cv2
from collections import defaultdict
def fit():
    calib={};spans=load(B8/'priors.json')['spans']
    assert spans==[[20,960],[4480,6720]]
    samples=defaultdict(list);velocities=[];direction=[];entry=[];destination=[]
    for t0,t1 in spans:
        pool=[]
        for c in PAIR['corridor']:
            g=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_2/cam_{c}.txt',source_frame_ids=list(range(t0,t1)))
            byid=defaultdict(list)
            for f,obs in g.items():
                for v in obs:
                    l,t,r,b=v['bbox_xyxy'];x,y,z=v['world_xyz']
                    byid[v['gt_id']].append([f/10.,x,y])
                    if l<=.5 or r>=1919 or b>=1079:continue
                    samples[c].append([(l+r)/3840.,b/1080.,x,y])
            pool.append({p:np.array(sorted(a)) for p,a in byid.items() if len(a)>=3})
        for k in pool[0].keys()&pool[1].keys():
            a,b=(q[k] for q in pool);fwd=a[0,0]<b[0,0]
            i,j=(a[-1],b[0]) if fwd else (a[0],b[-1])
            tm=abs(i[0]-j[0]);d=j[1:]-i[1:];length=np.linalg.norm(d)
            if tm>.5 and length>1.:
                velocities.append(length/tm);direction.append(d/length)
                entry.append(i[1:]);destination.append(j[1:])
    for c,z in samples.items():
        x=np.asarray(z,float)
        cv2.setRNGSeed(101)
        # Sample uniformly in image space. Long stationary tracks otherwise dominate fitting.
        _,indices=np.unique(np.round(x[:,:2]*np.array([180,100])),axis=0,return_index=True)
        selected=x[np.sort(indices)]
        h,inlier=cv2.findHomography(selected[:,:2],selected[:,2:],cv2.RANSAC,.7,maxIters=8000,confidence=.999)
        pred=cv2.perspectiveTransform(x[:,None,:2].copy(),h)[:,0]
        errors=np.linalg.norm(pred-x[:,2:],axis=1)
        calib[c]=dict(transform=h.tolist(),points=len(x),cells=len(selected),inliers=int(inlier.sum()),
                      median_error=float(np.median(errors)),p90_error=float(np.percentile(errors,90)))
        print(c,calib[c]['points'],calib[c]['cells'],calib[c]['median_error'],calib[c]['p90_error'])
    median=np.median(direction,axis=0);median/=np.linalg.norm(median)
    meta=dict(description='Supplementary transition-time prior. Trained only on prior B8 route windows. No re-identification encoder updates.',
          spans=spans,sequence=2,events=len(velocities),transforms=calib,direction=median.tolist(),
          origin=np.median(entry,axis=0).tolist(),destination=np.median(destination,axis=0).tolist(),
          median_speed=float(np.median(velocities)),quartiles=np.percentile(velocities,[25,75]).tolist(),
          code=sha(Path(__file__)))
    print('events',len(velocities),'speed',meta['median_speed'],meta['quartiles'])
    path=D/'design/travel_prior.json'
    if path.exists() and load(path)!=json.loads(json.dumps(meta)):raise ValueError('train-time fit changed')
    save(path,meta)
if __name__=='__main__':fit()
