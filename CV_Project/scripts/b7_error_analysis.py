"""Per-frame region count and size diagnostics. No identity or RGB is retained in these tables."""
from collections import Counter
from b7_common import *
from b7_crosscheck import overlaps
from b7_display import b6_array
from src.analytics.metrics_analytics import _point_in_polygon

def count_by_roi(events,rois,length):
    by_frame={r['name']:[set() for _ in range(length)] for r in rois}
    for frame,key,(x1,y1,x2,y2) in events:
        assert 0<=frame<length
        for roi in rois:
            if _point_in_polygon(((x1+x2)/2,y2),roi['polygon']):
                by_frame[roi['name']][frame].add(key)
    return {r:np.array([len(v) for v in frames]) for r,frames in by_frame.items()}

def by_height(arr,g):
    counts=Counter();tp=Counter()
    labels=('50-99','100-199','200+')
    boxes=arr[arr[:,5]>=.05]
    for frame,ann in g.items():
        if not ann:continue
        idx=np.searchsorted(boxes[:,0],[frame,frame+1])
        pred=boxes[idx[0]:idx[1]]
        matrix=overlaps(pred[:,1:5],ann)
        bins=[]
        for obs in ann:
            _,t,_,b=obs['bbox_xyxy']
            key=labels[int(b-t>=100)+int(b-t>=200)]
            bins.append(key)
            counts[key]+=1
        for i in np.argsort(-pred[:,5],kind='stable'):
            j=matrix[i].argmax()
            if matrix[i,j]>=.5:
                tp[bins[j]]+=1
                matrix[:,j]=-1.
    return [dict(height_px=k,gt=counts[k],tp=tp[k],fn=counts[k]-tp[k],recall=round(tp[k]/counts[k],6) if counts[k] else None) for k in labels]

def main():
    lock=check_lock()
    audit=rows(E/'detection_counts.csv')
    occupying=[];details=[];cases=[]
    for split in ('test','fresh'):
        for scene,nums in PAIRS.items():
            cams={c['id']:c for c in yaml_load(ROOT/'configs'/SPECS[scene])['cameras']}
            for c in nums:
                ids=frame_list(c,split)
                g=gt(c,ids);regular,ignore=gt(c,ids,'h50')
                rois=cams[f'cam_{c}']['rois']
                feed=((i,r['gt_id'],r['bbox_xyxy']) for i,ann in g.items() for r in ann)
                truth=count_by_roi(feed,rois,len(ids))
                predictions={}
                for version in ('B6','B7'):
                    if version=='B6':a=b6_array(c,split)
                    else:a=get_prediction(split,lock['tag'],c)
                    bands=by_height(a,regular)
                    baseline=next(r for r in audit if r['split']==split and r['version']==version and int(r['cam'])==c)
                    for k in ('tp','fn'):assert sum(r[k] for r in bands)==int(baseline[k]),(split,c,k,version)
                    details.extend(dict(split=split,scene=scene,cam=c,version=version,**r) for r in bands)
                    p=OLD if version=='B6' and split=='test' else E
                    alltracks=load(p/f'{split}/{version}_cam_{c}.json')['tracklets']
                    stream=((o['frame_idx'],t['local_track_id'],o['bbox_xyxy']) for t in alltracks for o in t['observations'])
                    result=count_by_roi(stream,rois,len(ids))
                    predictions[version]=result
                    for name,y in truth.items():
                        x=result[name]
                        err=x-y
                        occupying.append(dict(split=split,scene=scene,cam=c,roi=name,version=version,frames=len(y),
                            true_mean=y.mean(),track_mean=x.mean(),mae=float(np.abs(err).mean()),
                            rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),exact=float((err==0).mean())))
                # Two reproducible examples per camera from the first configured region.
                main_roi=rois[0]['name']
                y=truth[main_roi];a=predictions['B6'][main_roi];b=predictions['B7'][main_roi]
                delta=np.abs(a-y)-np.abs(b-y)
                for kind,i in [('greatest_gain',delta.argmax()),('largest_remaining_error',np.abs(b-y).argmax())]:
                    cases.append(dict(split=split,scene=scene,cam=c,roi=main_roi,example=kind,offset=int(i),
                        source_frame=ids[i],sec_at_10fps=i/10.,gt=y[i],B6=a[i],B7=b[i]))
    write_csv(E/'roi_counts.csv',occupying)
    write_csv(E/'roi_examples.csv',cases)
    write_csv(E/'size_bins.csv',details)
    for s in ('test','fresh'):
        for v in ('B6','B7'):
            print(s,v,'8 ROIs MAE',mean([r for r in occupying if r['split']==s and r['version']==v],'mae'),flush=True)
if __name__=='__main__':main()
