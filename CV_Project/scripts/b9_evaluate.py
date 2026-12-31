"""Official motmetrics plus a separate per-window checker. No inference is launched by this script."""
from b9_common import *
from b9_quick import match_stats
from b9_inference import check_mot
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.tracking.offline_refine import iou
import argparse
def measured(c,s,v,g):
    p=lastfile(c,s,v)
    doc=load(p);tr=doc['tracklets']
    assert doc['stats']['processed_frames']==len(seq(c,s))
    if v=='B9':
        assert doc['stats']['lock']==sha(N/'lock_mot.json')
        assert doc['stats']['detector_input']==matrix_hash(dets(c,s))
    raw=evaluate_single_cam_mot(p,g,num_frames=len(seq(c,s)))
    diag,sw=match_stats(g,tr,details=True)
    for key in ('IDF1','MOTA','FN','FP','IDSW','FM'):
        if abs(raw[key]-diag[key])>.00011:raise AssertionError((s,v,c,key,raw[key],diag[key]))
    for k in ('IDF1','MOTA','recall','precision'):diag[k]=raw[k]
    if v=='B8' and s in KNOWN:
        ref=next(r for r in rows(B/'mot.csv') if r['part']==s and r['method']=='B8' and int(r['cam'])==c)
        for k in ('IDF1','MOTA','FN','FP','IDSW','FM','filled'):assert float(ref[k])==diag[k]
        prev=next(r for r in rows(B/'blocks_per_camera.csv') if r['part']==s and r['method']=='B8' and int(r['cam'])==c and r['seconds']=='5')
        for k in ('windows','clean','missed','changed'):assert int(prev[k])==diag[k]
    alerts=[]
    for f,i,j in sw:
        now=tr[j]['local_track_id'];before=tr[i]['local_track_id']
        o=next(o for o in tr[j]['observations'] if o['frame_idx']==f)
        other=[t['bbox_xyxy'] for t in g[f]]
        crowded=bool(len(other)>1 and np.sort(iou([o['bbox_xyxy']],other)[0])[-2]>=.25)
        alerts.append(dict(part=s,cam=c,version=v,frame=f,source=seq(c,s)[f],before=before,after=now,crowded=crowded,interpolated=bool(o.get('interpolated'))))
    return dict(part=s,cam=c,version=v,**diag),alerts

def aggregate(data,part,version):
    sub=[r for r in data if r['version']==version and r['part']==part]
    assert len(sub)==4
    summary={k:mean(sub,k) for k in ('IDF1','MOTA','precision','recall')}
    summary.update({k:sum(r[k] for r in sub) for k in ('IDSW','FM','FP','FN','GT','windows','clean','measured','missed','changed','filled','tracks')})
    rate=1000*summary['IDSW']/max(1,summary['GT']-summary['FN'])
    return dict(part=part,version=version,frames=sum(len(seq(c,part)) for c in CAMS),**summary,id_rate=round(rate,6))
def evaluate():
    check_mot();check_separation()
    detail=[];summary=[];events=[]
    for s in ['val']+BENCH:
        for c in CAMS:
            g=truth(c,s)
            for v in ('B8','B9'):
                r,notes=measured(c,s,v,g)
                detail.append(r);events.extend(notes)
        for v in ('B8','B9'):
            r=aggregate(detail,s,v);summary.append(r)
            print(s,v,*[r[k] for k in ('IDF1','MOTA','IDSW','FM','FN','FP','clean','missed','id_rate')],flush=True)
        write_csv(N/'mot.csv',detail);write_csv(N/'summary.csv',summary);write_csv(N/'switches.csv',events)
    print('MOT ASSESSED',flush=True)
if __name__=='__main__':evaluate()