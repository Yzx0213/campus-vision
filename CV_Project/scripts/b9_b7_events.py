"""Cross-check B7 and B9-S switches from saved predictions and only export local track numbers."""
from b9_common import *
from b9_quick import match_stats
from src.tracking.offline_refine import iou
def export(v):
    shared=v=='B9-S'
    output=[]
    for c in CAMS:
        tr=load(N/f'stable/tracks/test_{c}.json' if shared else track_reference(c,'test'))['tracklets']
        g=truth(c,'test');ids=seq(c,'test')
        e,notes=match_stats(g,tr,details=True)
        old=next(r for r in rows(N/'stable/mot.csv' if shared else B/'mot.csv') if r['part']=='test' and r.get('method',r.get('version'))==v and int(r['cam'])==c)
        for k in ('IDSW','FM','FP','FN'):assert int(old[k])==e[k],(c,k,old[k],e[k])
        for f,i,j in notes:
            after=tr[j]['local_track_id'];before=tr[i]['local_track_id']
            o=next(o for o in tr[j]['observations'] if o['frame_idx']==f)
            persons=[t['bbox_xyxy'] for t in g[f]]
            crowded=bool(len(persons)>1 and np.sort(iou([o['bbox_xyxy']],persons)[0])[-2]>=.25)
            output.append(dict(part='test',cam=c,version=v,frame=f,source=ids[f],before=before,after=after,crowded=crowded,interpolated=bool(o.get('interpolated'))))
    write_csv(N/'stable/switches.csv' if shared else N/'switches_b7.csv',output)
    print(v,'EVENTS',len(output),flush=True)
if __name__=='__main__':
    for v in ('B7','B9-S'):export(v)
