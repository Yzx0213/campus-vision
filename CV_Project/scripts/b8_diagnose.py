"""Reconstruct identity-switch causes in a fixed camera window from standard MOT events."""
from b8_common import *
from collections import Counter,defaultdict
from src.evaluation.mot_metrics import mm,_xyxy_to_tlwh
from src.tracking.offline_refine import iou
def events(c,s,tracks):
    ids=ids_for(c,s);g=load_data(c,s)
    pred=defaultdict(list);spans={}
    for t in load(tracks)['tracklets']:
        tid=t['local_track_id']
        obs=t['observations']
        spans[tid]=[obs[0]['frame_idx'],obs[-1]['frame_idx']]
        for o in obs:pred[o['frame_idx']].append((tid,o['bbox_xyxy']))
    acc=mm.MOTAccumulator(auto_id=True); summaries={}
    for i in range(len(ids)):
        truth=g.get(i,[]);p=pred[i]
        overlap=iou([t['bbox_xyxy'] for t in truth],[b for _,b in p])
        dist=1.-overlap;dist[dist>.5]=np.nan
        acc.update([t['gt_id'] for t in truth],[k for k,b in p],dist)
    candidates=acc.events
    last={};count=Counter();spanswitch=[]
    for index,event in candidates[candidates['Type'].isin(['SWITCH','MATCH'])].iterrows():
        f=index[0];k=int(event.OId);pid=int(event.HId)
        if event.Type=='SWITCH':
            prev,old=last[k]
            gap=f-prev
            count['switches']+=1
            count['no_break' if gap==1 else 'gap_2_10' if gap<=10 else 'gap_over10']+=1
            inside=spans[pid][0]<=prev and spans[old][1]>=f
            count['simultaneous_tracks' if inside else 'nonoverlap_or_one_new']+=1
            box=next(x['bbox_xyxy'] for x in g[f] if x['gt_id']==k)
            count['boundary']+=int(box[0]<=1 or box[1]<=1 or box[2]>=1919 or box[3]>=1079)
            others=[x['bbox_xyxy'] for x in g[f] if x['gt_id']!=k]
            nearby=bool(others and iou([box],others).max()>=.30)
            count['crowded']+=int(nearby)
            spanswitch.append(dict(cam=c,part=s,frame=f,source_frame=ids[f],prev_offset=prev,gap=gap,overlap_tracks=inside,overlap_people=nearby))
        last[k]=f,pid
    result=dict(part=s,cam=c,**{k:int(count[k]) for k in ('switches','no_break','gap_2_10','gap_over10','simultaneous_tracks','nonoverlap_or_one_new','boundary','crowded')})
    return result,spanswitch

if __name__=='__main__':
    res=[];detail=[]
    for s in ['val','test','fresh']:
        for c in CAMS:
            out,detail_c=events(c,s,track_reference(c,s))
            if s!='val':
                row=next(r for r in rows(E/'all_cameras.csv') if r['split']==s and r['cam']==f'cam_{c}' and r['version']=='B7')
                assert out['switches']==int(row['IDSW'])
            print(out,flush=True)
            res.append(out);detail.extend(detail_c)
    write_csv(B/'switch_causes.csv',res)
    write_csv(B/'switch_offsets.csv',detail)
