"""Choose one temporal recovery configuration using validation data only."""
from follow101 import *
from score101 import ground
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from continuity101 import continuity
from src.evaluation.det_metrics import evaluate_detection_map
from collections import defaultdict
import argparse
def detector(s,c,a,p,mode):
    d=defaultdict(list);gt=ground(s,c)
    for i,row in enumerate(a):d[int(row[0])].append((tuple(row[1:5]),p[i]))
    h=evaluate_detection_map(d,gt,op_conf_thresh=.35)
    return dict(clip=s,camera=c,method=mode,ap50=h['mAP@0.5'],ap5095=h['mAP@0.5:0.95'],tp=h['tp@0.5'],fp=h['fp@0.5'],fn=h['fn@0.5'])
def measurement(s,c,key,path):
    ids=sample(s,c);gt=ground(s,c)
    q=evaluate_single_cam_mot(path,gt,num_frames=len(ids))
    sv=continuity(path,gt,len(ids),q)
    return dict(clip=s,camera=c,method=key,idf1=q['IDF1'],mota=q['MOTA'],recall=q['recall'],precision=q['precision'],
                switches=q['IDSW'],fragments=q['FM'],fn=q['FN'],fp=q['FP'],gt=sum(map(len,gt.values())),**sv)
def combine(rows,name,scene):
    selected=[r for r in rows if r['method']==name]
    out=dict(scene=scene,method=name,n=len(selected))
    out.update({k:round(np.mean([r[k] for r in selected]),7) for k in ('idf1','mota','recall','precision')})
    out.update({k:sum(r[k] for r in selected) for k in ('switches','fragments','fn','fp','gt','windows','continuous','measured','same80','missed','changed')})
    out['rate']=round(1000*out['switches']/max(1,out['gt']-out['fn']),5)
    out['complete']=round(out['continuous']/max(1,out['windows']),7)
    return out
def metrics(row):
    return ' '.join(str(row[k]) for k in ('method','idf1','mota','recall','switches','continuous','windows','fp','fn'))
def validate():
    sig=sha(Path(__file__))+sha(D/'code/follow101.py')+sha(TMODEL)
    rows=[];h=[]
    for s,sc,cs in clips('valid'):
        for c in cs:
            a=getdet(s,c);p=votes(s,c)
            output=TROOT/f'val/{s}_{c}.json'
            original=tracks_path(s,c)
            ids=sample(s,c)
            key=sig+sha(original)+sha(detpath(s,c))
            if output.exists() and load(output)['key']==key:
                obj=load(output);rows.extend(obj['rows']);h.extend(obj['detection']);continue
            det=[detector(s,c,a,x,k) for k,x in [('raw',a[:,5]),('temporal',p)]]
            h.extend(det);print(s,c,'AP',*[r['ap50'] for r in det],flush=True)
            one=[measurement(s,c,'B8',original)]
            print(c,metrics(one[-1]),flush=True)
            for name,cfg in configs().items():
                result=predict(a,p,ids,c,cfg);audit_tracks(result,ids)
                path=TROOT/f'val/{name}_{s}_{c}.json'
                save(path,dict(tracklets=result));one.append(measurement(s,c,name,path))
                print(c,metrics(one[-1]),flush=True)
            rows.extend(one)
            save(output,dict(key=key,rows=one,detection=det))
    agg=[combine(rows,k,'overall') for k in ['B8',*configs()]]
    base=agg[0]
    for r in agg:
        r['admissible']=r['idf1']>=base['idf1']-.002 and r['mota']>=base['mota']-.008 and r['rate']<=base['rate']*1.32 and r['recall']>=base['recall']-.023
        r['criterion']=round(.55*r['idf1']+.20*r['mota']+.10*r['recall']+.15*r['complete']-.011*r['rate']/max(base['rate'],.001),8)
        print('VAL',metrics(r),r['admissible'],r['criterion'],flush=True)
    eligible=[r for r in agg[1:] if r['admissible']]
    choice=max(eligible or agg[1:],key=lambda row:row['criterion'])
    return rows,agg,h,choice
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--lock',action='store_true');opts=pa.parse_args()
    rows,summary,dets,choice=validate()
    print('SELECT',choice,flush=True)
    if not opts.lock:return
    if TCFG.is_file() or TSEAL.is_file() or (R/'seal.json').exists():raise RuntimeError('Cannot change a sealed policy')
    files={}
    for name,data in [('temporal_validation',rows),('temporal_choice',summary),('temporal_ap',dets)]:
        path=R/(name+'.csv');emit(path,data);files[path.name]=sha(path)
    save(TCFG,dict(created=now(),secondary=True,scope='Separate tracking comparison. No effect on the fixed retrieval gallery or the primary gait comparison. Retain B8 for retrieval.',choice=choice['method'],config=configs()[choice['method']],validation=choice,
          selection='Use admissible alternatives on sequence_2 val only. Further evaluation is secondary even if validation score surpasses B8.',
          model=sha(TMODEL),tables=files,code={s:sha(D/f'code/{s}.py') for s in ['pick_follow101','temporal101','learn_temporal101','follow101','seal_follow101','score_follow101']}))
if __name__=='__main__':main()
