"""Secondary analysis. Reuse the primary B8 measurements and independent held-out video blocks."""
from seal_follow101 import *
from pick_follow101 import detector,measurement,combine
def main():
    primary=load(R/'seal.json');assert primary['n_banks']==16
    plan=guard();rec=load(TSEAL);must(TCFG,rec['policy'])
    assert rec['completed']<=primary['completed']
    assert len(rec['sources'])==32
    measured={(r['clip'],int(r['cam'])):r for r in table(R/'new/continuity_by_camera.csv') if r['method']=='B8'}
    per={(r['clip'],int(r['camera'])):r for r in table(R/'new/per_camera.csv')}
    cases={(s,c):sg for s,sg,cs in clips('new') for c in cs}
    assert set(cases)==set(measured)==set(per)
    metrics=[];boxes=[]
    for r in rec['sources']:
        s=r['clip'];c=r['cam'];k=(s,c)
        must(temporal_path(s,c),r['temporal']);must(detpath(s,c),r['detections']);must(tracks_path(s,c),r['original'])
        must(TROOT/f'votes/{s}_{c}.npz',r['p'])
        tag=sha(TSEAL)+sha(R/'new/continuity_by_camera.csv')+sha(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt')
        out=TROOT/f'metrics/{s}_{c}.json'
        if out.exists() and load(out)['token']==tag:
            z=load(out);new=z['new'];ap=z['ap']
        else:
            new=measurement(s,c,'extended_B8',temporal_path(s,c))
            ap=detector(s,c,getdet(s,c),votes(s,c),'temporal')
            save(out,dict(token=tag,new=new,ap=ap))
        old=measured[k];raw=per[k]
        gt=int(raw['gt']);hits=gt-int(old['missed_boxes'])
        b=dict(clip=s,camera=c,method='B8',idf1=float(old['idf1']),mota=float(old['mota']),
            recall=round(hits/max(1,gt),4),precision=round(hits/max(1,hits+int(old['false_boxes'])),4),
            switches=int(old['switches']),fragments=int(old['fragments']),fn=int(old['missed_boxes']),fp=int(old['false_boxes']),gt=gt,
            **{name:int(old[name]) for name in ('windows','continuous','measured','same80','missed','changed')})
        assert b.keys()==new.keys() and b['windows']==new['windows'] and new['gt']==gt
        assert r['added']==(b['fn']-new['fn'])+(new['fp']-b['fp'])
        metrics.extend([b,new])
        boxes.extend([dict(clip=s,camera=c,method='raw',ap50=float(raw['mAP50']),ap5095=float(raw['mAP5095']),
                        tp=int(raw['tp35']),fp=int(raw['fp35']),fn=int(raw['fn35'])),ap])
        print('TEMPORAL',s,c,b['idf1'],new['idf1'],flush=True)
    agg=[];da=[]
    for name in [*PAIR,'known','unseen','overall']:
        include=(KNOWN if name=='known' else [s for s in PAIR if s not in KNOWN] if name=='unseen' else list(PAIR) if name=='overall' else [name])
        subset=[r for r in metrics if cases[r['clip'],r['camera']] in include]
        for method in ['B8','extended_B8']:agg.append(combine(subset,method,name))
        for method in ('raw','temporal'):
            rows=[r for r in boxes if r['method']==method and cases[r['clip'],r['camera']] in include]
            da.append(dict(scene=name,method=method,n=len(rows),ap50=round(np.mean([r['ap50'] for r in rows]),6),
                         ap5095=round(np.mean([r['ap5095'] for r in rows]),6),
                         **{k:sum(r[k] for r in rows) for k in ['tp','fp','fn']}))
    for filename,data in [('temporal_tracks',metrics),('temporal_detection',boxes),('temporal_summary',agg),('temporal_ap',da)]:
        emit(R/f'new/{filename}.csv',data)
    print('Scored',plan['name'],agg[-2:],da[-2:],flush=True)
if __name__=='__main__':main()
