"""Describe misses without rematching tracks, on already committed detections.
A ground-truth box may have more than one possible prediction. The converse is
true as well, so these are localization opportunities, not detector recall.
"""
from common101 import *
from src.tracking.offline_refine import iou
from src.evaluation.scout_gt import load_scout_mot_gt
from collections import Counter
SIZES=['under30','30_49','50_79','80_119','120plus']
OUT=['high','low','loose','absent']
def bins(boxes,g,n):
    # For every GT box, count presence of any admissible prediction.
    cuts=np.searchsorted(boxes[:,0],np.arange(n+1));hist=np.zeros((5,3,4),dtype=np.int64)
    for i in range(n):
        truth=g.get(i,[])
        if not truth:continue
        b=boxes[cuts[i]:cuts[i+1]]
        t=np.asarray([r['bbox_xyxy'] for r in truth])
        heights=np.searchsorted([30,50,80,120],t[:,3]-t[:,1],side='right')
        near_edge=(t[:,:2]<=1).any(1)|(t[:,2:]>=np.array([1919,1079])).any(1)
        overlap=iou(t,t);np.fill_diagonal(overlap,0.)
        cls=np.where(near_edge,2,(overlap.max(1)>=.2).astype(int))
        state=np.full(len(t),3)
        if len(b):
            ov=iou(t,b[:,1:5])
            score=b[:,5]
            for target,ok in [(2,(ov>=.20)&(score>=.05)),(1,(ov>=.50)&(score>=.05)),(0,(ov>=.50)&(score>=.35))]:
                state[ok.any(1)]=target
        np.add.at(hist,(heights,cls,state),1)
    assert hist.sum()==sum(map(len,g.values()))
    return hist
def collect(group):
    if group=='distance':
        from distance_score101 import verified,read_output,check,truth,scene
        z=verified();side=check()['side']
        for rec in z['cameras']:
            s,c=rec['clip'],rec['camera'];gt,ids=truth(s,c)
            runs=[('original','old',960),('resolution','old',side),('fine960','far',960),('fine','far',side)]
            for name,model,sz in runs:
                a,_=read_output(s,c,model,sz,ids)
                yield scene(c),s,c,name,bins(a,gt,len(ids))
        return
    if group=='new':
        assert len(load(R/'seal.json')['banks'])==16
        trial=FRESH;pair=PAIR
    elif group=='extension':
        assert len(load(R/'extension_seal.json')['reports'])==24
        from expand101 import XPAIR,XTIME,enable
        enable();trial=XTIME;pair=XPAIR
    else:raise ValueError(group)
    for s in trial:
        for label,cams in pair.items():
            for c in cams:
                ids=sample(s,c)
                gt=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_1/cam_{c}.txt',source_frame_ids=ids)
                p=CACHE/f'det/{s}_{c}.npz';must(p,load(CACHE/f'receipts/{s}_{c}.json')['det_file'])
                with np.load(p,allow_pickle=False) as z:
                    assert z['ids'].tolist()==ids
                    yield label,s,c,'original',bins(z['boxes'],gt,len(ids))
def make(group):
    pool=[]
    for label,s,c,name,hist in collect(group):
        pool.append((label,name,hist))
        print('Audited',group,s,c,name,int(hist.sum()),flush=True)
    scenes=sorted({r[0] for r in pool});groups={s:[s] for s in scenes}
    groups['overall']=scenes
    if group!='extension':
        groups.update(known=list(KNOWN),unseen=[s for s in scenes if s not in KNOWN])
    if group=='distance':groups.update(load(D/'design/distance.json')['scopes'])
    rows=[]
    for key,members in groups.items():
        for name in sorted({r[1] for r in pool}):
            hist=sum(h for lab,n,h in pool if n==name and lab in members)
            for size,sub in [('all',hist),('small',hist[:2]),('h50',hist[2:]),*[(v,hist[i:i+1]) for i,v in enumerate(SIZES)]]:
                for j,kind in enumerate(['all','isolated','overlap','border']):
                    counts=(sub.sum(axis=(0,1)) if j==0 else sub[:,j-1].sum(0)).tolist()
                    total=sum(counts)
                    rows.append(dict(scene=key,method=name,segment=size,condition=kind,gt=total,**dict(zip(OUT,counts)),
                         chance35=round(counts[0]/total,7) if total else None,chance05=round(sum(counts[:2])/total,7) if total else None))
    emit(R/group/'localization.csv',rows)
if __name__=='__main__':make(sys.argv[1])
