"""Sensitivity of retrieval to competing IoU labels, evaluated after prediction.
Competition means that an observation has multiple eligible annotations.
It does not assume that any particular annotation is wrong.
"""
from common101 import *
from score101 import labels,ground
from evaluate101 import read_pred
from src.tracking.offline_refine import iou
from collections import Counter
def ambiguity(item,g,pid):
    votes=Counter();collisions=0
    obs=item['observations']
    for r in obs:
        gt=g.get(r['frame_idx'])
        if not gt:continue
        ov=iou([r['bbox_xyxy']],[x['bbox_xyxy'] for x in gt])[0]
        j=np.argmax(ov)
        if ov[j]>=.5:votes[gt[j]['gt_id']]+=1
        collisions+=int((ov>=.5).sum()>1)
    n=len(obs);ok=sum(votes.values())
    best=votes.most_common(2);runner=best[1][1] if len(best)>1 else 0
    if pid>=0:assert votes[pid]>=.30*n-1.e-7
    return dict(mapped=int(pid>=0),frames=n,overlap=ok,competing=collisions,split_votes=int(runner>=.15*n),
        many=int(ok>0 and collisions>=.25*ok),complete=int(pid>=0 and votes[pid]>=.5*n))
def run(part):
    seal=load(R/('seal.json' if part=='new' else f'predictions_{part}.json'))
    tracks=[];queries=[]
    for entry in seal['banks']:
        s,name=entry['clip'],entry['scene']
        keys,ranks,_,_=read_pred(s,name,entry);names,y=labels(s,name,.30)
        assert keys==names
        for j,c in enumerate(PAIR[name]):
            tr=selected(s,c);gt=ground(s,c)
            for i,k in enumerate(keys[j]):
                pid=y[j][i];v=ambiguity(tr[k],gt,pid)
                tracks.append(dict(scene=name,**v))
                if pid<0 or not (y[1-j]==pid).any():continue
                row=dict(scene=name,ambiguous=bool(v['many'] or v['split_votes']),strong=bool(v['complete']))
                for m in ('reference','proposed','quality_multi','auto'):
                    row[m]=int(pid==y[1-j][ranks[m][j][i,0]])
                queries.append(row)
        print('Checked',part,s,name,flush=True)
    out=[];totals=[]
    for scene in sorted({x['scene'] for x in tracks})+['overall']:
        choose=lambda r:scene=='overall' or scene==r['scene']
        sub=[r for r in tracks if choose(r)]
        totals.append(dict(split=part,scene=scene,n=len(sub),**{k:sum(t[k] for t in sub) for k in list(sub[0])[1:]}))
        for cat in ('all','ambiguous','clear'):
            data=[r for r in queries if choose(r) and (cat=='all' or r['ambiguous']==(cat=='ambiguous'))]
            out.append(dict(split=part,scene=scene,kind=cat,n=len(data),**{k:sum(r[k] for r in data) for k in ['strong','reference','proposed','quality_multi','auto']}))
    emit(R/part/'vote_ambiguity.csv',out);emit(R/part/'vote_counts.csv',totals)
    print(part,totals[-1],out[-3:],flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:run(part)
