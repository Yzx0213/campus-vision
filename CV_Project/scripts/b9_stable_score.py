"""Score the B9-S global variant. Never run selection here."""
from b9_stable import *
from b9_evaluate import aggregate,evaluate_single_cam_mot
def evaluate():
    separated();verify_policy()
    detail=[];summary=[]
    for s in ['val','other']+BENCH+EXTRA:
        for c in CAMS:
            a=detinput(c,s)
            for v in ['B8','B9-S']:
                if v=='B8' and s not in NEW:
                    old=next(r for r in rows(N/'mot.csv') if r['part']==s and int(r['cam'])==c and r['version']==v)
                    r={k:float(old[k]) if '.' in old[k] else int(old[k]) for k in old if k not in ('part','cam','version')}
                else:
                    p=baseline(c,s) if v=='B8' else source(c,s)
                    obj=load(p)
                    if v=='B9-S':
                        assert obj['stats']['lock']==sha(S/'lock.json') and obj['stats']['detector_input']==matrix_hash(a)
                    ids=sids(c,s);g=gt(c,ids)
                    actual=evaluate_single_cam_mot(p,g,num_frames=len(ids))
                    r=match_stats(g,obj['tracklets'])
                    for k in ['IDF1','MOTA','recall','precision','IDSW','FM','FP','FN']:
                        assert abs(actual[k]-r[k])<.00011,(s,c,v,k,actual[k],r[k])
                        r[k]=actual[k]
                detail.append(dict(part=s,cam=c,version=v,**r))
        for v in ['B8','B9-S']:
            group=[x for x in detail if x['version']==v and x['part']==s]
            r=dict(part=s,version=v,frames=sum(len(sids(c,s)) for c in CAMS))
            r.update({k:mean(group,k) for k in ('IDF1','MOTA','precision','recall')})
            r.update({k:sum(t[k] for t in group) for k in ('IDSW','FM','FP','FN','GT','windows','clean','measured','missed','changed','filled','tracks')})
            r['id_rate']=round(1000*r['IDSW']/max(1,r['GT']-r['FN']),6)
            print(s,v,*[r[k] for k in ('IDF1','MOTA','IDSW','FM','clean','windows')],flush=True)
            summary.append(r)
        write_csv(S/'mot.csv',detail);write_csv(S/'summary.csv',summary)
    print('B9-S EVALUATED',flush=True)
if __name__=='__main__':evaluate()
