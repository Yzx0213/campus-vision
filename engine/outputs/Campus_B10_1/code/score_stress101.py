"""Post-seal evaluator. Validate the two unperturbed references on every track."""
from stress101 import *
from transfer_metrics101 import report,read_prediction
import adaptive_metric101 as adapted
def run(extra):
    tag='extension_stress' if extra else 'stress'
    spec=verify();seal=load(filename(extra))
    must(LOCK,seal['policy'])
    mdl=load(adapted.AEXTRA if extra else adapted.AMAIN)
    old={(r['clip'],r['scene']):r for r in mdl['reports']}
    if extra:
        from expand101 import enable,XPAIR
        from score_transfer101 import scopes,verified,ground_ext,map_tracklets_to_gt,XSEAL
        enable();scope=scopes();main=verified();key=sha(XSEAL)
    else:
        scope={k:[k] for k in PAIR}
        scope.update(overall=list(PAIR),known=KNOWN,unseen=[k for k in PAIR if k not in KNOWN])
        main=load(R/'seal.json')
    assert spec['created']<=seal['completed']<=main['completed']
    assert len(seal['reports'])==len(old) and set((r['clip'],r['scene']) for r in seal['reports'])==set(old)
    def truth(rec,th):
        s=rec['clip'];sc=rec['scene']
        keys,order,gates,aux=read_prediction(path(s,sc),rec)
        kk,left,_,_=read_prediction(adapted.path(s,sc),old[s,sc])
        assert kk==keys
        for m,ab in [('portable','portable'),('physical','calibrated')]:
            for a,b in zip(order[m+'_base'],left[ab+'_fixed']):np.testing.assert_array_equal(a,b)
        if extra:
            gt={};tr={}
            for j,c in enumerate(XPAIR[sc]):
                name=f'cam_{c}';items=selected(s,c);assert list(items)==keys[j]
                tr[name]=[dict(**{**r,'tracklet_key':k}) for k,r in items.items()]
                gt[name]=ground_ext(s,c,key)
            link=map_tracklets_to_gt(tr,gt,iou_thresh=.50,min_match_ratio=th)
            y=[np.asarray([link[k] if link.get(k) is not None else -1 for k in g],int) for g in keys]
        else:
            previous,y=labels(s,sc,th);assert previous==keys
        return keys,y,order,gates,aux
    contrasts=[(m+'_'+k,m+'_base') for m in MODES for k in ['selected','all_times','competition',*CLOCK.values()]]
    contrasts.extend((m+'_competition',m+'_all_times') for m in MODES)
    report(R/tag,seal['reports'],scope,truth,contrasts)
    print('Verified two synchronous baselines per block.',tag,len(old),flush=True)
if __name__=='__main__':run('--extension' in sys.argv)
