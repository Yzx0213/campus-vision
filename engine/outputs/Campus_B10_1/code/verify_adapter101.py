"""Check both deployment adapters by replay of all sealed bidirectional orders.
Run in a fresh process with experiment intermediates, from the research workspace.
"""
from adaptive_metric101 import *
from transfer_metrics101 import read_prediction
from distance_link101 import match
import metric_local101 as ml
import transfer101 as transfer
def replay():
    count=0;matrices=0;actual=0;rows=[]
    for extra in [False,True]:
        if extra:
            from expand101 import enable,XH,XPAIR
            enable();teams=XPAIR;topos=XH['topology']
            prev={(r['clip'],r['scene']):r for r in load(transfer.XSEAL)['reports']}
        else:
            teams=PAIR;topos={k:'transit' if k=='corridor' else 'overlap' for k in teams}
        for rec in load(AEXTRA if extra else AMAIN)['reports']:
            s,sc=rec['clip'],rec['scene'];cams=teams[sc];topo=topos[sc]
            keys,expected,_,_=read_prediction(path(s,sc),rec)
            items=[selected(s,c) for c in cams];app=[desc(s,c) for c in cams];vis=[read_visual(s,c) for c in cams]
            gaits=[load_gait(s,c,320) for c in cams];cal=[calibrations(c) for c in cams]
            assert keys==[list(q) for q in items]
            def check(pair,expected_pair,name):
                nonlocal matrices,actual
                for j,x in enumerate(pair):
                    if not np.array_equal(x,expected_pair[j]):raise AssertionError((s,sc,j,name,x.shape))
                    matrices+=1;actual+=x.size
            for geom in [None,cal]:
                base,screen,hint,mode=ml.estimate(items,app,vis,cams,geom,topo)
                check(ordinary(base),expected[mode],mode)
                check(ordinary(screen),expected[mode+'_fixed'],mode+'_fixed')
                gait=ml.gait_rerank(base,keys,[dict(v,z=v['z'][:,:1]) for v in gaits],mode)
                check(gait,expected[mode+'_motion'],mode+'_motion')
            key2,orders_,*rest=match(items,app,vis,gaits,cams,cal,topo);assert keys==key2
            for method,ref in [('learned','calibrated'),('learned_free','portable'),('trained_motion','calibrated_motion'),('free_motion','portable_motion')]:
                check(orders_[method],expected[ref],method)
            if extra:
                key3,original,_,_=read_prediction(transfer.path(s,sc),prev[(s,sc)])
                assert key3==keys
                for m in ['routed','motion','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5']:
                    check(orders_[m],original[m],m)
            rows.append(dict(clip=s,scene=sc,tracks=list(map(len,keys))))
            count+=1;print('OK',s,sc,matrices,actual,flush=True)
    assert count==40 and matrices==1184
    save(R/'adapter_verification.json',dict(completed=now(),pairs=count,matrices=matrices,entries=actual,errors=0,
         comparator='Full ordering against sealed predictions in both directions. Live code uses a single temporal order.',
         code={n:sha(D/f'code/{n}.py') for n in ['metric_local101','distance_link101','verify_adapter101']},
         seals={a.name:sha(a) for a in [AMAIN,AEXTRA,transfer.XSEAL]},blocks=rows))
if __name__=='__main__':replay()
