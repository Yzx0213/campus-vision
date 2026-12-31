"""Synthetic end-to-end accounting fixtures, independent of the archive."""
from score10 import *
def run():
    rows_=[]
    for i,(identity,base,b10c) in enumerate([(11,1,2),(11,3,1),(15,8,8),(17,3,1),(18,1,1)]):
        rank=np.full(len(NAMES),base,int);rank[1]=b10c
        rows_.append(dict(version='fixture',scene='fixture',part='a' if i%2 else 'b',side=i%2,
                     cutoff=.3,person=identity,rank=rank,ap=1/rank,changed=rank!=base))
    totals,controls=summarize(rows_)
    x=totals[1];ctrl=controls[0]
    assert x['identities']==4 and x['queries']==5 and x['wins']==2 and x['losses']==1 and x['both_wrong']==1 and x['both_correct']==1
    assert np.isclose(x['rank1'],.60) and np.isclose(x['delta'],.2) and np.isclose(x['rank5'],.8)
    assert np.isclose(x['delta_per_person'],.25) and np.isclose(x['delta_map'],(-.5+2/3+2/3)/5)
    assert ctrl['lower']==x['lower'] and ctrl['upper']==x['upper'] and np.isclose(ctrl['difference'],.2)
    labels=np.array([x['person'] for x in rows_])
    arr=np.array([int(x['rank'][1]==1)-int(x['rank'][0]==1) for x in rows_])
    ordered=np.unique(labels);rng=np.random.default_rng(20261229)
    raw=[np.concatenate([arr[labels==p] for p in pids]).mean() for pids in rng.choice(ordered,(10000,len(ordered)),replace=True)]
    assert np.allclose(np.quantile(raw,[.025,.975]),[x['lower'],x['upper']])
    split=split_summary(rows_,4,[8,8],.3,'demo','plaza','a')
    assert split[1]['queries_ab']==3 and split[1]['queries_ba']==2 and split[1]['correct1']==3
    assert split[1]['rank1']==.6666 and split[0]['rank1']==.3333
    empty=split_summary([],0,[0,2],.3,'demo','plaza','b')
    assert empty[1]['rank1'] is None and empty[1]['reid_map'] is None
    print('PASS: identity-grouped bootstrap matched 10,000 direct resamples; wins, losses, hit rates, macro and empty cases.')
if __name__=='__main__':run()
