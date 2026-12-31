"""Secondary two-stage scoring with motion and appearance kept separate."""
from adaptive_metric101 import *
from transfer_metrics101 import read_prediction,report
from score101 import labels
def run(extra):
    dest=AEXTRA if extra else AMAIN
    spec=guard();must(ALOCK,load(dest)['policy']);must(R/'metric_folds.csv',spec['prior_tables'])
    if extra:
        from expand101 import enable,XH,XTIME,XPAIR
        from score_transfer101 import scopes,verified,ground_ext,map_tracklets_to_gt,XSEAL
        enable()
        teams=XPAIR;group=scopes();stamp=verified();digest=sha(XSEAL)
        folder=R/'extension_metric'
    else:
        teams=PAIR
        group={k:[k] for k in teams};group.update(overall=list(teams),known=KNOWN,unseen=[k for k in teams if k not in KNOWN])
        stamp=load(R/'seal.json')
        folder=R/'metric'
    assert load(dest)['completed']<=stamp['completed']
    assert len(load(dest)['reports'])==4*len(teams)
    def data(rec,th):
        s,sc=rec['clip'],rec['scene']
        keys,orders_,gates,extra_=read_prediction(path(s,sc),rec)
        if extra:
            gt={};tracks_={}
            for k,c in enumerate(teams[sc]):
                tag=f'cam_{c}';items=selected(s,c);assert list(items)==keys[k]
                tracks_[tag]=[dict(**{**t,'tracklet_key':key}) for key,t in items.items()]
                gt[tag]=ground_ext(s,c,digest)
            links=map_tracklets_to_gt(tracks_,gt,iou_thresh=.50,min_match_ratio=th)
            y=[np.asarray([links[n] if links.get(n) is not None else -1 for n in names],int) for names in keys]
        else:
            previous,y=labels(s,sc,th);assert previous==keys
        selection={k[len(mode)+1:]:v for k,v in orders_.items() if k.startswith(mode+'_')}
        selection['learned']=orders_[mode]
        return keys,y,selection,gates,extra_
    for mode in ('portable','calibrated'):
        print(mode,flush=True)
        report(folder/mode,load(dest)['reports'],group,data,[('learned','fixed'),('motion','learned'),('motion','fixed'),('motion','still'),('motion','shuffle_mean')])
if __name__=='__main__':run('--extension' in sys.argv)
