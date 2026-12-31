"""Experimental metric head. Fit only on sequence_2. The main protocol is not changed."""
from adaptive_metric101 import *
from score101 import labels,quick,packed
def blocks():
    groups=[]
    for s in TRAINING:
        assert seq(s)==2
        for scene in KNOWN:
            cams=PAIR[scene];topology='transit' if scene=='corridor' else 'overlap'
            data=evidence_for(s,scene,cams,topology)
            keys,y=labels(s,scene,.3)
            assert keys==data['keys']
            groups.append((s,data,y))
        print('Fit evidence',s,flush=True)
    return groups
def main():
    if ALOCK.exists() or (R/'seal.json').exists():raise RuntimeError('Do not refit on a scored project')
    data=blocks()
    # Engineering cross-validation only. Some underlying people may occur in more than one block.
    rows=[];folds=4
    for fold in range(folds):
        omit=TRAINING[fold::folds]
        model=learn([q for q in data if q[0] not in omit])
        stats={}
        for s,b,y in data:
            if s not in omit:continue
            for name,o in orders(b,model).items():stats[name]=stats.get(name,np.zeros(4))+quick(y,o)
        for name,result in stats.items():rows.append(dict(fold=fold,held=' '.join(omit),method=name,**packed(result)))
        print('DEV fold',fold,*[int(stats[k][1]) for k in ['portable_fixed','portable','portable_motion','calibrated_fixed','calibrated','calibrated_motion']],flush=True)
    model=learn(data)
    for branch,m in model.items():
        for k,r in m.items():print(branch,k,r['n_query'],r['n_id'],r['n_comparisons'],np.round(r['normalized'],3),flush=True)
    if '--trial' in sys.argv:return
    emit(R/'metric_folds.csv',rows)
    code=['adaptive_metric101','learn_metric101','score_metric101','matrix101','selfmap101','portable101','context101','predict101','transfer_metrics101',
          'common101','score101','quality101','gait101','appearance101','evaluate101']
    save(ALOCK,dict(version='B10.1 supplementary metric learning',created=now(),model=model,
      sources=dict(sequence=2,cameras=[12,15,23,24],parts=TRAINING,threshold=.30),
      intent='Small-data alternative to retraining all DeepGaitV2 weights. Primary comparison is unchanged and uses no supervised weight fitting on the historical review. This branch intentionally learns from that review.',
      caution='Sequence_2 is development only for this supplementary fit. Four time-group folds are descriptive, may share identities and may overlap original detector development. No parameter selection on sequence_1.',
      image='Conditional logistic comparisons against up to 6 hardest labeled negatives per eligible query. Nonnegative weights. Equal per-identity mass. 6 visual/automatic scores, plus 2 calibrated scores when metric camera data is allowed.',
      gait='Keep the image predictor fixed. Fit 4 horizontal part distances and 4 normalized similarities with the original image score as offset. Quality-weighted top-five exchanges only. Trained once on ordered controls, applied unchanged to 5 permutations and a repeated still frame.',
      prior_tables=sha(R/'metric_folds.csv'),code={k:sha(D/f'code/{k}.py') for k in code},
      design={k:sha(D/f'design/{k}.json') for k in ['selfmap','travel_prior','extension_split','split','context_selection']}))
if __name__=='__main__':main()
