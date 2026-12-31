"""Audit annotations for selected windows after scoring. No change to released labels or rankings."""
from probe_scoring import *
from collections import Counter
def audit_track(t,frames,gt,pid):
    votes=Counter()
    for obs in t.observations:
        if obs.source_frame not in frames:continue
        value=0;chosen=None
        for cand in gt.get(obs.frame_idx,[]):
            iou=compute_iou_xyxy(obs.bbox_xyxy,cand['bbox_xyxy'])
            if iou>value:chosen=cand['gt_id'];value=iou
        if value>=.50:votes[chosen]+=1
    n=len(frames)
    best,count=votes.most_common(1)[0] if votes else (None,0)
    who=best if count/n>=.8 else None
    if pid is None:status='no_original_mapping'
    elif who==pid:status='agrees80'
    elif who is not None:status='another80'
    elif sum(votes.values())<.8*n:status='low_frame_match'
    else:status='mixed'
    return who,dict(status=status,total=n,matched=sum(votes.values()),support=votes[pid] if pid is not None else None)
def main():
    validate_release()
    # This sensitivity test keeps the same set of valid candidates, including unlabeled distractors.
    banks,refs=get_inputs()
    signals,norm=matrices('deep_g3',banks,refs)
    hist={r['case']:r for r in rows(EVID/'outcomes.csv') if r['phase']=='retry' and r['cutoff']=='0.3' and r['model']=='deep_g3' and r['condition']=='full'}
    decisions=[];checks=[];n_all=0
    for s in TEST:
        group,bk,b,names=banks[s]
        gt={f'cam_{c}':past.gt(c,past.st.sids(c,s)) for c in PAIRS['plaza']}
        mp=past.map_tracklets_to_gt(group,gt,iou_thresh=.5,min_match_ratio=.30)
        window={};g,_,mask=signals[s]
        for side,c in enumerate(PAIRS['plaza']):
            for i,k in enumerate(names[side]):
                if (s,c,k) in refs:
                    alt,fr=refs[s,c,k]
                    window[k],row=audit_track(bk.e.tracks[side][i],fr,gt[f'cam_{c}'],mp[k])
                    checks.append(dict(part=s,cam=c,retry=alt,**row))
        for side,c in enumerate(PAIRS['plaza']):
            for i,k in enumerate(names[side]):
                ii=np.flatnonzero((mask.T if side else mask)[i])
                if not len(ii):continue
                case=hashlib.sha256(f'B8/{s}/plaza/{side}/{i}/B10'.encode()).hexdigest()[:12]
                if case not in hist or hist[case]['competitive']!='1':continue
                n_all+=1
                truth=np.array([mp[t]==mp[k] for t in names[1-side]])
                new=np.array([window[k] is not None and window.get(t)==window[k] for t in names[1-side]])
                clean=(mp[k]==window[k]) and bool(np.any((truth&new)[ii]))
                assert int(clean)==int(hist[case]['aligned80'])
                r1=ii[np.argsort(-(g[0].T if side else g[0])[i,ii],kind='stable')]
                r2=ii[np.argsort(-(b.T if side else b)[i,ii],kind='stable')]
                assert metrics(truth,r1)[0]==int(hist[case]['standalone'])
                flags=dict(case=case,part=s,cam=c,n_candidates=len(ii),joint_support80=int(clean),
                      source_agrees=int(mp[k]==window[k]),positive_exists=int(new[ii].any()),
                      same_positive_set=int(np.array_equal(truth[ii],new[ii])),original_gait=metrics(truth,r1)[0],original_b8=metrics(truth,r2)[0],
                      reassigned_gait=metrics(new,r1)[0],reassigned_b8=metrics(new,r2)[0])
                if not flags['positive_exists']:flags['reassigned_b8']=flags['reassigned_gait']=None
                decisions.append(flags)
    assert len(checks)==135 and n_all==len(decisions)==73
    counts=Counter(a['status'] for a in checks);sub=[r for r in decisions if r['positive_exists']]
    savecsv(EVID/'audit_tracks.csv',checks)
    savecsv(EVID/'audit_scores.csv',decisions)
    report=dict(total=len(checks),window_status=dict(counts),zero_support_among_mapped=sum(r['support']==0 for r in checks),
            retained_if_window_labeled=len(sub),changed_target_set=sum(not r['same_positive_set'] for r in sub),
            scores_with_original_and_window_rules={m:sum(r[m]==1 for r in sub) for m in ['original_gait','original_b8','reassigned_gait','reassigned_b8']})
    dump(EVID/'audit_counts.json',report);print(report)
if __name__=='__main__':main()
