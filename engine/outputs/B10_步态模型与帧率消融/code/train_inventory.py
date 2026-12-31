"""Count labels that could support team-only supervised probes. No identities are exported."""
from probe_scoring import *
def main():
    validate_release()
    allids={};links={}
    for s in ('dev','fit','val')+TEST:
        truth={f'cam_{c}':past.gt(c,past.st.sids(c,s)) for c in PAIRS['plaza']}
        allids[s]={r['gt_id'] for cam in truth.values() for frame in cam.values() for r in frame}
        if s not in ('dev','fit'):continue
        group,bk,b=gallery('plaza',s,'B8')
        cameras=[]
        mp=past.map_tracklets_to_gt(group,truth,iou_thresh=.50,min_match_ratio=.30)
        for side,c in enumerate(PAIRS['plaza']):
            live={key:set(f) for _,key,f,_ in masks(s,c)}
            tracksets=[set(),set(),set()]
            for t in bk.e.tracks[side]:
                k=t.tracklet_key;pid=mp[k]
                if pid is None:continue
                tracksets[0].add(pid)
                if k in live:
                    tracksets[1].add(pid)
                    if support(t,truth[f'cam_{c}'],live[k],pid)>=.8:tracksets[2].add(pid)
            cameras.append(tracksets)
        links[s]=[x&y for x,y in zip(*cameras)]
    links['union']=[x|y for x,y in zip(links['dev'],links['fit'])]
    history=set.union(*(allids[s] for s in TEST))
    limited=history|allids['val']
    audit=[]
    for s,stages in links.items():
        for i,k in enumerate(('both_tracks','both_masks','both_aligned80')):
            ids=stages[i]
            audit.append(dict(source=s,condition=k,unique_shared=len(ids),excluding_history=len(ids-history),excluding_history_and_val=len(ids-limited)))
    savecsv(EVID/'label_inventory.csv',audit)
    print(audit[-3:])
if __name__=='__main__':main()
