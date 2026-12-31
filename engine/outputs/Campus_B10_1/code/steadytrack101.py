"""Isolated switch-rate study. Candidate definitions fixed before the six repeat clips are scored."""
from pathlib import Path
import json
# ByteTrack parameters and postprocess stages use the B8 track record format.
def settings():
    def param(raw=False,prob=True,hi=.41,lo=.14,birth=.51,memory=30,minimum=12,threshold=.50,fill=14,link=20,family='byte'):
        return dict(family=family,mix=1. if raw else 0.,box=0.,
            association=dict(high=hi,low=lo,birth=birth,lost=memory,gate=.27),
            post=dict(minimum=minimum,quality=threshold,strength=.94,span=11,fill=fill,repair=link),fuse=prob)
    return {
        'lenient':param(),
        'geometry':param(prob=False),
        'confirm':param(prob=False,birth=.62),
        'memory':param(prob=False,birth=.62,memory=14,fill=8,link=10),
        'quality':param(prob=False,birth=.62,minimum=16,threshold=.55),
        'raw':param(raw=True,hi=.30,lo=.135,birth=.36,threshold=.34),
        'raw_geo':param(raw=True,hi=.30,lo=.135,birth=.36,threshold=.34,prob=False),
        'raw_guard':param(raw=True,hi=.37,lo=.135,birth=.48,threshold=.36,prob=False),
        'velocity':param(family='motion',hi=.43,lo=.18,birth=.60,memory=14,fill=8,link=12)
    }
def candidate(a,ids,c,name):
    from common101 import CACHE,np
    import b8_tracker as tracker
    if not len(a):return []
    data=settings()[name]
    tracker.TEMP=CACHE/'byte_tmp'
    # B8 boxes() interpolates between p and a monotone rescaling of the input scores.
    # mix=1 and p=a[:,5] keep input confidence, mix=0 reproduces the published linear remap.
    # All variants use the original positions. No calibration based on a held-out label.
    rows=tracker.predict((a,a[:,5].copy(),np.zeros((len(a),4))),ids,c,data,None)
    assert len({t['local_track_id'] for t in rows})==len(rows)
    for t in rows:
        ff=[o['frame_idx'] for o in t['observations']]
        assert ff==sorted(set(ff)) and all(ids[o['frame_idx']]==o['source_frame'] for o in t['observations'])
    return rows
def group(rows):
    import statistics
    n=sum(int(x['gt']) for x in rows)
    out=dict(frames=sum(int(x['frames']) for x in rows),gt=n)
    for k in ('idf1','mota'):out[k]=round(statistics.mean(float(x[k]) for x in rows),7)
    for k in ['switches','misses','false','fragments','windows','continuous','measured','same80','changed']:
        out[k]=sum(int(x[k]) for x in rows)
    hits=n-out['misses']
    out.update(recall=round(hits/max(1,n),7),switches_per_k=round(out['switches']*1000/max(1,hits),7),
        whole=round(out['continuous']/max(1,out['windows']),7),actual=round(out['measured']/max(1,out['windows']),7))
    return out
def decide(details):
    z={r['method']:r for r in details};base=z['lenient']
    def ok(t):
        return (t['idf1']>=base['idf1']-.005 and t['mota']>=base['mota']-.01 and
                t['recall']>=base['recall']-.02 and t['actual']>=base['actual']-.015)
    def cost(x):
        return .5*x['idf1']+.25*x['mota']+.15*x['actual']-.10*min(1,x['switches_per_k']/30)
    labels=[]
    for name,t in z.items():
        acceptable=ok(t);safe=acceptable and t['switches_per_k']<=base['switches_per_k']*.90
        labels.append(dict(method=name,eligible=acceptable,switch_goal=safe,objective=round(cost(t),8)))
    options=[x for x in labels if x['method']!='lenient']
    eligible=[x for x in options if x['switch_goal']]
    candidates=eligible or [x for x in options if x['eligible']] or options
    probe=max(candidates,key=lambda x:x['objective'])
    return probe['method'],bool(eligible),labels
def register():
    from common101 import D,R,now,save,sha
    out=D/'design/switches.json'
    assert not out.exists() and not (R/'repeat/seal.json').exists()
    save(out,dict(created=now(),definitions=settings(),code=sha(Path(__file__)),original=sha(D/'design/distance_policy.json'),
        input=sha(R/'distance/tracking.csv'),replication=sha(D/'design/replication.json'),
        trigger='Post-hoc follow-up after seeing 699 switches in D and before seeing R results. The entire original experiment and both R arms remain unmodified.',
        calibration='Same 640 independent sequence-2 frames in four camera views. Compare against frozen far/lenient. Require IDF1 decrease at most .005, MOTA .01, recall .02 and fully observed five-second coverage .015. Seek at least ten percent fewer switches per thousand matched boxes. Among qualifying candidates take the maximum of .50 IDF1 + .25 MOTA + .15 fully-observed coverage minus .10 min(1, normalized switches divided by 30). Ties follow list order. If no candidate qualifies, choose a diagnostic comparator by the same score among eligible alternatives, or all if none. Never change the original deployment rules based on these scores.',
        test='Use identical cached far detector boxes, matched against original for every frame. Check R repeat 20/21 first, 13/14 separately, all four as a summary. Use the exact same margins as above on 20/21. D 8 unseen, 4 known, and aggregate as retrospective diagnostics only. No additional ranking, detection, or derived appearance.'))
if __name__=='__main__':register()
