"""Lock before evaluation, then infer B9 without reading labels."""
from b9_finalists import *
from b9_hypotheses import FRONT,calibrate_input,CFG,run_pass,cached
from b8_calibrate import calibrate
from b8_tracker import predict
from b8_apply import verify_tracking

def freeze():
    dest=N/'lock_mot.json'
    if dest.exists():raise FileExistsError(dest)
    verify_tracking()
    cfg=load(N/'finalists/choice.json')
    assert set(cfg)=={str(c) for c in CAMS}
    entries=['scripts/b9_'+f+'.py' for f in ('common','hypotheses','quick','train','screen','select','finalists','inference')]
    entries+=['src/tracking/bidirectional.py','src/tracking/reliability.py','experiments/b8/tracking_lock.json']
    entries+=['experiments/b9/'+f for f in ('protocol.json','trust.json','screen/screen.csv','fusion/scores.csv','finalists/scores.csv','finalists/choice.json','finalists/options.json')]
    obj=dict(at=now(),decisions=cfg,front=FRONT,sha={k:sha(ROOT/k) for k in entries})
    dump(dest,obj)
    print('TRACKING LOCKED',obj['at'],[d['name'] for d in cfg.values()],flush=True)
def check_mot():
    verify_tracking()
    doc=load(N/'lock_mot.json')
    assert doc['front']==FRONT
    for k,v in doc['sha'].items():
        if sha(ROOT/k)!=v:raise ValueError(k)
    return doc['decisions']
def infer_from_dets(c,ids,a):
    cfg=check_mot()[str(c)]['config']
    if not len(a):return []
    p,z=calibrate(a,len(ids),c,load(B/'cal2.json'));x=(a,p,z)
    @lru_cache(None)
    def get(name):
        if name=='base':return predict(x,ids,c,CFG,None)
        return run_pass(x,ids,c,FRONT[name.strip('-')],name.endswith('-'))
    scorer=stage(c,get,a,load(N/'trust.json'))
    return final_apply(get,scorer,cfg)
def infer(parts):
    locked=check_mot()
    out=N/'tracks';out.mkdir(exist_ok=True)
    model=load(N/'trust.json')
    for s in parts:
        for c in CAMS:
            choice=locked[str(c)]
            before=time.monotonic()
            @lru_cache(None)
            def get(name):
                return cached(c,s,name.strip('-'),name.endswith('-'))
            x=dets(c,s)
            scorer=stage(c,get,x,model)
            tr=final_apply(get,scorer,choice['config'])
            if s=='val':
                # Verify output by hash-free equality with validation proxy using the same cached inputs.
                rec=reader(c,s)
                assert tr==final_apply(rec,stage(c,rec,x,model),choice['config'])
            ids=seq(c,s)
            assert len(set(t['local_track_id'] for t in tr))==len(tr)
            for t in tr:
                f=[o['frame_idx'] for o in t['observations']]
                assert f==sorted(set(f)) and all(ids[o['frame_idx']]==o['source_frame'] for o in t['observations'])
            dest=lastfile(c,s,'B9')
            obj=dict(stats=dict(camera_id='cam_'+str(c),processed_frames=len(ids),detector_input=matrix_hash(x),lock=sha(N/'lock_mot.json')),tracklets=tr)
            if dest.exists():assert load(dest)==obj
            else:dump(dest,obj)
            get.cache_clear();scorer.cache_clear()
            print('INFERRED',s,c,round(time.monotonic()-before,2),flush=True)
    print('TRACKS READY',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true');p.add_argument('--parts',nargs='+',default=['val','dev','fit']+BENCH)
    a=p.parse_args()
    if a.freeze:freeze()
    infer(a.parts)