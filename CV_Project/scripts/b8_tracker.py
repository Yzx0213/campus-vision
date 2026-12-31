"""Selection and read-only evaluation for the single-camera identity experiment."""
from b8_common import *
from b8_calibrate import boxes,load_calibrated
from src.tracking.continuous import motion_chains,records,to_arrays
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from tempfile import TemporaryDirectory
from collections import defaultdict

def preset(family='motion',mix=.55,box=.65,high=.50,low=.25,birth=.61,mem=14,gate=.27,minimum=5,quality=0.,strength=.58,span=3,fill=5,repair=10,fuse=True):
    return dict(family=family,mix=mix,box=box,
        association=dict(high=high,low=low,birth=birth,lost=mem,gate=gate),
        post=dict(minimum=minimum,quality=quality,strength=strength,span=span,fill=fill,repair=repair),fuse=fuse)

choices={
 'main':dict(family='ref',post={}),
 'smooth':dict(family='post',post=dict(minimum=5,quality=0.,span=3,strength=.84,fill=5,repair=12)),
 'stable':dict(family='post',post=dict(minimum=8,quality=.35,span=5,strength=.84,fill=6,repair=15)),
 'velocity':preset(mix=0.,box=0.,low=.15,high=.47,birth=.65),
 'light':preset(mix=.38,box=0.,low=.23,high=.50,birth=.62),
 'balanced':preset(),
 'tight':preset(high=.60,low=.36,birth=.72,gate=.31,minimum=7),
 'strong':preset(mix=.85,box=1.,high=.50,low=.25,birth=.65,gate=.32),
 'long':preset(mix=.65,box=.6,high=.52,low=.25,birth=.65,mem=24,gate=.21,span=4,fill=8),
 'byte':preset(family='byte',high=.55,low=.21,birth=.67,mem=30),
 'byte_unfused':preset(family='byte',high=.55,low=.21,birth=.67,mem=30,fuse=False),
 'byte_tight':preset(family='byte',high=.59,low=.29,birth=.71,mem=30),
}
def run_byte(a,ids,c,params):
    from b6_tracker_selection import track
    TEMP.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=TEMP) as tmp:
        p=Path(tmp)/'mot.json'
        track(dict_boxes(a),ids,c,params,p)
        return load(p)['tracklets']

def reference(c,s):
    path=track_reference(c,s)
    if path.exists():return load(path)['tracklets']
    path.parent.mkdir(exist_ok=True)
    ids=ids_for(c,s)
    out=run_byte(detections(c,s),ids,c,load(E/'tracker.json')['params'])
    dump(path,dict(stats=dict(camera_id='cam_'+str(c),processed_frames=len(ids)),tracklets=out))
    return out

def predict(x,ids,c,config,reference_tracks):
    family=config['family']
    if family=='ref':return reference_tracks
    if family=='post':chains=to_arrays(reference_tracks)
    else:
        a,p,z=x
        data=boxes(a,p,z,config['mix'],config['box'])
        prm=config['association']
        if family=='motion':
            chains=motion_chains(data,len(ids),**prm)
        elif family=='byte':
            tr=run_byte(data,ids,c,dict(track_high_thresh=prm['high'],track_low_thresh=prm['low'],new_track_thresh=prm['birth'],
                match_thresh=.82,min_track_frames=3,track_buffer=prm['lost'],fuse_score=config['fuse']))
            chains=to_arrays(tr)
        else:raise ValueError(family)
    return records(chains,ids,**config['post'])

def score_records(c,s,method,dest,output,g):
    ids=ids_for(c,s)
    keys=set()
    for tr in output:
        tid=int(tr['local_track_id']);assert tid not in keys
        keys.add(tid)
        frames=[o['frame_idx'] for o in tr['observations']]
        assert sorted(set(frames))==frames
        assert all(ids[o['frame_idx']]==o['source_frame'] for o in tr['observations'])
    dest.parent.mkdir(exist_ok=True,parents=True)
    dump(dest,dict(stats=dict(camera_id='cam_'+str(c),processed_frames=len(ids)),tracklets=output))
    mot=evaluate_single_cam_mot(dest,g,num_frames=len(ids))
    ng=sum(map(len,g.values()))
    count=sum(len(t['observations']) for t in output)
    assert count==ng-mot['FN']+mot['FP']
    return dict(part=s,cam=c,method=method,GT=ng,pred=count,**mot,id_rate=round(1000*mot['IDSW']/max(1,ng-mot['FN']),5))

def aggregate(data):
    out=[]
    for name in dict.fromkeys(r['method'] for r in data):
        sub=[r for r in data if r['method']==name]
        assert len(sub)==4
        scores={k:mean(sub,k) for k in ('IDF1','MOTA','recall','precision')}
        counts={k:sum(int(r[k]) for r in sub) for k in ('GT','FN','FP','FM','IDSW')}
        ir=1000*counts['IDSW']/(counts['GT']-counts['FN'])
        out.append(dict(method=name,**scores,**counts,id_rate=round(ir,4)))
    return out

def select_summary(agg):
    base=next(r for r in agg if r['method']=='main')
    for r in agg:
        r['eligible']=r['IDF1']>=base['IDF1']-.003 and r['MOTA']>=base['MOTA']-.006 and r['recall']>=base['recall']-.024 and r['id_rate']<=base['id_rate']*1.02
        r['criterion']=round(.60*r['IDF1']+.32*r['MOTA']+.08*r['recall']-.10*(r['id_rate']/max(.001,base['id_rate'])),8)
    return sorted(agg,key=lambda r:(r['eligible'],r['criterion']),reverse=True)

def screen(cal,subset=None):
    assert not (B/'tracking_lock.json').exists()
    folder=B/f'screen_{cal}'
    folder.mkdir(exist_ok=True)
    opts=choices if subset is None else subset
    data=[]
    for c in CAMS:
        ids=ids_for(c,'val')
        x=load_calibrated(c,'val',cal)
        base=reference(c,'val')
        g=load_data(c,'val')
        for name,opt in opts.items():
            output=predict(x,ids,c,opt,base)
            r=score_records(c,'val',name,folder/f'{name}_{c}.json',output,g)
            data.append(r)
            print(c,name,r['IDF1'],r['MOTA'],r['IDSW'],r['id_rate'],flush=True)
        write_csv(folder/'val.csv',data)
    agg=select_summary(aggregate(data))
    write_csv(folder/'ranking.csv',agg)
    for r in agg:print(r['method'],r['IDF1'],r['MOTA'],r['IDSW'],r['id_rate'],r['eligible'],r['criterion'],flush=True)
    dump(folder/'options.json',opts)
    print('SCREEN COMPLETE',cal)
if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('--cal',default='cal',choices=['cal','cal2'])
    a=pp.parse_args()
    screen(a.cal)
