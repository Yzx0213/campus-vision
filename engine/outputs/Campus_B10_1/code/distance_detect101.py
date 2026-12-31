"""Matched-resolution controls and held-out image inference."""
from distance_data101 import *
from detailfront101 import detection,network,filtered,statistic,tracking,POLICY,HQFILE
from distance_train101 import TRAINED
from curve101 import exact
from src.evaluation.scout_gt import load_scout_mot_gt,load_scout_mot_gt_with_ignore
from src.evaluation.mot_metrics import evaluate_single_cam_mot
import argparse,cv2
cv2.setNumThreads(1)
OLD=PRE/'weights/campus_b7m.pt'
SIZES=[960,1280,1536,1920]
def file_for(stage,c,model,size):return BASE/f'detections/{stage}_{c}_{model}{size}.npz'
def find_ids(info,group):
    a=requested(info)
    if group in ('val','calibration'):
        for (s,c),data in a.items():
            if s!=2:continue
            ids=sorted(i for i,part in data.items() if part==group)
            if ids:yield group,c,ids
    else:
        h=info['holdout']
        for name,ts in h['test'].items():
            for c in sum(h['pairs'].values(),[]):
                yield name,c,list(range(*ts))
def photo(s,c,f):
    a=image_path(s,c,f)
    return cv2.imdecode(np.fromfile(a,dtype='uint8'),1)
def read_output(group,c,model,size,ids=None):
    f=file_for(group,c,model,size)
    with np.load(f,allow_pickle=False) as t:
        if ids is not None:assert list(t['ids'])==ids
        return t['boxes'],float(t['seconds'])
def entry(group,variant,size):
    spec_=spec()
    if variant=='far':
        record=load(TRAINED);must(HQFILE,record['sha256']);must(PLAN,record['plan']);w=HQFILE
    elif variant=='stock':
        if group!='test':raise ValueError('The generic model does not participate in validation')
        control=load(D/'design/generic_detector.json');must(PLAN,control['base'])
        w=PRE/control['weights'];must(w,control['sha256'])
    else:w=OLD
    s=2 if group in ('val','calibration') else 1
    if s==1:
        if (RESULT/'seal.json').exists():raise RuntimeError('Sealed')
        check()
        must(PLAN,load(RECEIPT)['protocol'])
    model=None;digest=sha(w);code=sha(D/'code/detailfront101.py')
    for stage,c,ids in find_ids(spec_,group):
        path=file_for(stage,c,variant,size)
        sign=digest+code+sha(BASE/f's{s}_{c}.json')
        if path.is_file():
            with np.load(path,allow_pickle=False) as d:
                assert list(d['ids'])==ids and str(d['signature'])==sign
            continue
        if model is None:model=network(w,size)
        start=time.monotonic()
        boxes=detection(model,ids,lambda i:photo(s,c,ids[i]),size)
        sec=round(time.monotonic()-start,3)
        npz(path,ids=ids,boxes=boxes,signature=sign,seconds=sec)
        print('DISTANCE',variant,size,stage,c,len(ids),len(boxes),sec,flush=True)
def valdata():
    if POLICY.exists():raise RuntimeError('Closed')
    cfg=spec();rows=[];summary=[]
    for stage,c,ids in find_ids(cfg,'val'):
        p=DS/f'annotations/mot_format/sequence_2/cam_{c}.txt'
        gt=load_scout_mot_gt(p,source_frame_ids=ids)
        origin='added' if c in cfg['training']['small'] else 'old'
        for m in ['old','far']:
            for size in SIZES:
                a,t=read_output(stage,c,m,size,ids)
                prop,low,count=statistic(a,len(ids))
                r=exact(a,gt,None,len(ids))
                rows.append(dict(camera=c,scope=origin,model=m,side=size,images=len(ids),seconds=t,frequency=round(prop,6),small=low,sampled=count,**r))
    for m in ['old','far']:
        for sz in SIZES:
            r=[t for t in rows if t['model']==m and t['side']==sz]
            assert len(r)==10
            means=lambda group,k:round(float(np.mean([v[k] for v in r if v['scope']==group])),7)
            a,b=means('added','AP50'),means('old','AP50')
            x,y=means('added','AP50_95'),means('old','AP50_95')
            utility=.8*(.7*a+.3*x)+.2*(.7*b+.3*y)
            row=dict(model=m,side=sz,ap50_new=a,ap95_new=x,ap50_old=b,ap95_old=y,score=round(utility,7),
                     images=sum(v['images'] for v in r),seconds=round(sum(v['seconds'] for v in r),3))
            summary.append(row);print('VALID',row,flush=True)
    # Smallest size within 0.5 percentage point of the added model's best validation score.
    pool=[r for r in summary if r['model']=='far' and r['side']>960];best=max(r['score'] for r in pool)
    size=min(r['side'] for r in pool if r['score']>=best-.005)
    options=[]
    for cut in [0.,.10,.20,.30,.4,.50,1.01]:
        chosen=[]
        for c in cfg['training']['small']+cfg['training']['original']:
            sub=[r for r in rows if r['camera']==c]
            old=next(r for r in sub if r['model']=='old' and r['side']==960)
            alt=next(r for r in sub if r['model']=='far' and r['side']==size)
            chosen.append(alt if alt['frequency']>=cut else old)
        p=lambda grp:float(np.mean([.7*r['AP50']+.3*r['AP50_95'] for r in chosen if r['scope']==grp]))
        a,b=p('added'),p('old')
        options.append(dict(cut=cut,decisions=sum(r['model']=='far' for r in chosen),added=round(a,6),old=round(b,6),score=round((a+b)/2.,7)))
    highest=max(a['score'] for a in options)
    chosen=max((r for r in options if r['score']>=highest-.002),key=lambda r:r['cut'])
    print('RESOLUTION',size,'ADAPTIVE',chosen,flush=True)
    emit(RESULT/'val_camera.csv',rows);emit(RESULT/'validation.csv',summary);emit(RESULT/'routing.csv',options)
    save(BASE/'resolution.json',dict(size=size,cut=chosen['cut'],stage='sequence_2',created=now(),detector=sha(Path(__file__)),
          tables={f:sha(RESULT/f) for f in ['val_camera.csv','validation.csv','routing.csv']}))
def selection():
    if POLICY.exists() or (RESULT/'seal.json').exists():raise RuntimeError('Already committed')
    cfg=spec();a=load(BASE/'resolution.json');size=a['size'];rows=[]
    must(Path(__file__),a['detector'])
    for file,h in a['tables'].items():must(RESULT/file,h)
    for stage,c,ids in find_ids(cfg,'calibration'):
        gt=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_2/cam_{c}.txt',source_frame_ids=ids)
        boxes=filtered(read_output(stage,c,'far',size,ids)[0])
        for mode in ['common','native','lenient']:
            obs=tracking(boxes,ids,c,mode);p=BASE/f'calibration/{stage}_{c}_{mode}.json'
            save(p,dict(tracklets=obs))
            r=evaluate_single_cam_mot(p,gt,num_frames=len(ids))
            row=dict(camera=c,mode=mode,idf1=r['IDF1'],mota=r['MOTA'],miss=r['FN'],false=r['FP'],switches=r['IDSW'])
            rows.append(row);print('CAL',row,flush=True)
    scores={m:float(np.mean([.70*v['idf1']+.30*v['mota'] for v in rows if v['mode']==m])) for m in ['common','native','lenient']}
    mode=max(scores,key=scores.get)
    if scores[mode]<scores['common']+.005:mode='common'
    emit(RESULT/'tracking_dev.csv',rows)
    save(POLICY,dict(created=now(),height='small < 80 pixel boxes from at most 24 spaced frames, confidence >= .20. Divide by all such detections plus half the frame count.',cut=a['cut'],
        side=size,tracker=mode,scores=scores,source=sha(PLAN),weights=sha(HQFILE),front=sha(D/'code/detailfront101.py'),
        val=a['tables'],training=sha(TRAINED),calibration=sha(RESULT/'tracking_dev.csv'),
        criterion='Maximize validation detection on the six additional and four original cameras, weights .8 and .2. AP50 and AP50_95 have weights .7 and .3. Choose smallest high side within .005. Deployment cutoff balances two camera groups equally, break ties within .002 in favor of B7. Secondary tracker choice uses .7 IDF1+.3 MOTA on separate sequence-2 clips, minimum gain .005.',
        lockfiles={f:sha(D/f'design/{f}.json') for f in ['generic_detector','review_policy','frozen','selfmap','metric','travel_prior','replication']},
        scripts={f:sha(D/f'code/{f}.py') for f in ['distance_data101','distance_train101','distance_detect101','detailfront101','distance_link101','distance_score101','geometry101','curve101','vision101','continuity101','matrix101','context101','selfmap101','fit_priority101','priority101','predict101','portable101','transfer_metrics101','evaluate101','gait101','silhouette101','appearance101','adaptive_metric101','metric_local101']}))
    print('FROZEN',size,mode,scores,flush=True)
def check():
    p=load(POLICY);must(PLAN,p['source']);must(HQFILE,p['weights']);must(TRAINED,p['training'])
    for f,h in p['scripts'].items():must(D/f'code/{f}.py',h)
    for f,h in p['lockfiles'].items():must(D/f'design/{f}.json',h)
    for f,h in p['val'].items():must(RESULT/f,h)
    must(RESULT/'tracking_dev.csv',p['calibration'])
    return p
if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('what',choices=['val','calibration','test','choose','lock']);x.add_argument('--model',choices=['old','far','stock'],default='far');x.add_argument('--size',type=int)
    o=x.parse_args()
    if o.what=='choose':valdata()
    elif o.what=='lock':selection()
    elif o.what=='val':
        for n in SIZES:entry('val',o.model,n)
    else:entry(o.what,o.model,o.size or load(BASE/'resolution.json')['size'])
