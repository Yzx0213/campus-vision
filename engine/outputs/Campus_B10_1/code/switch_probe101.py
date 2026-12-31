"""Reproducible single-camera-only check on previously cached detector boxes.
The original R and D runs are not touched. The new choice depends only on S2 calibration.
"""
from common101 import *
import steadytrack101 as methods
import distance_detect101 as source
from detailfront101 import filtered
from continuity101 import continuity
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.scout_gt import load_scout_mot_gt
from concurrent.futures import ProcessPoolExecutor
import argparse
PLAN=D/'design/switches.json'
CHOICE=D/'design/switch_choice.json'
WORK=W/'switch_check';OUT=R/'switch_check'
def guarded():
    x=load(PLAN)
    for f,k in [(Path(methods.__file__),'code'),(D/'design/distance_policy.json','original'),(R/'distance/tracking.csv','input'),(D/'design/replication.json','replication')]:must(f,x[k])
    assert x['definitions']==methods.settings()
    p=load(D/'design/distance_policy.json');assert p['tracker']=='lenient'
    return p['side']
def blocks(phase):
    size=guarded()
    if phase=='calibration':
        for s,c,ids in source.find_ids(source.spec(),'calibration'):
            yield dict(s=s,c=c,ids=ids,scene='calibration',phase=phase,modes=list(methods.settings()),
                file=source.file_for(s,c,'far',size),reference=source.BASE/f'calibration/{s}_{c}_lenient.json')
        return
    x=load(CHOICE);must(PLAN,x['plan']);must(Path(__file__),x['code'])
    header=load(R/phase/'seal.json')
    if phase=='repeat':assert x['created']<=header['completed']
    h=load(D/('design/replication.json' if phase=='repeat' else 'design/distance.json'))['holdout']
    for row in header['cameras']:
        if row.get('arm','far')!='far':continue
        s,c=row['clip'],row['camera'];ids=list(range(*h['test'][s]))
        sc=next(k for k,v in h['pairs'].items() if c in v)
        path=W/phase/f'detections/{s}_{c}_far{size}.npz';ref=W/phase/f'frames_out/far/{s}_{c}/tracks.json'
        if phase=='repeat':
            must(path,row['boxes']);must(ref,row['track']['tracks.json'])
        else:
            must(path,row['det'][f'far{size}']);must(ref,row['track']['far']['tracks.json'])
        yield dict(s=s,c=c,ids=ids,scene=sc,phase=phase,modes=['lenient',x['method']],file=path,reference=ref)
def generate(blob):
    path,sourcefile,phase=blob['reference'],blob['file'],blob['phase']
    ids=blob['ids'];s=blob['s'];c=blob['c']
    dest=WORK/f'{phase}/{s}_{c}'
    with np.load(sourcefile,allow_pickle=False) as f:
        assert f['ids'].tolist()==ids
        a=filtered(f['boxes'])
    built={};base=load(path)['tracklets']
    for name in blob['modes']:
        f=dest/f'{name}.json';token=sha(PLAN)+sha(sourcefile)+sha(path)+sha(Path(__file__))
        if f.exists():
            data=load(f);assert data['token']==token
            tr=data['tracklets']
        else:
            tr=methods.candidate(a,ids,c,name)
            save(f,dict(tracklets=tr,token=token))
        if name=='lenient':assert tr==base,(phase,s,c,'anchor mismatch')
        built[name]=sha(f)
    print('generated',phase,s,c,len(built),flush=True)
    return dict(phase=phase,clip=s,camera=c,scene=blob['scene'],predictions=built,input=sha(sourcefile),reference=sha(path))
def evaluate(job):
    blob,sig=job
    ids=blob['ids'];s=blob['s'];c=blob['c'];phase=blob['phase'];seq=2 if phase=='calibration' else 1
    gt=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_{seq}/cam_{c}.txt',source_frame_ids=ids)
    nums=sum(map(len,gt.values()));out=[]
    for name,h in sig['predictions'].items():
        f=WORK/f'{phase}/{s}_{c}/{name}.json';must(f,h)
        z=evaluate_single_cam_mot(f,gt,num_frames=len(ids));v=continuity(f,gt,len(ids),z)
        assert nums-z['FN']+z['FP']==sum(len(t['observations']) for t in load(f)['tracklets'])
        out.append(dict(phase=phase,scene=blob['scene'],clip=s,camera=c,method=name,frames=len(ids),gt=nums,
            idf1=z['IDF1'],mota=z['MOTA'],switches=z['IDSW'],misses=z['FN'],false=z['FP'],fragments=z['FM'],**v))
    print('scored',phase,s,c,flush=True)
    return out
def run(phase,nthreads):
    plans=list(blocks(phase))
    assert len(plans)==dict(calibration=4,distance=36,repeat=24)[phase]
    saved=OUT/f'{phase}_seal.json';config=PLAN if phase=='calibration' else CHOICE
    if phase=='calibration' and ((R/'repeat/seal.json').exists() or CHOICE.exists()):raise RuntimeError('Already frozen')
    with ProcessPoolExecutor(max_workers=nthreads) as executor:
        built=list(executor.map(generate,plans))
        if saved.exists():
            z=load(saved);must(config,z['definition']);assert z['files']==built
        else:save(saved,dict(created=now(),definition=sha(config),files=built))
        obs=[r for rows in executor.map(evaluate,zip(plans,built)) for r in rows]
    all_modes=plans[0]['modes'];groups={'overall':None}
    if phase=='distance':groups.update(known=['plaza','corridor'],unseen=['new34','new67','sibling','oblique'])
    if phase=='repeat':groups.update(road20=['road20'],turn13=['turn13'])
    rows=[]
    for scope,group in groups.items():
        for name in all_modes:
            sel=[x for x in obs if x['method']==name and (not group or x['scene'] in group)]
            rows.append(dict(phase=phase,scope=scope,method=name,blocks=len(sel),**methods.group(sel)))
    if phase=='calibration':
        labels=table(R/'distance/tracking_dev.csv')
        for r in obs:
            if r['method']!='lenient':continue
            ref=next(q for q in labels if int(q['camera'])==r['camera'] and q['mode']=='lenient')
            assert all(float(ref[k])==r[k] for k in ['idf1','mota','switches'])
        name,ok,decisions=methods.decide(rows)
        for x,y in zip(rows,decisions):x.update(y)
    origins=OUT/f'{phase}_views.csv';totals=OUT/f'{phase}.csv'
    emit(origins,obs);emit(totals,rows)
    if phase=='calibration':
        assert not (R/'repeat/seal.json').exists()
        save(CHOICE,dict(created=now(),plan=sha(PLAN),code=sha(Path(__file__)),method=name,passed=ok,selection=sha(totals),
             records=sha(origins),predictions=sha(saved),version=1))
        print('SELECT',name,ok,flush=True)
    else:
        save(OUT/f'{phase}_check.json',dict(created=now(),choice=sha(CHOICE),views=sha(origins),summary=sha(totals),seal=sha(saved),parent=sha(R/phase/'seal.json')))
    print('COMPLETE',phase,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=['calibration','distance','repeat']);p.add_argument('--workers',type=int,default=2)
    x=p.parse_args();run(x.part,x.workers)
