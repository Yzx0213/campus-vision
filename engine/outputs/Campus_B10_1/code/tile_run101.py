"""Choose on development, then freeze candidates, tracker, features and ranks.
No camera 1,5,22 ground truth is used in this file or the inference call tree.
"""
from tile_detect101 import *
from transfer_metrics101 import save_prediction
from predict101 import ordinary
from matrix101 import image_scores
from distance_link101 import save_features,filtered_items
import vision101 as v
SOURCES=('tile_data101','tile_front101','tile_detect101','tile_run101','tile_score101',
    'detailfront101','vision101','matrix101','predict101','transfer_metrics101','funnel101','curve101','continuity101')
def select():
    if RULE.exists() or SEAL.exists():raise RuntimeError('closed')
    cfg=spec()
    old.check()
    rows={r['method']:r for r in table(T/'development.csv')}
    assert set(rows)==set(front.ARMS)
    def val(m,k='score'):return float(rows[m][k])
    high=max(val(k) for k in rows if k!='base')
    best=min((k for k in rows if k!='base' and val(k)>=high-.002),key=lambda k:val(k,'seconds'))
    gain=val(best)-val('base');idgain=val(best,'idf1')-val('base','idf1')
    # Verification of the base control against the independent prior experiment
    ref=[r for r in table(R/'distance/validation.csv') if r['model']=='far' and int(r['side'])==1280][0]
    for k,prev in [('added','ap50_new'),('known','ap50_old')]:assert abs(float(ref[prev])-val('base',k))<1.e-6
    for k in ['idf1','mota']:
        a=[float(r[k]) for r in table(R/'distance/tracking_dev.csv') if r['mode']=='lenient']
        assert len(a)==4 and abs(val('base',k)-sum(a)/4)<1.e-6
    info=dict(created=now(),design=sha(P),method=best,sources={s:sha(D/f'code/{s}.py') for s in SOURCES},
        development={f:sha(T/f) for f in ('development.csv','development_camera.csv')},tracker='lenient',
        eligible=gain>=.005 and idgain>=-.005,score_delta=gain,IDF1_delta=idgain,
        sources_used=list(dict.fromkeys(('base',*front.ARMS[best]))),
        dependencies={k:sha(PRE/k) for k in ['scripts/b8_tracker.py','scripts/b9_descriptors.py','experiments/b8/cal2.json','experiments/b8/tracking_lock.json']})
    save(RULE,info);print('FROZEN',best,info['eligible'],gain,idgain,now(),flush=True)
def required():
    q=validate();must(T/'subset.json',sha(receipt));must(P,load(receipt)['plan'])
    for n,h in q['dependencies'].items():must(PRE/n,h)
    return q
def folder(s,c,arm):return B/f'pred/{arm}/{s}_{c}'
def pairfile(s,key,arm):return B/f'order/{arm}/{s}_{key}.npz'
def predict(arm):
    if SEAL.exists():raise RuntimeError('closed')
    policy=required();h=spec()
    assert arm in ('base',policy['method'])
    net=None
    for s,c,ids in blocks('test'):
        t0=time.monotonic()
        a,elapsed=get(s,c,ids,arm)
        f=folder(s,c,arm);trackfile=f/'tracks.json';signature=sha(boxfile(s,c,arm))
        if not trackfile.is_file():
            z=tracking(filtered(a),ids,c,policy['tracker'])
            save(trackfile,dict(tracklets=z,source=signature,choice=sha(RULE)))
        q=load(trackfile);assert q['source']==signature and q['choice']==sha(RULE)
        tracks=q['tracklets']
        if c not in h['unseen']:
            cache=f/'osnet.npz'
            dep=sha(trackfile)+sha(RULE)
            if not cache.exists():
                if net is None:net=v.appearance.setup_net()
                app=v.embeddings(net,tracks,ids,c,lambda i:grab(s,c,ids,i)) if tracks else {}
                save_features(cache,app,dep)
            with np.load(cache,allow_pickle=False) as z:assert str(z['token'])==dep
        print(arm,s,c,len(tracks),'tracks',round(time.monotonic()-t0,2),flush=True)
    for s in h['test']:
        for scene,cams in h['pairs'].items():
            items,look=zip(*(filtered_items(folder(s,c,arm),c) for c in cams))
            score=image_scores(items,look,None)['raw']
            assert np.all(np.isfinite(score))
            save_prediction(pairfile(s,scene,arm),[list(g) for g in items],{'osnet':ordinary(score)},{})
def seal():
    if SEAL.exists():raise RuntimeError('closed')
    h=spec();policy=required();arms=['base',policy['method']]
    cams=[];pairs=[];subset=load(receipt)
    for s,c,ids in blocks('test'):
        signature=check_input(s,c,ids,subset)
        for method in policy['sources_used']:
            w,side=front.weights(method)
            expected=sha(w)+signature+sha(D/'code/tile_front101.py')+str(side)+method
            with np.load(boxfile(s,c,method),allow_pickle=False) as z:
                assert z['ids'].tolist()==ids and str(z['token'])==expected
        for arm in arms:
            a,_=get(s,c,ids,arm)
            fold=folder(s,c,arm);track=fold/'tracks.json'
            rec=load(track)
            assert rec['source']==sha(boxfile(s,c,arm)) and rec['choice']==sha(RULE)
            obj=dict(clip=s,camera=c,arm=arm,det=rec['source'],track=sha(track))
            if c not in h['unseen']:
                feat=fold/'osnet.npz'
                with np.load(feat,allow_pickle=False) as z:assert str(z['token'])==sha(track)+sha(RULE)
                obj['osnet']=sha(feat)
            cams.append(obj)
    for s in h['test']:
        for scene in h['pairs']:
            for arm in arms:pairs.append(dict(clip=s,scene=scene,arm=arm,sha256=sha(pairfile(s,scene,arm))))
    save(SEAL,dict(completed=now(),policy=sha(RULE),plan=sha(P),subset=sha(receipt),arms=arms,cameras=cams,pairs=pairs))
    print('SEALED',len(cams),len(pairs),now(),flush=True)
if __name__=='__main__':
    action=sys.argv[1]
    if action=='select':select()
    elif action=='predict':predict(sys.argv[2])
    elif action=='seal':seal()
    else:raise SystemExit('select | predict [arm] | seal')
