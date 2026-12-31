"""Freeze, predict and seal additional camera comparisons in a separate process.
No evaluation files or person labels enter any of the camera-pair functions.
"""
from common101 import *
from expand101 import XROOT,XH,XPAIR,XPLAN,XTIME,enable
from selfmap101 import infer
from portable101 import rules
from predict101 import make_route,ordinary,gate,build_context,ranked,get_scale,certainty,CONFIG,check_spec
from matrix101 import read_visual,evidence,load_gait,gait_matrix
from transfer_metrics101 import save_prediction
XLOCK=D/'design/extension_policy.json'
XSEAL=R/'extension_seal.json'
XDIR=R/'extension'
CONTRASTS=[('appearance','osnet'),('auto','osnet'),('auto','appearance'),('landmark','auto'),('landmark','osnet'),
           ('routed','landmark'),('routed','osnet'),('routed','time'),('velocity','routed'),
           ('motion','routed'),('motion','still'),('motion','shuffle_mean'),('motion','osnet'),('landmark_motion','landmark')]
def path(s,scene):return XROOT/f'pred/{s}_{scene}.npz'
def policy():
    if XLOCK.exists() or (R/'seal.json').exists():raise RuntimeError('Initial extension policy must precede any main test scoring')
    model=load(D/'design/selfmap.json')
    code=['common101','expand101','extract_subset','vision101','appearance101','silhouette101','gait101','quality101',
          'matrix101','context101','predict101','freeze101','portable101','selfmap101','transfer101','transfer_metrics101',
          'score_transfer101','score101','evaluate101','diagnose101','trackcheck101','continuity101']
    controls=['extension_split','selfmap','travel_prior','context_selection','dino']
    spec=dict(created=now(),transfer=model['config'],choice=model['name'],speed=load(D/'design/travel_prior.json')['median_speed'],
          family='Extension never mixed into the initial four camera-pair test. The secondary score is top-1 on supported queries, with initial B8 detector/tracker fixed. Same IoU and support criteria as main holdout.',
          primary='routed - osnet, landmark - auto, motion - routed. Keep all six pairs. No camera-specific optimization. Two sides of a query remain in the same identity cluster.',
          controls='Automatic no-calibration mode, selected leave-pair-out self-map variant, time prior, optional physical velocity, static and five shuffles. Gait uses only 320-pixel multi-window embeddings and the original development score-range calibration.',
          topology='External overlap or back-to-back mode from optical axes. Only the routed and velocity variants use known camera matrices. Back-to-back transfer uses the old median speed, physical endpoint cues and the 5 second temporal kernel. Uncalibrated versions never use the camera matrices.',
          analysis='Eligible identities counted once per camera pair and time window for end-to-end coverage. Report conditional retrieval and rejection separately. Omit bootstrap intervals when only one identity is available.',
          comparisons=CONTRASTS,code={n:sha(D/f'code/{n}.py') for n in code},
          design={n:sha(D/f'design/{n}.json') for n in controls})
    save(XLOCK,spec)
    print('Precommitted',sha(XLOCK),spec['created'],flush=True)
def guard():
    obj=load(XLOCK)
    for name,h in obj['code'].items():must(D/f'code/{name}.py',h)
    for name,h in obj['design'].items():must(D/f'design/{name}.json',h)
    main=load(CONFIG);check_spec(main)
    assert obj['transfer']==main['selection']['unseen'] and obj['created']<=load(R/'seal.json')['completed']
    must(CONFIG,load(R/'seal.json')['policy'])
    return obj,main
def call(s,scene,cams,plan,spec):
    items=[selected(s,c) for c in cams]
    app=[desc(s,c) for c in cams];keys=[list(group) for group in items]
    visual=[read_visual(s,c) for c in cams]
    cal=[calibrations(c) for c in cams]
    topo=XH['topology'][scene];cfg=plan['transfer']
    z=evidence('unseen',cams,items,app,visual,None,None,'unspecified')
    z.update(build_context(items,app,visual,None))
    masks=[load_gait(s,c,320) for c in cams]
    g,q=gait_matrix(keys,masks,'multi')
    image=make_route(z,'unseen',dict(method='visual',dino=.4))
    unsupervised,hint=infer(z,items,cfg)
    base={'osnet':z['raw'],'appearance':image,'auto':unsupervised['auto'],'landmark':unsupervised[plan['choice']]}
    # All automatic scores above are complete before entering topology or geometry.
    gsp=evidence('unseen',cams,items,app,visual,cal,None,topo)
    gsp.update(build_context(items,app,visual,cal))
    timebase,physical,velocity=rules(gsp,items,image,cfg,topo,cal,plan['speed'])
    base.update(time=timebase,routed=physical,velocity=velocity)
    scale=get_scale(spec,'unseen','uncalibrated' if topo=='transit' else 'generic',320,'multi')
    orders={k:ordinary(score) for k,score in base.items()}
    for i,name in enumerate(('motion','still','shuffle1','shuffle2','shuffle3','shuffle4','shuffle5')):
        orders[name]=ranked(physical,g[i],q,scale)
        for j in [0,1]:assert np.array_equal(np.sort(orders[name][j][:,:5],1),np.sort(orders['routed'][j][:,:5],1))
    orders['landmark_motion']=ranked(base['landmark'],g[0],q,get_scale(spec,'unseen','auto',320,'multi'))
    gates={}
    for name in ['osnet','appearance','auto','landmark','time','routed','velocity','motion','landmark_motion']:
        src={'motion':'routed','landmark_motion':'landmark'}.get(name,name)
        usegeo=topo=='overlap' and src in ('routed','velocity')
        gates[name]=gate(base[src],orders[name],gsp if usegeo else z,'unseen',usegeo)
    f=path(s,scene)
    save_prediction(f,keys,orders,gates,available=np.isfinite(g[0])&(certainty(q)>0),enabled=np.asarray(scale['enabled']))
    sources={}
    for c in cams:
        receipt=load(CACHE/f'receipts/{s}_{c}.json')
        must(tracks_path(s,c),receipt['trk_file']);must(desc_path(s,c),receipt['look_file'])
        sources[str(c)]=dict(tracks=receipt['trk_file'],descriptors=receipt['look_file'],det=receipt['det_file'],
              gait=sha(CACHE/f'gait320/{s}_{c}.npz'),dino=sha(CACHE/f'dino/{s}_{c}.npz'),calibration=sha(DS/f'calibrations/cam_{c}.json'))
    return dict(clip=s,scene=scene,topology=topo,sha256=sha(f),gallery=list(map(len,keys)),sources=sources,**hint)
def predict():
    if XSEAL.exists():raise RuntimeError('Already sealed')
    plan,spec=guard()
    must(XPLAN,load(XROOT/'extract_status.json')['sha256'])
    enable();reports=[]
    for s in XTIME:
        for scene,cams in XPAIR.items():
            row=call(s,scene,cams,plan,spec);reports.append(row)
            print(s,scene,row['gallery'],row['enabled'],row['scored'],flush=True)
    assert len(reports)==24
    save(XSEAL,dict(policy=sha(XLOCK),primary=sha(CONFIG),subset=sha(XROOT/'extract_status.json'),reports=reports,completed=now()))
if __name__=='__main__':
    if sys.argv[1:] == ['--lock']:policy()
    elif not sys.argv[1:]:predict()
    else:raise SystemExit('Use --lock to register, or no flags for inference.')
