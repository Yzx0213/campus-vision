"""Post-hoc generalization checks. Frozen order files only, never an input to a ranker.
Phase order means research order (main, extension, D, R), not video time.
Do not export person codes. Compare only within sequence 1.
"""
from common101 import *
from collections import defaultdict,Counter
from funnel101 import assign
from transfer_metrics101 import read_prediction
from src.evaluation.scout_gt import load_scout_mot_gt
from functools import lru_cache
import evaluate101 as main
import transfer101 as addon
import adaptive_metric101 as learned
PLAN=D/'design/cohorts.json'
def declare():
    if any(f.exists() for f in [PLAN,R/'repeat/seal.json',R/'distance/seal.json']):raise RuntimeError('registration closed')
    save(PLAN,dict(created=now(),purpose='Supplement after main and extension. Check whether query gains transfer to additional annotated identities. No new estimates of model weights, labels are used for grouping scores after sealing only.',
        choices='Use S1 within-sequence person codes only. Never join to the training sequence. Compare both directions, identical galleries. Produce groups for all, same camera pair previously queried, no earlier query on that pair, no earlier query on any pair, and absent even as a one-camera annotation in earlier experiments. Research order, not footage chronology. The D original and fine-tuned variants share the same earlier set. The R variants share the union of the previous three tests. Bootstrap uncertainty in the primary tables still applies to its original population.',
        focus='On 20/21 R1-R6 original detector, report motion versus routed for those who were not eligible in 20/21 X1-X4. Report counts at 30% and 50% support. Compare macro per-identity hits and first chronological eligible query per person per pair as sensitivity checks. Preserve the full candidate list, historical identity codes may appear as distractors. If no new identities are present, report no denominator.',
        interpretation='Not a disjoint-person train/test guarantee, not an independent campus, not a count of new real-world people.',
        code=sha(Path(__file__)),files={x:sha(D/f'design/{x}.json') for x in ['split','extension_split','distance','replication']}))
def recipe(phase):
    return load(D/f'design/{dict(main="split",extension="extension_split",distance="distance",repeat="replication")[phase]}.json')['holdout']
def trials(phase):
    if phase=='main':return load(R/'seal.json')['banks']
    if phase=='extension':return load(addon.XSEAL)['reports']
    seal=R/phase/'seal.json'
    f=load(seal)
    assert f['completed']>=load(PLAN)['created']
    if phase=='distance':must(D/'design/distance_policy.json',f['choice'])
    if phase=='repeat':must(D/'design/replication_policy.json',f['policy'])
    return [a for a in f['pairs'] if a['arm'] in ['old','far']]
def open_group(phase,rec,cams):
    s,sc=rec['clip'],rec['scene']
    if phase=='main':
        keys,orders,_,_=main.read_pred(s,sc,rec)
        sel=[selected(s,c) for c in cams]
        a,b='proposed','quality_multi'
    elif phase=='extension':
        keys,orders,_,_=read_prediction(addon.path(s,sc),rec)
        sel=[selected(s,c) for c in cams]
        a,b='routed','motion'
    else:
        arm=rec['arm'];base=W/phase
        keys,orders,_,_=read_prediction(base/f'pairs/{arm}/{s}_{sc}.npz',rec)
        sel=[]
        for c in cams:
            signed=next(r for r in load(R/phase/'seal.json')['cameras'] if r['clip']==s and r['camera']==c and r.get('arm',arm)==arm)
            loc=base/f'frames_out/{arm}/{s}_{c}/tracks.json'
            digests=signed['track'] if phase=='repeat' else signed['track'][arm]
            must(loc,digests['tracks.json']);must(loc.with_name('osnet.npz'),digests['osnet.npz'])
            with np.load(loc.with_name('osnet.npz'),allow_pickle=False) as f:ok=set(f['keys'].tolist())
            sel.append({k:t for t in load(loc)['tracklets'] if (k:=groupkey(c,t['local_track_id'])) in ok})
        a,b='routed','motion'
    assert keys==[list(g) for g in sel]
    if phase in ['main','extension']:
        meta=load(learned.AMAIN if phase=='main' else learned.AEXTRA)
        sig=next(r for r in meta['reports'] if r['clip']==s and r['scene']==sc)
        more,values,_,_=read_prediction(learned.path(s,sc),sig);assert more==keys
        orders['learned']=values['calibrated'];orders['trained_motion']=values['calibrated_motion']
        orders['learned_free']=values['portable'];orders['free_motion']=values['portable_motion']
    lookup=dict(osnet='osnet',base=a,gait=b,still='still',learned='learned',trained_motion='trained_motion',portable='learned_free',free_motion='free_motion')
    names=[f'shuffle{i}' for i in range(1,6)]
    return sel,{x:orders[m] for x,m in lookup.items()},[orders[m] for m in names]
@lru_cache(maxsize=4)
def annotated(cam,first,last):
    return load_scout_mot_gt(DS/f'annotations/mot_format/sequence_1/cam_{cam}.txt',source_frame_ids=list(range(first,last)))
def score_group(phase,rec,h,visible):
    s,sc=rec['clip'],rec['scene'];cams=h['pairs'][sc]
    selection,orders,random_orders=open_group(phase,rec,cams)
    truth=[annotated(c,*h['test'][s]) for c in cams]
    visible.update(x['gt_id'] for g in truth for frame in g.values() for x in frame)
    answers=[]
    for cutoff in [.3,.5]:
        y=[]
        for c,g,items in zip(cams,truth,selection):
            ids=assign(c,g,items,cutoff)
            y.append(np.array([int(ids[k]) if ids.get(k) is not None else -1 for k in items],int))
        for j in [0,1]:
            for i,pid in enumerate(y[j]):
                gallery=y[1-j]
                if pid<0 or not np.any(gallery==pid):continue
                def hit(m):return int(gallery[m[j][i,0]]==pid)
                row={k:hit(t) for k,t in orders.items()}
                row['shuffled']=sum(map(hit,random_orders))/5
                track=list(selection[j].values())[i]
                start=min(t['source_frame'] for t in track['observations'])
                answers.append(dict(scene=sc,arm=rec.get('arm','old'),person=int(pid),cutoff=cutoff,start=(start,j,i),scores=row))
    return answers
def stats(rows):
    n=len(rows);people=set(q['person'] for q in rows);weights=Counter(q['person'] for q in rows)
    names=['osnet','base','gait','still','shuffled','learned','trained_motion','portable','free_motion']
    out=dict(n=n,identities=len(people))
    for k in names:out[k]=round(sum(q['scores'][k] for q in rows),4)
    for k in ('base','gait','learned','trained_motion'):
        out[k+'_person']=round(sum(q['scores'][k]/weights[q['person']] for q in rows)/len(people),7) if n else None
    for a,b in [('gait','base'),('trained_motion','learned')]:
        z=Counter();d=[]
        for q in rows:
            delta=q['scores'][a]-q['scores'][b];z[q['person']]+=delta;d.append(delta)
        for name,vals in [('wins',d),('people_better',z.values())]:out[a+'_'+name]=sum(v>0 for v in vals)
        for name,vals in [('losses',d),('people_worse',z.values())]:out[a+'_'+name]=sum(v<0 for v in vals)
    return out
def analyze(phases):
    spec=load(PLAN);must(Path(__file__),spec['code'])
    for n,h in spec['files'].items():must(D/f'design/{n}.json',h)
    observed=set();queried=defaultdict(set);out=[]
    for phase in phases:
        source=trials(phase);h=recipe(phase);fresh=set();rows=[]
        print('START',phase,len(source),flush=True)
        for rec in source:
            rows.extend(score_group(phase,rec,h,fresh))
            print(rec['clip'],rec['scene'],rec.get('arm','old'),len(rows),flush=True)
        for arm in sorted({r.get('arm','old') for r in source}):
            for cut in [.3,.5]:
                for scene in [*h['pairs'],'overall']:
                    eligible=[r for r in rows if r['cutoff']==cut and r['arm']==arm and scene in (r['scene'],'overall')]
                    first={}
                    for r in sorted(eligible,key=lambda z:z['start']):first.setdefault((r['scene'],r['person']),r)
                    sets=dict(all=eligible,first=list(first.values()),
                         repeat_pair=[r for r in eligible if r['person'] in queried[cut,r['scene']]],
                         fresh_pair=[r for r in eligible if r['person'] not in queried[cut,r['scene']]],
                         fresh_query=[r for r in eligible if r['person'] not in queried[cut,'overall']],
                         unseen_code=[r for r in eligible if r['person'] not in observed])
                    for group,items in sets.items():
                        result=dict(phase=phase,arm=arm,cutoff=cut,scene=scene,group=group,**stats(items));out.append(result)
                    if scene!='overall':
                        folder={'main':'new','extension':'extension'}.get(phase,phase+'/'+arm)
                        ref=next(z for z in table(R/f'{folder}/summary.csv') if z['scene']==scene and float(z['cutoff'])==cut and z['method']==('quality_multi' if phase=='main' else 'motion'))
                        assert len(eligible)==int(ref['n']) and stats(eligible)['gait']==float(ref['correct'])
        for r in rows:
            for sc in [r['scene'],'overall']:queried[r['cutoff'],sc].add(r['person'])
        observed.update(fresh)
    if len(phases)==4:
        emit(R/'cohorts.csv',out)
        save(R/'cohort_check.json',dict(completed=now(),plan=sha(PLAN),rows=len(out),sha256=sha(R/'cohorts.csv')))
    else:emit(W/'cohorts_preview.csv',out)
    print('Completed',len(out),now(),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['register']:declare()
    elif sys.argv[1:]==['preview']:analyze(['main','extension'])
    elif not sys.argv[1:]:analyze(['main','extension','distance','repeat'])
    else:raise SystemExit('register | preview | no args (all)')
