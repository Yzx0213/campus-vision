"""Global candidate selection. Historical B9 checks cannot be used to rank these candidates."""
from b9_support import *
from src.tracking.stable import stable

def configs():
    out={'B8':{}}
    for tag,beta,sigma,expand,trim,keep in [
        ('join',0.,0.,0.,0.,0.),
        ('align',.8,0.,0.,.20,.40),
        ('soft',.60,4.,0.,.30,.44),
        ('wide',.78,4.,.023,.32,.50),
        ('tight',.78,4.,-.023,.32,.50),
        ('kernel',.84,7.,0.,.36,.53),
        ('guard',.84,6.,.012,.46,.63),
        ('long',.55,9.,.010,.38,.56),
        ('bias',1.22,5.,.018,.35,.49),
        ('sparse',.75,6.,.03,.50,.66),
        ('strict',.74,6.,0.,.50,.67),
        ('light',.55,5.,.01,.18,.35)]:
        for gate,fill in [(0,0),(.49,12),(.34,12),(.26,18)]:
            out[f'{tag}_{gate}']=dict(beta=beta,sigma=sigma,expand=expand,trim=trim,keep=keep,gate=gate,fill=fill)
    return out

def sweep(s):
    assert s in ['val','other']
    path=S/f'{s}.csv'
    results=[]
    for c in CAMS:
        if s in NEW:
            for _ in range(1800):
                if (S/f'det/{s}_{c}.npz').is_file():break
                time.sleep(2)
        args=inputs(c,s);g=gt(c,sids(c,s));cache={}
        for name,policy in configs().items():
            pred=stable(*args,policy,cache)
            row=match_stats(g,pred)
            assert len({t['local_track_id'] for t in pred})==len(pred)
            results.append(dict(part=s,cam=c,name=name,**row))
        print('SCREEN',s,c,len(results),flush=True)
    write_csv(path,results)
    print('EVALUATED',s,flush=True)
def summarize(s):
    table=rows(S/f'{s}.csv');out={}
    for name in configs():
        r=[x for x in table if x['name']==name]
        assert len(r)==4
        d={k:mean(r,k) for k in ('IDF1','MOTA','precision','recall')}
        for k in ('windows','clean','measured','missed','changed','IDSW','FM','GT','FN','FP'):d[k]=sum(int(x[k]) for x in r)
        d['rate']=d['IDSW']/max(1,d['GT']-d['FN'])
        out[name]=d
    return out
def choose(part_list,lock=False):
    values={s:summarize(s) for s in part_list}
    choices=[]
    for name,policy in configs().items():
        scores=[];ok=True;record=dict(method=name)
        for s,table in values.items():
            a=table['B8'];x=table[name]
            di=x['IDF1']-a['IDF1'];dm=x['MOTA']-a['MOTA']
            dc=(x['clean']-a['clean'])/a['windows']
            dr=x['recall']-a['recall']
            dsw=(a['IDSW']-x['IDSW'])/max(1,a['IDSW'])
            df=(a['FM']-x['FM'])/max(1,a['FM'])
            # Penalize lost coverage. Use only global settings and comparable development runs.
            merit=.40*di+.31*dm+.20*dc+.066*dsw+.05*df+.18*min(0,dr)
            ok &= di>=-.003 and dm>=-.004 and dc>=-.012 and dr>=-.012 and dsw>=-.025 and df>=-.05
            scores.append(merit)
            record.update({s+'_'+k:x[k] for k in ('IDF1','MOTA','IDSW','FM','clean','recall')})
        merit=.72*np.mean(scores)+.28*min(scores)
        choices.append(dict(**record,ok=bool(ok),score=round(float(merit),8)))
    choices.sort(key=lambda t:(not t['ok'],-t['score']))
    print('Reference',next(t for t in choices if t['method']=='B8'))
    for t in choices[:4]:print(t)
    if not lock:return
    assert part_list==['val','other']
    best=choices[0];tag=best['method'] if best['score']>.00075 else 'B8'
    write_csv(S/'ranking.csv',choices)
    dump(S/'configs.json',configs())
    scripts=['scripts/b9_support.py','scripts/b9_stable.py','src/tracking/stable.py','experiments/b9/lock_mot.json']
    files=scripts+['experiments/b9/stable/'+f for f in ['val.csv','other.csv','ranking.csv','configs.json','protocol.json']]
    dump(S/'lock.json',dict(at=now(),method=tag,policy=configs()[tag],sha={f:sha(ROOT/f) for f in files}))
    print('LOCKED',tag,flush=True)
def verify_policy():
    check_mot()
    lock=load(S/'lock.json')
    for f,sig in lock['sha'].items():
        assert sha(ROOT/f)==sig,f
    assert lock['policy']==configs()[lock['method']]
    return lock['policy']
def infer_stable(c,ids,a):
    policy=verify_policy()
    return stable(*evidence(c,ids,a),policy)
def infer(parts):
    policy=verify_policy()
    (S/'tracks').mkdir(exist_ok=True)
    for s in parts:
        for c in CAMS:
            raw=stable(*inputs(c,s),policy)
            ids=sids(c,s)
            for t in raw:
                obs=t['observations'];f=[x['frame_idx'] for x in obs]
                assert f==sorted(set(f)) and all(ids[u['frame_idx']]==u['source_frame'] for u in obs)
            p=source(c,s)
            obj=dict(stats=dict(processed_frames=len(ids),lock=sha(S/'lock.json'),detector_input=matrix_hash(detinput(c,s))),tracklets=raw)
            if p.exists():assert obj==load(p)
            else:dump(p,obj)
            print('PREDICTIONS',s,c,len(raw),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--screen',nargs='+',default=[])
    parser.add_argument('--select',action='store_true');parser.add_argument('--infer',action='store_true')
    args=parser.parse_args()
    if args.screen or args.select:
        if (S/'lock.json').exists():raise FileExistsError(S/'lock.json')
        separated()
        for part in args.screen:sweep(part)
        if args.select:choose(['val','other'],True)
        else:choose(args.screen)
    if args.infer:infer(['val','other']+BENCH+EXTRA)
