"""Common support reports for the automatic alignment check and extra cameras."""
from common101 import *
from score101 import find_rank
import evaluate101 as ev
from collections import defaultdict,Counter
def check_matrix(orders,keys):
    for name,m in orders.items():
        for q,a in enumerate(m):
            if a.shape!=(len(keys[q]),len(keys[1-q])):raise ValueError('gallery dimensions '+name)
            if not np.all(np.sort(a,axis=1)==np.arange(a.shape[1])[None,:]):raise ValueError('not a permutation')
def save_prediction(path,keys,orders,gates,**other):
    check_matrix(orders,keys)
    values={f'rank{j}_'+k:order for k,pair in orders.items() for j,order in enumerate(pair)}
    values.update({'gate_'+name:mat for name,mat in gates.items()})
    npz(path,one=np.asarray(keys[0],dtype='U64'),two=np.asarray(keys[1],dtype='U64'),**values,**other)
def read_prediction(path,receipt):
    must(path,receipt['sha256'])
    with np.load(path,allow_pickle=False) as f:
        keys=[f[k].tolist() for k in ('one','two')]
        orders={k[6:]:(f[k],f['rank1_'+k[6:]]) for k in f.files if k.startswith('rank0_')}
        gates={k[5:]:f[k] for k in f.files if k.startswith('gate_')}
        other={k:f[k] for k in f.files if k not in ('one','two') and not k.startswith(('gate_','rank0_','rank1_'))}
    check_matrix(orders,keys);return keys,orders,gates,other
def query_rows(s,scene,y,orders,extra):
    for side,q in enumerate(y):
        gallery=y[1-side]
        for i,p in enumerate(q):
            if p<0:continue
            truth=gallery==p
            if not truth.any():continue
            marks={};quality={}
            for method,lr in orders.items():
                pos,ap=find_rank(truth,lr[side][i])
                marks[method]=(float(pos==1),float(pos<=5),ap)
            if 'shuffle1' in orders:
                marks['shuffle_mean']=tuple(np.asarray([marks[f'shuffle{x}'] for x in range(1,6)]).mean(0))
            if 'available' in extra:
                avail=(extra['available'] if not side else extra['available'].T)[i]
                base=orders['routed'][side][i]
                enabled=bool(extra['enabled']);first=base[0];top=base[:5]
                eligible=enabled and avail[first] and avail[top].sum()>=2
                usable=eligible and (truth[top]&avail[top]).any()
                quality=dict(paired=int(bool(np.any(truth&avail))),active=int(eligible),errors=int(not truth[first]),
                       in5=int(not truth[first] and truth[top].any()),actionable=int(not truth[first] and usable),
                       wins=int(marks['motion'][0]>marks['routed'][0]),losses=int(marks['motion'][0]<marks['routed'][0]),
                       changed=int(first!=orders['motion'][side][i,0]))
                assert not quality['wins'] or quality['actionable']
            yield s,scene,side,int(p),marks,quality
def report(folder,parts,scopes,readtruth,contrasts):
    output=defaultdict(list)
    for th in (.30,.50):
        allrows=[];recommend=[];methods=None
        for rec in parts:
            s,sc=rec['clip'],rec['scene']
            keys,y,orders,gates,extra=readtruth(rec,th)
            rows=list(query_rows(s,sc,y,orders,extra))
            allrows+=rows;recommend+=list(ev.acceptance(s,sc,y,orders,gates))
            current=list(orders)+(['shuffle_mean'] if 'shuffle1' in orders else [])
            if methods is None:methods=current
            assert set(current)==set(methods)
            for name in methods:
                output['by_period'].append(dict(scene=sc,clip=s,cutoff=th,method=name,tracks_a=len(keys[0]),tracks_b=len(keys[1]),
                    **ev.counts(ev.unpack(rows,name))))
        for scene,names in scopes.items():
            info=dict(scene=scene,cutoff=th)
            data=[r for r in allrows if r[1] in names]
            series={k:ev.unpack(data,k) for k in methods}
            for method,stat in series.items():
                output['summary'].append(dict(**info,method=method,identities=len({q[3] for q in data}),**ev.counts(stat)))
            before=ev.CONTRASTS
            try:
                ev.CONTRASTS=contrasts
                for r in ev.paired(data,series):output['paired'].append(dict(**info,**r))
            finally:ev.CONTRASTS=before
            sub=[r for r in recommend if r['scene'] in names]
            for m in sorted({r['method'] for r in sub}):
                output['gates'].append(dict(**info,method=m,**ev.gate_summary([r for r in sub if r['method']==m])))
            if data and data[0][5]:
                output['coverage'].append(dict(**info,n=len(data),**{k:sum(r[5][k] for r in data) for k in data[0][5]}))
    for key,values in output.items():
        if values:emit(folder/(key+'.csv'),values)
    for r in output['summary']:
        if r['cutoff']==.3 and r['method'] in ['osnet','selfmap','auto','routed','motion','selected','reference','landmark','velocity','physical']:
            print(r['scene'],r['method'],r['correct'],r['n'],r['mAP'],flush=True)
    return output
