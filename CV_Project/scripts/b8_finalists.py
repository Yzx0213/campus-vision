"""Last validation pass, combining the retained association modes with temporal smoothing."""
from b8_dev import *
from copy import deepcopy

def combined(source,minimum,qual,span,fill):
    cfg=deepcopy(options[source])
    cfg['post'].update(minimum=minimum,quality=qual,span=span,fill=fill,repair=20,strength=.94)
    return cfg

def finalists():
    out={'main':options['main'],'stronger':options['stronger'],'byte_mid':options['byte_mid']}
    for name in ['byte_mid','byte_slow']:
        for tier,values in [('reg',(8,.38,9,12)),('plus',(11,.43,11,14)),('clean',(12,.5,11,14)),
                            ('robust',(12,.54,9,12)),('long',(15,.46,13,16))]:
            out[name+'_'+tier]=combined(name,*values)
    return out

def last():
    assert not (B/'tracking_lock.json').exists()
    folder=B/'finalists'
    folder.mkdir(exist_ok=True)
    opts=finalists();data=[]
    for c in CAMS:
        ids=ids_for(c,'val')
        x=load_calibrated(c,'val','cal2')
        base=reference(c,'val')
        g=load_data(c,'val')
        cache={}
        for name,opt in opts.items():
            if opt['family']=='byte':
                key=json.dumps(opt['association'],sort_keys=True)
                if key not in cache:
                    cfg=deepcopy(opt)
                    cfg['post']=dict(minimum=3,strength=0.,fill=0,repair=0)
                    cache[key]=to_arrays(predict(x,ids,c,cfg,base))
                output=records(cache[key],ids,**opt['post'])
            else:output=predict(x,ids,c,opt,base)
            r=score_records(c,'val',name,folder/f'{name}_{c}.json',output,g)
            data.append(r)
            print(c,name,r['IDF1'],r['IDSW'],r['id_rate'],flush=True)
        write_csv(folder/'val.csv',data)
    agg=select_summary(aggregate(data))
    write_csv(folder/'ranking.csv',agg)
    dump(folder/'options.json',opts)
    for r in agg[:5]:print(r['method'],r['IDF1'],r['MOTA'],r['IDSW'],r['id_rate'],r['criterion'],flush=True)
    print('FINALISTS COMPLETE')
if __name__=='__main__':last()