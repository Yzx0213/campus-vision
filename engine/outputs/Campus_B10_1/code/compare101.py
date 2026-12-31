"""Secondary dashboard. Only aggregate counts, no raw tracklets or prediction vectors."""
from common101 import *
from records101 import records
def pack():
    keys=['summary','paired','by_period','gates','coverage','pipeline','detection_mot','continuity','temporal_summary','temporal_ap']
    z={}
    for dest,name in [('main','new'),('extension','extension'),('auto','automatic'),
                      ('learn_auto','metric/portable'),('learn_geo','metric/calibrated'),
                      ('ext_auto','extension_metric/portable'),('ext_geo','extension_metric/calibrated')]:
        block={}
        for k in keys:
            file=R/name/(k+'.csv')
            if not file.is_file():continue
            rows=records(file)
            if k=='summary':
                rows=[r for r in rows if r['method'] in ('osnet','reference','appearance','auto','selected','timed','proposed','quality_multi','auto_motion',
                        'uncalibrated','routed','motion','time','velocity','landmark','landmark_motion','learned','fixed','still','shuffle_mean')]
            elif k=='paired':
                rows=[r for r in rows if r['method'] in ('selected','proposed','routed','quality_multi','landmark','motion','learned','velocity','auto')]
            elif k=='by_period':rows=[r for r in rows if r['method'] in ('osnet','auto','selected','proposed','quality_multi','routed','motion','landmark')]
            block[k]=rows
        assert len(block['summary'])>0 and len(block['paired'])>0
        z[dest]=block
    z['data']={k:load(D/f'design/{k}.json')['holdout'] for k in ['split','extension_split']}
    for key,tag in [('main','new'),('extension','extension')]:
        extra=R/('stress' if key=='main' else 'extension_stress')
        if (extra/'summary.csv').is_file():
            z[key]['stress']=records(extra/'summary.csv')
        f=R/(tag+'_curve_summary.csv')
        if not f.is_file():continue
        rows=records(f)
        if key=='extension':
            for scene,pairs in z['data']['extension_split']['categories'].items():
                if any(v['scene']==scene for v in rows):continue
                for mode in ('all','h50'):
                    field=[v for v in rows if v['scene'] in pairs and v['policy']==mode]
                    assert len(field)==len(pairs) and len({v['frames'] for v in field})==1
                    rows.append(dict(scene=scene,policy=mode,frames=sum(v['frames'] for v in field),
                                     **{k:sum(v[k] for v in field)/len(field) for k in ['AP50','AP50_95']}))
        z[key]['curves']=rows
    z['training']={m:{k:{f:v[f] for f in ('n_query','n_id','n_comparisons')} for k,v in node.items()} for m,node in load(D/'design/metric.json')['model'].items()}
    return z
def main():
    template=(D/'code/compare101.html').read_text(encoding='utf-8')
    buf=json.dumps(pack(),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    assert template.count('__PACKET__')==1
    dest=D/'00_新机位与训练对照.html'
    dest.write_text(template.replace('__PACKET__',buf),encoding='utf-8')
    print(dest.name,dest.stat().st_size)
if __name__=='__main__':main()
