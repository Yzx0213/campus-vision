"""Build the detector and person-level coverage explorer from aggregate tables only."""
from records101 import *
from verify_distance101 import check_distance
def packet():
    source=R/'distance'
    z={k:records(source/(k+'.csv')) for k in ['detection','tracking','pipeline','pipeline_pairs','localization','training_data','validation','routing','tracking_dev']}
    z.update(policy=load(D/'design/distance_policy.json'),plan=load(D/'design/distance.json'),runs=load(source/'training.json'))
    for name in ['summary','gates','coverage','paired']:
        z[name]=[dict(r,arm=arm) for arm in ['old','far','adaptive'] for r in records(source/arm/(name+'.csv'))]
    return z
def write():
    check_distance()
    f=D/'00_远景检测与全流程.html'
    template=(D/'code/distance_view101.html').read_text(encoding='utf-8')
    blob=json.dumps(packet(),allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('<','\u005cu003c').replace('>','\u005cu003e').replace('&','\u005cu0026')
    assert template.count('__PACK__')==1
    f.write_text(template.replace('__PACK__',blob),encoding='utf-8')
    print(f)
if __name__=='__main__':write()
