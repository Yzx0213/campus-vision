"""Build a self-contained local report with only de-identified aggregate metrics."""
from common101 import *
import argparse
def render(trial=False):
    packet=load(W/('trial_aggregate.json' if trial else 'aggregate.json'))
    assert packet['trial']==trial
    shown={'osnet','reference','appearance','auto','auto_motion','uncalibrated','simple_motion','visual_motion','basic','proposed',
           'generic','quality_single','quality_multi','quality_auto','quality_best','quality_retry','source_single','source_retry','source_multi',
           'source_rescue','quality_rescue','quality_multi_hq','fixed_multi','wide','travel','travel_motion','still','shuffle_mean',
           'still_hq','shuffle_mean_hq','still_rescue','shuffle_mean_rescue','osnet_physical','physical_only','standalone_dino'}
    for sp in ('new','history','dev','valid','supp'):
        if sp not in packet:continue
        block=packet[sp]
        for k in list(block):
            if k not in ('summary','paired','by_period','coverage','failure','gates','gait_only','alignment','pipeline','continuity','detection_mot','input','support'):
                del block[k];continue
            if k in ('gait_only','alignment'):
                block[k]=[r for r in block[k] if r['method'] in ('ordered','still','shuffle_mean','proposed','reference') and r.get('subset','own')=='own']
            elif k=='by_period':
                block[k]=[r for r in block[k] if r['method'] in ('proposed','quality_multi','reference','osnet','auto')]
            elif k in ('summary','paired'):block[k]=[r for r in block[k] if r['method'] in shown]
    template=(D/'code/report101.html').read_text(encoding='utf-8')
    assert template.count('__PACKET__')==1
    data=json.dumps(packet,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    dest=W/'qa/results.html' if trial else D/'00_跨镜检索与步态实测.html'
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_text(template.replace('__PACKET__',data),encoding='utf-8')
    print('HTML',dest.name,dest.stat().st_size)
if __name__=='__main__':
    opts=argparse.ArgumentParser();opts.add_argument('--trial',action='store_true');render(opts.parse_args().trial)
