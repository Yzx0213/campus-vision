"""Isolated reuse of frozen segmentation and embedding on B8 plaza. No GT access."""
from scope10 import *
from sil10 import YOLO,run_camera
from features10 import official,infer_group
from infer10 import data,pairs
from rank10 import scales,range_stats
def main():
    validate_release()
    stage=['dev','fit','val']+list(TEST)
    ref={(r['part'],int(r['camera'])):r for name in ['masks_dev','masks_eval'] for r in rows(RESULT/(name+'.csv')) if r['version']=='B8'}
    p=WORK/'models/yolo11s-seg.pt';require(p,PROTOCOL['model']['seg_sha256'])
    model=YOLO(str(p),task='segment')
    gait=official()
    masks=[];info=[]
    for s in stage:
        for c in PAIRS['plaza']:
            r=run_camera(model,'B8',s,c)
            if s!='fit':
                for k in ('windows','crops','usable','valid','gap','too_few','continuous'):
                    if int(ref[s,c][k])!=r[k]:raise RuntimeError((s,c,k,'not reproduced'))
            masks.append(r)
            infer_group(gait,'B8',s,c)
            savecsv(EVID/'mask_check.csv',masks)
        if s in ('fit','dev','val'):
            a=data('plaza',s,'B8')
            rr=[];di=[]
            for b,g,ok,_ in pairs(a):
                spreads=range_stats(b,g[0],ok)
                rr.extend(spreads);di.append(len(spreads))
            info.append((s,rr,di,len(a[0][0])+len(a[0][1]),int(sum((n>0).sum() for n in a[5]))))
            cases={k:dict(total_tracks=n,mask_valid=active,valid_spreads=len(group),directions=d) for k,group,d,n,active in info}
            for subset in [('dev',),('dev','fit'),('dev','val'),('dev','fit','val')]:
                if set(subset)<=set(cases):
                    cases['+'.join(subset)+'_scale']=scales([r for k,g,_,_,_ in info if k in subset for r in g])
            dump(EVID/'extra_calibration.json',cases)
            print(s,'spreads',di,len(rr),flush=True)
    print('REPRODUCED',len(masks),'camera-time groups')
if __name__=='__main__':main()
