"""Pre-test extension B10-C. Pool unlabeled score ranges, never access GT or change the gate."""
from infer10 import *
def pool():
    if (OUT/'frozen.json').exists():raise FileExistsError('Locked')
    cfg={};orig=read(OUT/'scales.json')
    for scene in PAIRS:
        rr,gg=[],[]
        for s in DEV:
            dat=data(scene,s,'B8')
            for b,g,ok,strict in pairs(dat):
                rr.extend(range_stats(b,g[0],ok));gg.extend(range_stats(b,g[7],ok))
            if s=='dev' and orig[scene]!=dict(ordered=scales(rr),gei=scales(gg)):raise ValueError('original scales changed')
        cfg[scene]=dict(ordered=scales(rr),gei=scales(gg))
        print(scene,len(rr),cfg[scene])
    dump(OUT/'pooled_scales.json',cfg)
if __name__=='__main__':pool()
