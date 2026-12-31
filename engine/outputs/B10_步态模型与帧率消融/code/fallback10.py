"""Post-hoc coverage-only ablation. No labels, no recognition, no candidate score changes."""
from scope10 import *
import sil10,windows10
def altpath(v,s,c):return SBOX/f'alt_{v}_{s}_{c}.npz'
def alternate(v,s,c):
    first=windows10.plan(v,s,c)
    with np.load(mask_path(v,s,c),allow_pickle=False) as z:
        failed=set(z['keys'][~z['gate']])
    tr=read(tracks_path(v,s,c))['tracklets']
    table={f"cam_{c}:T{t['local_track_id']}":t for t in tr}
    out={}
    for k in first:
        if k not in failed:continue
        start=first[k][0]['source_frame']
        alt={'observations':[o for o in table[k]['observations'] if o['source_frame']<start or o['source_frame']>=start+30]}
        out[k]=windows10.select(alt)
        if out[k]:assert not {r['source_frame'] for r in out[k]}&{r['source_frame'] for r in first[k]}
    return out
def main():
    validate_release()
    p=WORK/'models/yolo11s-seg.pt';require(p,PROTOCOL['model']['seg_sha256'])
    model=sil10.YOLO(str(p),task='segment')
    sil10.plan=alternate;sil10.mask_path=altpath
    stats=[]
    for s in TEST:
        for c in PAIRS['plaza']:
            p=mask_path('B8',s,c)
            for _ in range(160):
                if p.is_file():break
                time.sleep(1.)
            stats.append(sil10.run_camera(model,'B8',s,c));savecsv(EVID/'second_window.csv',stats)
    print({k:sum(r[k] for r in stats) for k in ['tracks','windows','crops','usable']})
if __name__=='__main__':main()
