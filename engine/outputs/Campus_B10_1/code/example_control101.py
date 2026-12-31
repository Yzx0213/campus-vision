"""Explain why strong visual candidates can fail the specific calibrated gate.
Read exported anonymous tracklets, not identity labels. No pixels needed.
"""
from common101 import *
from context101 import floor_tracks,synchronized
from matrix101 import geometry_input,world_distance
from geometry101 import consistency
def controls(base,calibrations_,output=None):
    from collections import defaultdict
    x=table(base/'trajectories.csv');p=table(base/'candidates.csv')
    a=[{},{}]
    for r in x:
        z=a[int(r['camera']=='B')].setdefault(r['track'],{'observations':[]})
        z['observations'].append(dict(source_frame=round(10*float(r['time_seconds'])),
             bbox_xyxy=list(map(float,[r[n] for n in ('x1','y1','x2','y2')])),interpolated=bool(int(r['interpolated']))))
    metrics=synchronized(*[floor_tracks(t,cal) for t,cal in zip(a,calibrations_)],list(map(len,a)))
    world,_=world_distance(*[geometry_input(t,cal,None) for t,cal in zip(a,calibrations_)])
    score,_=consistency(*a,calibrations_)
    first={r['query']:r['base'] for r in p}
    rows=[]
    for name,other in first.items():
        if name[0]!='A':continue
        i=list(a[0]).index(name);j=list(a[1]).index(other)
        n=int(metrics['coincident'][i,j]);sync=float(metrics['sync'][i,j]);geo=float(world[i,j])
        rows.append(dict(query=name,choice=other,mutual=int(first.get(other)==name),close_frames=n,
                 spatial_sync=round(sync,5),ground=round(geo,5),epipolar=round(float(score[i,j]),5),
                 passes_spatial=int(n>=8 and (sync>=.36 or geo>=.62))))
    if output:emit(output,rows)
    return rows
if __name__=='__main__':
    a=W/'demo_boot/media'
    cal=[load(a/f'cam_{c}.json') if (a/f'cam_{c}.json').exists() else calibrations(c) for c in [6,7]]
    print(controls(D/'demo',cal,R/'demo_screen.csv'))
