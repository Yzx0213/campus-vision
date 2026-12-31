"""Per-camera region occupancy and duration. A track fragment only counts when observed."""
import math
def region(x,y,columns=3,rows=3):
    return min(rows-1,max(0,int(y*rows)))*columns+min(columns-1,max(0,int(x*columns)))
def occupancy(traces,frames,rate):
    if not math.isfinite(rate) or rate<=0 or frames<1:raise ValueError('无效时间刻度')
    out=[];stats=[]
    for side in [0,1]:
        density=[0]*(18*32)
        counts=[[0]*frames for _ in range(10)];members=[set() for _ in range(10)]
        for track in traces:
            if track['side']!=side:continue
            observed=set()
            for point in track['points']:
                if len(point)>5 and point[5]:continue
                t,x,y=point[:3];i=round(t*rate)
                if not 0<=i<frames or i in observed:raise ValueError('invalid sample time')
                observed.add(i)
                a=region(x,y)
                density[region(x,y,32,18)]+=1
                for j in (a,9):
                    counts[j][i]+=1;members[j].add(track['id'])
        if [sum(x) for x in zip(*counts[:9])]!=counts[9]:raise ValueError('density count mismatch')
        if sum(density)!=sum(counts[9]):raise ValueError('dwell time mismatch')
        for i,values in enumerate(counts):
            stats.append(dict(camera='AB'[side],zone=str(i+1) if i<9 else 'all',tracklets=len(members[i]),
                max_occupancy=max(values),mean_occupancy=round(sum(values)/frames,4),track_seconds=round(sum(values)/rate,3)))
        seconds=[[round(v/rate,5) for v in density[i:i+32]] for i in range(0,len(density),32)]
        out.append(dict(density=seconds,occupancy=counts,tracks=[len(x) for x in members]))
    return out,stats
