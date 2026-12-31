"""Tiny anonymous numerical fixtures for the viewer. These are not evaluation results."""
from review101 import render
from common101 import W
def make():
    path=W/'qa';path.mkdir(parents=True,exist_ok=True)
    traces=[]
    for i,name in enumerate(['A001','A002','B001','B002']):
        points=[[j/10, .18+.32*(i%2)+j/500.,.35+.04*i+j/1000.,.034,.19,int(16<j<23)] for j in range(100)]
        traces.append(dict(id=name,side=int(i>=2),points=points,searchable=True))
    proposals=[dict(query='A001',display='B001',gait='B001',base='B001',state='same',candidates='B001 B002',recommended=True),
        dict(query='B001',display='A001',gait='A001',base='A001',state='same',candidates='A001 A002',recommended=True),
        dict(query='A002',display='B002',gait='B001',base='B002',state='different',candidates='B002 B001',recommended=False),
        dict(query='B002',display='A002',gait='A002',base='A002',state='missing',candidates='A002 A001',recommended=False)]
    for empty in (True,False):
        meta=dict(profile='generic',synthetic=True,sample_rate=10.,seconds=10,mode='overlap',notes=['Synthetic QA only'],gait='compare',
            streams=[dict(width=1920,height=1080),dict(width=800,height=600)],paired_candidates=0 if empty else 1,
            track_counts=[0,0] if empty else [2,2])
        render(path/('empty.html' if empty else 'sample.html'),meta,[] if empty else proposals,[] if empty else traces)
if __name__=='__main__':make()
