"""Local-only anonymous mask contact sheet for a deterministic technical QC sample."""
from common10 import *
def panel():
    import cv2
    rows_out=[];indices=[]
    for c in [23,24,12,15]:
        samples=[]
        for part in DEV:
            p=mask_path('B8',part,c)
            if not p.exists():continue
            with np.load(p,allow_pickle=False) as a:
                frames=a['frames'];data=a['sil'];gate=a['gate']
                for j in np.flatnonzero(gate):
                    b=data[j][frames[j]>=0];samples.append(b)
        if not samples:continue
        for j in np.rint(np.linspace(0,len(samples)-1,min(6,len(samples)))).astype(int):
            seg=samples[j];pick=np.rint(np.linspace(0,len(seg)-1,10)).astype(int)
            row=np.hstack([np.pad(seg[i],((1,1),(1,1)),constant_values=35) for i in pick])
            rows_out.append(row);indices.append([c,int(j)])
    if rows_out:
        image=np.vstack(rows_out)
        cv2.imencode('.png',image)[1].tofile(WORK/'test/qc.png')
        print('QC',len(indices),'rows',indices)
if __name__=='__main__':panel()
