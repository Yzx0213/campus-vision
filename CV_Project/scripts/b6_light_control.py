"""Validation-only control. Never modifies model selection or the frozen config."""
from b6_select import *
def main():
    light=[]; alignment=[]
    for tag in ('s640','m960'):
        for c in CAMS:
            z=np.load(E/f'cache/val/{tag}_{c}.npz')
            a=z['boxes'];ids=z['ids'].tolist()
            start=1200 if c<20 else 3000
            assert ids==list(range(start,start+1200))
            coef,diag=calc_pair(a[a[:,0]<600],ids[:600],c)
            arr=a[a[:,0]>=600].copy();arr[:,0]-=600
            g,ig=gt(c,ids[600:],'h50')
            for mode in ('raw','cal'):
                if mode=='cal': arr[:,1:5]=correct(arr[:,1:5],coef)
                light.append(dict(model=tag,camera=c,mode=mode,**diag,**ap(arr,g,ig)))
            print('validation',tag,c,light[-2]['mAP@0.5'],light[-1]['mAP@0.5'],flush=True)
            if tag!='m960':continue
            arr=arr[(arr[:,0]>=3)&(arr[:,0]<597)].copy();arr[:,0]-=3
            for shift in range(-3,4):
                gs,ins=gt(c,ids[603+shift:1197+shift],'h50')
                alignment.append(dict(cam=c,gt_shift=shift,frames=594,**ap(arr,gs,ins)))
    write_csv(E/'light_control.csv',light)
    write_csv(E/'alignment_val.csv',alignment)
    for m in ['s640','m960']:
        print(m,*[float(np.mean([r['mAP@0.5'] for r in light if r['model']==m and r['mode']==s])) for s in ['raw','cal']])
    for shift in range(-3,4):
        print('shift',shift,round(float(np.mean([r['mAP@0.5'] for r in alignment if r['gt_shift']==shift])),6))
if __name__=='__main__':main()
