"""Run local stages in sequence. Every subprocess starts in a clean interpreter."""
from common101 import *
import argparse,subprocess,ctypes
def task(name,args,tag):
    print('START',now(),tag,flush=True)
    t=time.monotonic()
    with (W/f'log/{tag}.txt').open('wb') as f,(W/f'log/{tag}.err').open('wb') as g:
        r=subprocess.run([sys.executable,'-B','-u',str(D/'code'/(name+'.py')),*args],cwd=W,stdout=f,stderr=g,
                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('FINISH',tag,r.returncode,'s',round(time.monotonic()-t,1),flush=True)
    if r.returncode:raise RuntimeError('check log/'+tag+'.err')
def infer():
    if not (W/'extract_status.json').exists():task('extract_subset',[],'extract_subset')
    task('vision101',['allnew'],'vision_new')
    task('stable101',[],'stable_held')
    task('supplement101',[],'supplement')
    parts=['dev','valid','history','supp','allnew']
    task('appearance101',parts,'visual_all')
    for size in ('320','512'):
        for entry in ('silhouette101','gait101'):
            task(entry,[*parts,'--size',size],entry+'_'+size+'_all')
    for stage in ['mask','gait']:task('partial101',[stage,*parts],'short_'+stage+'_all')
def check():
    clips_=[(s,c) for group in ('old','supp','allnew') for s,n,cs in clips(group) for c in cs]
    if len(set(clips_))!=96:raise ValueError('expected 96 camera blocks')
    status=load(W/'extract_status.json');must(SPLIT,status['sha256'])
    if status['selected']!=26880:raise ValueError('subset count')
    for s,c in clips_:
        for sub in ('dino','mask320','mask512','gait320','gait512','partial_mask','partial_gait'):
            if not (CACHE/f'{sub}/{s}_{c}.npz').exists():raise FileNotFoundError((sub,s,c))
    print('All inference blocks present.',flush=True)
def score():
    check()
    if not (D/'design/frozen.json').exists():task('freeze101',[],'final_freeze')
    if not (R/'seal.json').exists():task('predict101',['dev','valid','history','supp','boot','new'],'final_predict')
    sets=['new','history','dev','valid','supp']
    task('evaluate101',sets,'final_eval')
    task('diagnose101',sets,'final_diag')
    task('trackcheck101',[],'final_trackcheck')
def main():
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=['prepare','infer','check','score'])
    args=p.parse_args()
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for step in args.stages:
        if step=='prepare':
            if (D/'design/frozen.json').exists():raise RuntimeError('Existing policy is locked. Reuse it or clone a new research folder.')
            for name in ['develop101','choose101','fittravel101','travel_select101']:task(name,[],'plan_'+name)
        elif step=='infer':infer()
        elif step=='check':check()
        elif step=='score':score()
    print('COMPLETE',now(),flush=True)
if __name__=='__main__':main()
