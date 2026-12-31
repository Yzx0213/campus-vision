"""Additional detector-only operating point. ByteTrack always sees inputs at .05."""
from b7_common import *
def b6_array(c,split):
    if split=='fresh':a=get_prediction(split,'b6',c)
    else:
        with np.load(OLD/f'cache/{split}/m960_{c}.npz') as z:
            ids=z['ids'].tolist()
            a=z['boxes'].copy()
        if split=='val':
            ids=ids[600:]
            a=a[a[:,0]>=600].copy();a[:,0]-=600
        assert ids==frame_list(c,split)
    coefficient=yaml_load(ROOT/'configs/b6_selected.yaml')['detector']['box_calibration'][f'cam_{c}']
    a[:,1:5]=correct(a[:,1:5],coefficient)
    return a
def measure(split,tag,thresholds):
    full=[]
    for c in CAMS:
        g,ig=gt(c,frame_list(c,split),'h50')
        for model in ('B6','B7'):
            a=b6_array(c,split) if model=='B6' else get_prediction(split,tag,c)
            for threshold in thresholds[model]:
                q=ap(a[a[:,5]>=threshold],g,ig,op=threshold)
                full.append(dict(split=split,version=model,cam=c,threshold=threshold,precision=q['precision@0.5'],recall=q['recall@0.5'],F1=q['f1@0.5']))
    summary=[]
    for model in ('B6','B7'):
        for threshold in thresholds[model]:
            r=[v for v in full if v['version']==model and v['threshold']==threshold]
            summary.append(dict(split=split,version=model,threshold=threshold,**{k:mean(r,k) for k in ['precision','recall','F1']}))
    return full,summary
def select_on_val():
    finish_guard()
    thresholds={m:[i/100 for i in range(5,66,5)] for m in ('B6','B7')}
    full,summary=measure('val',load(E/'detector.json')['tag'],thresholds)
    write_csv(E/'display_val.csv',summary)
    win={m:max((r for r in summary if r['version']==m),key=lambda q:q['F1'])['threshold'] for m in thresholds}
    dump(E/'display_choice.json',win)
    print('Single-frame display only',win,flush=True)
def score_display():
    lock=check_lock()
    selection={k:[t] for k,t in load(E/'display_choice.json').items()}
    result=[];detail=[]
    for split in ('test','fresh'):
        full,summary=measure(split,lock['tag'],selection)
        result.extend(summary);detail.extend(full)
    write_csv(E/'display_test.csv',result)
    write_csv(E/'display_test_camera.csv',detail)
    print('display',result,flush=True)
if __name__=='__main__':score_display()
