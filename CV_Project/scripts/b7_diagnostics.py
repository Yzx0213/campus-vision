"""Audit error counts, frame-level occupancy and paired detection changes without modifying model choices."""
from b7_common import *
def bootstrap(a):
    # [camera, block, method, TP/FP/FN]. Keep both methods and synchronized cameras together.
    rng=np.random.default_rng(12292026)
    n=50000
    a=np.asarray(a,dtype=np.int64)
    assert a.shape==(4,12,2,3)
    assert np.array_equal(a[:,:,0,0]+a[:,:,0,2],a[:,:,1,0]+a[:,:,1,2])
    totals=[]
    for i in (0,2):
        w=rng.multinomial(12,[1./12]*12,size=n).astype(float)
        totals.append((w@a[i:i+2].transpose(1,0,2,3).reshape(12,-1)).reshape(n,2,2,3))
    def rates(tot):
        t,f,m=np.moveaxis(tot,-1,0)
        return np.stack([t/np.maximum(1,t+f),t/np.maximum(1,t+m),2*t/np.maximum(1,2*t+f+m)],axis=-1)
    rates_c=rates(np.concatenate(totals,axis=1))
    obs=rates(a.sum(axis=1))
    band=[]
    for scene,sl in [('all',slice(None)),('corridor',slice(0,2)),('plaza',slice(2,4))]:
        d=np.mean(rates_c[:,sl,1,:]-rates_c[:,sl,0,:],axis=1)
        centers=np.mean(obs[sl,1,:]-obs[sl,0,:],axis=0)
        bounds=np.percentile(d,[2.5,97.5],axis=0)
        for j,metric in enumerate(['precision','recall','F1']):
            band.append(dict(scene=scene,metric=metric,point=float(centers[j]),lower=float(bounds[0,j]),upper=float(bounds[1,j])))
    return band

def count_tracks(p):
    d=load(p)
    frame_ids=[o['frame_idx'] for t in d['tracklets'] for o in t['observations']]
    return np.bincount(frame_ids,minlength=1200)
def run():
    lock=check_lock()
    coeff=yaml_load(ROOT/'configs/b6_selected.yaml')['detector']['box_calibration']
    det=[];stats=[];allcounts={};ci=[]
    for split in ('test','fresh'):
        data=rows(E/f'{split}_camera.csv')
        paired=[]
        for c in CAMS:
            ids=frame_list(c,split)
            g,ig=gt(c,ids,'h50')
            ground=gt(c,ids)
            y=np.array([len(ground.get(i,[])) for i in range(1200)])
            blocks=np.zeros((12,2,3),dtype='int64')
            for j,version in enumerate(('B6','B7')):
                r=next(x for x in data if x['cam']==f'cam_{c}' and x['version']==version)
                if split=='test' and version=='B6':
                    with np.load(OLD/f'cache/test/m960_{c}.npz') as z:
                        assert z['ids'].tolist()==ids
                        arr=z['boxes'].copy()
                    p=OLD/f'test/B6_cam_{c}.json'
                else:
                    tag='b6' if version=='B6' else lock['tag']
                    arr=get_prediction(split,tag,c)
                    p=E/f'{split}/{version}_cam_{c}.json'
                if version=='B6':arr[:,1:5]=correct(arr[:,1:5],coeff[f'cam_{c}'])
                x=count_tracks(p)
                assert len(x)==1200 and y.sum()==int(r['GT'])
                assert x.sum()==y.sum()-int(r['FN'])+int(r['FP'])
                stats.append(dict(split=split,version=version,cam=c,gt_mean=float(y.mean()),pred_mean=float(x.mean()),mae_per_frame=float(np.abs(x-y).mean()),bias=float((x-y).mean()),switches_per_1000_matches=1000*int(r['IDSW'])/max(1,int(r['GT'])-int(r['FN']))))
                for b in range(12):
                    start=b*100
                    def window(gt):return {i-start:gt.get(i,[]) for i in range(start,start+100)}
                    part=arr[(arr[:,0]>=start)&(arr[:,0]<start+100)&(arr[:,5]>=.05)].copy()
                    part[:,0]-=start
                    d=ap(part,window(g),window(ig))
                    blocks[b,j,:]=[d[k+'@0.5'] for k in ('tp','fp','fn')]
                tp,fp,fn=map(int,blocks[:,j].sum(0))
                assert abs(float(r['recall'])-tp/(tp+fn))<.000051
                assert abs(float(r['precision'])-tp/(tp+fp))<.000051
                det.append(dict(split=split,version=version,cam=c,tp=tp,fp=fp,fn=fn))
            paired.append(blocks)
        allcounts[split]=np.stack(paired).tolist()
        ci.extend([dict(split=split,**r) for r in bootstrap(paired)])
        print('PAIRED',split,[v for v in ci if v['scene']=='all' and v['split']==split],flush=True)
    dump(E/'paired_counts.json',allcounts)
    write_csv(E/'occupancy.csv',stats)
    write_csv(E/'detection_counts.csv',det)
    write_csv(E/'paired_intervals.csv',ci)
if __name__=='__main__':run()
