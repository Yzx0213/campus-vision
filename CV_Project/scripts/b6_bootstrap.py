"""Paired temporal block sensitivity for detection at IoU .50, confidence .05.
Run with anonymous [4,12,2,3] counts as JSON on stdin. Outputs use fractions.
"""
import json,sys,numpy as np,torch,time

def main(data):
    counts=np.asarray(data,dtype=np.int64)
    assert counts.shape==(4,12,2,3) and (counts>=0).all()
    assert np.array_equal(counts[:,:,0,0]+counts[:,:,0,2],counts[:,:,1,0]+counts[:,:,1,2])
    start=time.monotonic()
    seed=12292026
    n=50000
    rng=np.random.default_rng(seed)
    gpu=torch.cuda.is_available()
    device='cuda:0' if gpu else 'cpu'
    def rates(x):
        t,f,m=x.unbind(-1)
        return torch.stack([t/(t+f).clamp(min=1),t/(t+m).clamp(min=1),2*t/(2*t+f+m).clamp(min=1)],dim=-1)
    resp=dict(n=n,seed=seed,device=torch.cuda.get_device_name(0) if gpu else 'cpu',torch=str(torch.__version__),block_frames=100,method='paired within each camera pair, independent between scenes, mean across cameras, fixed H50 IoU 0.50 confidence 0.05')
    res=[]
    for k in (0,2):
        # Share block draws between cameras in a scene and both pipeline stages.
        w=rng.multinomial(12,[1./12]*12,size=n).astype(np.float32)
        a=counts[k:k+2].transpose(1,0,2,3).reshape(12,12).astype(np.float32)
        q=torch.as_tensor(w,device=device)@torch.as_tensor(a,device=device)
        np.testing.assert_array_equal(q[:150].cpu().numpy(),w[:150]@a)
        res.append(rates(q.reshape(n,2,2,3)))
    r=torch.cat(res,dim=1).cpu().numpy()
    basic=rates(torch.as_tensor(counts.sum(1),dtype=torch.float64)).numpy()
    for title,ix in [('corridor',slice(0,2)),('plaza',slice(2,4)),('all',slice(None))]:
        base=basic[ix].mean(axis=0)
        delta=(r[:,ix,1,:]-r[:,ix,0,:]).mean(axis=1)
        bands=np.percentile(delta,[2.5,97.5],axis=0)
        resp[title]={field:dict(raw=float(base[0,j]),corrected=float(base[1,j]),delta=float(base[1,j]-base[0,j]),lo=float(bands[0,j]),hi=float(bands[1,j])) for j,field in enumerate(['precision','recall','f1'])}
    resp['seconds']=round(time.monotonic()-start,3)
    print(json.dumps(resp,separators=(',',':')))
if __name__=='__main__':main(json.load(sys.stdin))
