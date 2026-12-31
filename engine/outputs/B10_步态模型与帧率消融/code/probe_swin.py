"""Follow-up 60k SwinGait checkpoint on precisely the same 64x44 input. Separate output location."""
from probe_features import *
import probe_scoring as scoring
import warnings
DEST=EVID/'swin'
def setup():
    spec=read(DEST/'weight.json')
    assert spec['code']['opengait/modeling/models/swingait.py']=='a7448c52c0424fe21db9b65948700bff584f0ab955270c8a61faf45b45397844'
    folder,_=init_code()
    with zipfile.ZipFile(WORK/'ref/OpenGait.zip') as z:
        for f,h in spec['code'].items():
            buf=z.read('OpenGait-'+PROTOCOL['model']['code_commit']+'/'+f)
            assert hashlib.sha256(buf).hexdigest()==h
            p=folder/f;p.parent.mkdir(exist_ok=True,parents=True)
            if not p.exists():p.write_bytes(buf)
            require(p,h)
    cfg=yaml.safe_load((folder/'configs/swingait/swingait3D_B1442C2_Gait3D.yaml').read_bytes())
    prev=sys.modules.get('utils')
    aux=types.ModuleType('utils')
    def unused(*a,**kw):raise RuntimeError('training hooks unavailable')
    aux.get_valid_args=aux.get_attr_from=unused
    sys.modules['utils']=aux
    try:cls=importlib.import_module('opengait.modeling.models.swingait').SwinGait
    finally:
        if prev is None:sys.modules.pop('utils',None)
        else:sys.modules['utils']=prev
    model=cls.__new__(cls);nn.Module.__init__(model)
    model.build_network(cfg['model_cfg'])
    p=SBOX.parent/'models/swin_g3.pt';require(p,spec['sha256'])
    ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert int(ck['iteration'])==60000
    st=model.load_state_dict(ck['model'],strict=True)
    assert not st.missing_keys and not st.unexpected_keys
    print('loaded',len(ck['model']),flush=True)
    model.eval().requires_grad_(False).to('cuda')
    a=np.random.default_rng(901).integers(0,255,(1,30,64,44),dtype=np.uint8)
    y=infer(model,a);err=float(np.max(np.abs(y-infer(model,a))));assert err<1e-5
    dump(DEST/'model_check.json',dict(name='SwinGait3D_B1442_C2',iteration=60000,config_restore_hint=cfg['evaluator_cfg']['restore_hint'],
        locked_shared_input='64x44 silhouettes',repeat_diff=err,embedding=list(y.shape),strict=True,tensors=len(ck['model']),code=sha(Path(__file__))))
    return model
@torch.inference_mode()
def infer(m,a):
    t=torch.as_tensor(a,device='cuda',dtype=torch.float32)/255.
    y=m(([t],None,None,None,None))['inference_feat']['embeddings'].detach().float().cpu().numpy()
    assert y.shape==(len(a),256,15) and np.isfinite(y).all()
    return y
def main():
    validate_release();code='swin_g3';path=SBOX/'study_swin_g3.npz'
    if not path.is_file():
        lock=read(EVID/'input_lock.json')
        for name,h in lock['masks'].items():require(SBOX/name,h)
        model=setup()
        queue=defaultdict(list);entries=[]
        for s in STAGES:
            for c in PAIRS['plaza']:
                for retry,key,frames,it in masks(s,c):
                    idx=len(entries);entries.append((s,c,retry,key))
                    for j,v in enumerate(variants(it,f'{slot("B8",s,c)}/{key}')):queue[len(v)].append((idx,j,v))
        assert len(entries)==157
        vec=np.full((len(entries),len(CONDITIONS),256,15),np.nan,dtype='float32')
        start=time.monotonic()
        for length,task in sorted(queue.items()):
            bs=min(8,180//length)
            for j in range(0,len(task),bs):
                batch=task[j:j+bs];arr=np.stack([x for i,k,x in batch]);result=infer(model,arr)
                for (i,k,_),value in zip(batch,result):vec[i,k]=value
            print('done',length,len(task),round(time.monotonic()-start,2),flush=True)
        assert np.isfinite(vec).all()
        np.savez(path,entries=np.array(entries),features=vec,conditions=np.array(CONDITIONS))
        savecsv(DEST/'feature_checks.csv',[dict(model=code,all_windows=len(entries),variants=len(CONDITIONS),
                   seconds=round(time.monotonic()-start,3),sha256=sha(path))])
        del model;gc.collect();torch.cuda.empty_cache()
    scoring.ORDER=(code,)
    scoring.EVID=DEST
    scoring.run()
if __name__=='__main__':main()
