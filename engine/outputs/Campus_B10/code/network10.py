"""Use the upstream DeepGaitV2 forward pass without importing its training runner."""
from common10 import *
import zipfile, types, copy, importlib, yaml
import torch
from torch import nn

FILES={
    'opengait/modeling/modules.py':'280368fa6ccb9f13adcef4ac368b3508d87155bd0ee08171f023d83850a94c70',
    'opengait/modeling/models/deepgaitv2.py':'73d8fe4bd909caad26450db3482df160e18d0d36bcaa5a2f3986527987e693bb',
    'configs/deepgaitv2/DeepGaitV2_gait3d.yaml':'0a31e8389e8fc4e8755fdb79b786ca548c66e69afc8935062b53b2a9265cf8f4',
}
def official():
    # Only load the two pinned inference sources, not the dataset loaders or distributed trainer.
    root=WORK/'ref'/'pinned'
    with zipfile.ZipFile(WORK/'ref/OpenGait.zip') as arch:
        for path,digest in FILES.items():
            name='OpenGait-'+PROTOCOL['model']['code_commit']+'/'+path
            data=arch.read(name)
            if hashlib.sha256(data).hexdigest()!=digest:raise RuntimeError(path)
            dst=root/path
            dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.exists():dst.write_bytes(data)
            require(dst,digest)
    helpers=types.ModuleType('utils')
    helpers.clones=lambda layer,n:nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])
    helpers.is_list_or_tuple=lambda x:isinstance(x,(list,tuple))
    base=types.ModuleType('opengait.modeling.base_model')
    base.BaseModel=nn.Module
    prev=sys.modules.get('utils')
    sys.modules['utils']=helpers
    sys.modules['opengait.modeling.base_model']=base
    sys.path.insert(0,str(root))
    try:
        model=importlib.import_module('opengait.modeling.models.deepgaitv2').DeepGaitV2()
    finally:
        if prev is None:sys.modules.pop('utils',None)
        else:sys.modules['utils']=prev
        sys.path.remove(str(root))
    cfg=yaml.safe_load((root/PROTOCOL['model']['config']).read_bytes())
    model.build_network(cfg['model_cfg'])
    p=WORK/'models/DeepGaitV2-60000.pt'
    require(p,PROTOCOL['model']['gait_sha256'])
    checkpoint=torch.load(p,map_location='cpu',weights_only=True)
    if int(checkpoint['iteration'])!=60000:raise ValueError('Unexpected checkpoint')
    loaded=model.load_state_dict(checkpoint['model'],strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:raise RuntimeError(str(loaded))
    print('Strict load passed',len(model.state_dict()),'tensors',sum(t.numel() for t in model.parameters()),'parameters',flush=True)
    return model.eval().requires_grad_(False).to('cuda')
@torch.inference_mode()
def embed(model,a):
    if a.ndim!=4 or a.shape[2:]!=(64,44) or a.dtype!=np.uint8:raise ValueError(a.shape)
    x=torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float32)/255.
    z=model(([x],None,None,None,None))['inference_feat']['embeddings']
    out=z.float().cpu().numpy()
    if out.shape!=(len(a),256,16) or not np.isfinite(out).all():raise ValueError('bad embedding')
    return out
if __name__=='__main__':
    m=official()
    x=np.random.default_rng(101).integers(0,256,(2,30,64,44),dtype=np.uint8)
    a=embed(m,x);b=embed(m,x)
    delta=float(np.max(np.abs(a-b)))
    if delta>1.e-5:raise ValueError('inference not repeatable')
    print('network',a.shape,delta,'GPU',torch.cuda.get_device_name())
    dump(RESULT/'model_check.json',dict(strict=True,tensors=len(m.state_dict()),parameters=sum(t.numel() for t in m.parameters()),
          max_repeat_delta=delta,shape=a.shape,device=torch.cuda.get_device_name(),torch=torch.__version__,at=stamp()))
