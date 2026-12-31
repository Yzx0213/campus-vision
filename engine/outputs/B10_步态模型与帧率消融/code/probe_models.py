"""Use the official OpenGait inference implementation and its own checkpoint for each cell."""
from scope10 import *
from network10 import FILES,embed
import copy,types,zipfile,importlib,yaml,gc,torch
from torch import nn
HASH={**FILES,
'opengait/modeling/models/baseline.py':'a26252f674b3325dab299bda64436fbe08ec39bac3df9132beac0be5c1b624b1',
'opengait/modeling/backbones/resnet.py':'c23bb6a5fd626e6e3b3269d69d7c60f51bfa844248b5ca53e90a47cf59542c26',
'configs/gaitbase/gaitbase_da_gait3d.yaml':'3e40c9ea5deddb8a9c7eec0b6807a46b9caff9662204713fc14d9deb8ec48f40',
'configs/gaitbase/gaitbase_da_grew.yaml':'caf4f7526fd3a8f643ed2d0d70dfa91168c4c0145ed84996d931e30f6e3283f8',
'configs/deepgaitv2/DeepGaitV2_grew.yaml':'b46ec1534f0a087322f4bd15964c2a1327c0580df839c35164a5a665c49c0119'}
REGISTRY=read(EVID/'official_weights.json')
ORDER=('deep_g3','base_g3','base_gr','deep_gr')
def init_code():
    folder=SBOX.parent/'source'
    with zipfile.ZipFile(WORK/'ref/OpenGait.zip') as z:
        for f,h in HASH.items():
            raw=z.read('OpenGait-'+PROTOCOL['model']['code_commit']+'/'+f)
            if hashlib.sha256(raw).hexdigest()!=h:raise ValueError(f)
            dst=folder/f;dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():dst.write_bytes(raw)
            require(dst,h)
    helpers=types.ModuleType('utils')
    helpers.clones=lambda layer,n:nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])
    helpers.is_list_or_tuple=lambda x:isinstance(x,(list,tuple))
    class Adapter(nn.Module):
        def get_backbone(self,cfg):
            config=dict(cfg)
            if config.pop('type')!='ResNet9':raise ValueError('unsupported')
            return res.ResNet9(**config)
    base=types.ModuleType('opengait.modeling.base_model')
    base.BaseModel=Adapter
    prev=sys.modules.get('utils')
    sys.modules['utils']=helpers
    sys.modules['opengait.modeling.base_model']=base
    sys.path.insert(0,str(folder))
    try:
        res=importlib.import_module('opengait.modeling.backbones.resnet')
        gait=importlib.import_module('opengait.modeling.models.baseline').Baseline
        deep=importlib.import_module('opengait.modeling.models.deepgaitv2').DeepGaitV2
    finally:
        if prev is None:sys.modules.pop('utils',None)
        else:sys.modules['utils']=prev
        sys.path.remove(str(folder))
    return folder,{'base':gait,'deep':deep}
def load_model(code,reg):
    folder,constructors=reg
    name,domain=code.split('_')
    spec=REGISTRY[code]
    preset={'base':'gaitbase/gaitbase_da_','deep':'deepgaitv2/DeepGaitV2_'}[name]+{'g3':'gait3d','gr':'grew'}[domain]+'.yaml'
    cfg=yaml.safe_load((folder/'configs'/preset).read_bytes())
    p=WORK/'models/DeepGaitV2-60000.pt' if code=='deep_g3' else SBOX.parent/'models'/(code+'.pt')
    require(p,spec['sha256'])
    assert p.stat().st_size==spec['size']
    m=constructors[name]();m.build_network(cfg['model_cfg'])
    ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert int(ck['iteration'])==int(cfg['evaluator_cfg']['restore_hint'])
    state=m.load_state_dict(ck['model'],strict=True)
    assert not state.unexpected_keys and not state.missing_keys
    stat=dict(method=code,dataset=domain,config=preset,sha256=spec['sha256'],tensors=len(ck['model']),
              iteration=int(ck['iteration']),trainable=0,metric=cfg['evaluator_cfg']['metric'])
    assert stat['metric']=='euc'
    del ck
    m=m.requires_grad_(False).eval().to('cuda')
    print('Loaded strict',code,stat['tensors'],stat['iteration'],flush=True)
    return m,stat
if __name__=='__main__':
    validate_release();reg=init_code();table=[]
    for code in ORDER:
        m,r=load_model(code,reg)
        a=np.random.default_rng(100).integers(0,255,(1,28,64,44),dtype=np.uint8)
        y=embed(m,a);y2=embed(m,a)
        diff=float(np.max(np.abs(y-y2)));assert diff<1.e-5
        r['repeat_diff']=diff;r['dims']='256x16';table.append(r);savecsv(EVID/'load_check.csv',table)
        del m;gc.collect();torch.cuda.empty_cache()
