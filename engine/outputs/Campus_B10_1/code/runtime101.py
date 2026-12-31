"""Offline launcher/checklist for the team copy. Leaves the report and baseline directories untouched."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,argparse,importlib.util
D=Path(__file__).resolve().parents[1]
ROOT=D.parents[1]
W=Path(os.getenv('B101_WORK',ROOT/'work/b101')).resolve()
BASE=Path(os.getenv('B10_BASE',D.parent/'Campus_MTMCT_v1.1.11/CV_Project')).resolve()
TEN=Path(os.getenv('B101_TEN',D.parent/'Campus_B10')).resolve()
LIB=Path(os.getenv('B10_WORK',ROOT/'work/b10/run')).resolve()
DS=Path(os.getenv('B101_DATA','F:/CV_Project/Datasets/SCOUT/scout')).resolve()
def read(f):return json.loads(f.read_bytes())
def digest(f):
    with f.open('rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
def files(spec):
    yield BASE/'weights/MANIFEST.json','76cd448b4bc932dc9972cd966dfd83e7b3713b31360a948a390fba3081d4ea79'
    for k,root in [('code',D),('external',BASE),('b10',TEN)]:
        for f,h in spec[k].items():yield root/f,h
    for f,h in spec['dino']['files'].items():yield W/'dino'/f,h
    policy=D/'design/distance_policy.json'
    if policy.is_file():
        frozen=read(policy)
        yield W/'distance/distance_m.pt',frozen['weights']
        for name in ('detailfront101','geometry101'):
            yield D/f'code/{name}.py',frozen['scripts'][name]
    yield LIB/'models/DeepGaitV2-60000.pt',spec['weights']['gait_sha256']
    yield LIB/'models/yolo11s-seg.pt',spec['weights']['seg_sha256']
    yield LIB/'ref/OpenGait.zip',None
    for f in ('experiments/b9/protocol.json','configs/b7_corridor.yaml','src/reid/osnet_arch.py','scripts/b8_common.py','scripts/b6_select.py','scripts/b7_freeze.py'):
        yield BASE/f,None
def inspect(check_gpu=True):
    if sys.version_info<(3,11):raise SystemExit('请使用 Python 3.12 环境。')
    sys.path[:0]=[str(W/'pylib'),str(LIB/'lib')]
    errors=[];count=0
    for f,h in files(read(D/'design/frozen.json')):
        count+=1
        if not f.is_file():errors.append('缺少文件  '+str(f))
        elif h and digest(f)!=h:errors.append('文件校验失败  '+str(f))
    for mod in ['numpy','cv2','scipy','sklearn','torch','torchvision','ultralytics','transformers','safetensors','einops','motmetrics','yaml','pandas','pydantic','lap']:
        if not importlib.util.find_spec(mod):errors.append('缺少 Python 模块  '+mod)
    if errors:raise SystemExit('\n'.join(errors[:20]+['请在组内运行包根目录查看环境说明。查阅静态结果无需上述环境。']))
    print('程序与模型文件检查通过',count,flush=True)
    if check_gpu:
        import torch
        if not torch.cuda.is_available():raise SystemExit('当前环境无法使用 CUDA。预计算双镜回放和评测页仍可离线查看。')
        print(torch.__version__,torch.cuda.get_device_name(0),flush=True)
def sample(mode):
    media=W/'demo_boot/media';movies=[media/(letter+'.mp4') for letter in ('A','B')]
    if not all(f.is_file() for f in movies):raise SystemExit('该操作需要含授权样片的组内运行包。')
    params=['--mode','auto' if mode=='sample' else mode,'--seconds','36']
    if mode in ('sample','epipolar'):
        for letter,cam in [('a',6),('b',7)]:
            f=media/f'cam_{cam}.json'
            if not f.is_file():f=DS/f'calibrations/cam_{cam}.json'
            if not f.is_file():raise SystemExit('样例缺少标定文件。可改用无标定模式。')
            params+=['--calib-'+letter,str(f)]
    return [*map(str,movies),*params]
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('action',choices=['check','gui','sample','auto','selfmap','epipolar','dry-run'],nargs='?',default='check')
    pa.add_argument('--detector',choices=['standard','adaptive','detail'],default='standard')
    pa.add_argument('--ranking',choices=['fixed','trained'],default='fixed')
    pa.add_argument('--gait',choices=['compare','rerank','off'],default='compare')
    pa.add_argument('--files-only',action='store_true');pa.add_argument('--headless',action='store_true')
    opt=pa.parse_args()
    inspect(not opt.files_only and opt.action!='dry-run')
    if opt.action=='check':return
    if opt.action=='gui':
        program='launch101.py'
        args=['--detector',opt.detector,'--ranking',opt.ranking,'--gait',opt.gait]
    else:
        program='demo101.py'
        args=sample('sample' if opt.action=='dry-run' else opt.action)
        args+=['--detector',opt.detector,'--ranking',opt.ranking,'--gait',opt.gait]
        if opt.action=='dry-run':args+=['--validate-only']
        elif not opt.headless:args+=['--open']
    raise SystemExit(subprocess.call([sys.executable,'-B','-u',str(D/'code'/program),*args],cwd=D))
if __name__=='__main__':main()
