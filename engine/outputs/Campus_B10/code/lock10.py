"""Freeze before running any historical inference. The evaluator is an independent consumer."""
from common10 import *
import platform
from importlib.metadata import version
def freeze():
    dst=OUT/'frozen.json'
    if dst.exists():
        check_lock()
        print('Freeze already exists. No changes.')
        return
    verify_base()
    for x in TEST:
        if any(TEMP.glob('rank_*_'+x+'_*.npz')):raise RuntimeError('unexpected pre-lock test predictions')
    require(WORK/'models/DeepGaitV2-60000.pt',PROTOCOL['model']['gait_sha256'])
    require(WORK/'models/yolo11s-seg.pt',PROTOCOL['model']['seg_sha256'])
    baseline=rows(RESULT/'inputs.csv')
    if len(baseline)!=88:raise RuntimeError('missing inputs')
    for r in baseline:
        tag=r['version'],r['part'],int(r['camera'])
        require(tracks_path(*tag),r['tracks_sha256'])
        require(desc_path(*tag),r['descriptors_sha256'])
    for path in ('masks_dev.csv','features_dev.csv'):
        dev=rows(RESULT/path)
        if len(dev)!=8:raise RuntimeError(path)
        for r in dev:
            if r['code']!=sha(CODE/('sil10.py' if path[0]=='m' else 'features10.py')):raise RuntimeError('different code')
    files=['protocol.json','reference_sha256.json','scales.json','pooled_scales.json','code/pooled10.py','experiment_notes.json','results/projected_box_dev.json',
           'results/inputs.csv','results/dev_scales.csv','results/masks_dev.csv','results/features_dev.csv',
           'results/model_check.json','results/qc_notes.json']
    files += ['code/'+x+'.py' for x in ('common10','windows10','sil10','calibrate10','geometry10','network10','features10','rank10','infer10','lock10')]
    spec=dict(start=stamp(),config=read(OUT/'scales.json'),supplement=read(OUT/'pooled_scales.json'),python=platform.python_version(),
              packages={k:version(k) for k in ['torch','torchvision','ultralytics','numpy','opencv-python','einops','PyYAML']},
              files={k:sha(OUT/k) for k in files})
    dump(dst,spec)
    print('Frozen',len(files),sha(dst),spec['start'])
if __name__=='__main__':freeze()
