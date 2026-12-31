"""Train one distance-aware detector using only the pre-registered sequence-2 frames."""
from distance_data101 import *
import argparse,yaml,csv
import numpy as np
from src.evaluation.scout_gt import load_scout_mot_gt,compute_iou_xyxy
Y=BASE/'trainset'
TUNED=BASE/'distance_m.pt'
TRAINED=RESULT/'training.json'
PARAMS=dict(epochs=9,imgsz=1280,freeze=6,optimizer='AdamW',lr0=.00055,lrf=.08,cos_lr=True,weight_decay=.0005,nbs=24,
            warmup_epochs=.75,warmup_bias_lr=.00055,mosaic=0.,close_mosaic=0,mixup=0.,fliplr=.5,scale=.18,
            translate=.06,hsv_h=.012,hsv_s=.40,hsv_v=.32,rect=True,seed=1230,patience=4,max_det=250,amp='bf16')
def make():
    import cv2
    cv2.setNumThreads(1);verify(2)
    info=spec();plan=requested(info)
    rows=[]
    for part in ('train','val'):
        images=Y/'images'/part;labels=Y/'labels'/part
        images.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
        for (s,c),selection in plan.items():
            if s!=2:continue
            ids=sorted(f for f,p in selection.items() if p==part)
            gt=load_scout_mot_gt(DS/f'annotations/mot_format/sequence_2/cam_{c}.txt',source_frame_ids=ids)
            raw=keep=small=0;heights=[];hs=[]
            for i,f in enumerate(ids):
                target=f'{c:02d}_{f:05d}'
                a=image_path(2,c,f)
                image=cv2.imdecode(np.fromfile(a,dtype='uint8'),1)
                if image is None or image.shape!=(1080,1920,3):raise ValueError(a)
                resized=cv2.resize(image,(1280,720),interpolation=cv2.INTER_AREA)
                ok,jpg=cv2.imencode('.jpg',resized,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise ValueError('encode')
                b=images/(target+'.jpg');jpg.tofile(b)
                rects=[];text=[]
                for r in gt.get(i,[]):
                    raw+=1
                    bb=r['bbox_xyxy'];x,y,u,v=bb;w=u-x;h=v-y
                    if h<14 or w<5 or any(compute_iou_xyxy(bb,o)>.90 for o in rects):continue
                    rects.append(bb);heights.append(h);keep+=1;small+=int(h<50.)
                    text.append('0 '+' '.join(f'{z:.8f}' for z in [(u+x)/3840,(v+y)/2160,w/1920,h/1080]))
                label=labels/(target+'.txt');label.write_text('\n'.join(text),encoding='ascii')
                hs.extend([sha(b),sha(label)])
            rows.append(dict(camera=c,scope='added' if c in info['training']['small'] else 'old',
                  split=part,images=len(ids),boxes=keep,raw_boxes=raw,under50=small,median_height=float(np.median(heights)),
                  digest=hashlib.sha256(''.join(hs).encode()).hexdigest()))
            print('PREP',part,c,len(ids),keep,small,flush=True)
        assert len(list(labels.glob('*.txt')))==len(list(images.glob('*.jpg')))==sum(q['images'] for q in rows if q['split']==part)
    conf=Y/'train.yaml'
    conf.write_text(yaml.safe_dump(dict(path=Y.as_posix(),train='images/train',val='images/val',names={0:'person'},nc=1)),encoding='utf-8')
    emit(RESULT/'training_data.csv',rows)
    save(BASE/'ready.json',dict(created=now(),plan=sha(PLAN),source=sha(Path(__file__)),table=sha(RESULT/'training_data.csv'),params=PARAMS))
def train(batch=4,name='far_1'):
    import cv2,torch,logging
    if TRAINED.exists() or TUNED.exists():raise RuntimeError('Weights already preserved')
    if not name.replace('_','').isalnum() or (BASE/'training'/name).exists():raise ValueError('use a new training folder')
    ck=load(BASE/'ready.json');must(PLAN,ck['plan']);must(RESULT/'training_data.csv',ck['table']);must(Path(__file__),ck['source'])
    info=spec()
    os.chdir(BASE)
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',WANDB_MODE='disabled',COMET_MODE='DISABLED',CLEARML_OFFLINE_MODE='1',MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING='false')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    from ultralytics import YOLO,settings,__version__ as version
    settings.update({k:False for k in ('sync','hub','clearml','comet','dvc','mlflow','neptune','raytune','tensorboard','wandb','vscode_msg') if k in settings})
    from ultralytics.utils import LOGGER
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    model=YOLO(str(PRE/'weights/campus_b7m.pt'))
    print('NETWORK',version,torch.__version__,torch.cuda.get_device_name(0),'batch',batch,now(),flush=True)
    beg=time.monotonic();history=[]
    def epoch(t):
        d={k:round(float(v),7) for k,v in t.metrics.items()}
        rec=dict(epoch=int(t.epoch+1),seconds=round(time.monotonic()-beg,2),**d)
        history.append(rec)
        print('VALIDATED',rec,flush=True)
        emit(BASE/(name+'_epochs.csv'),history)
    def monitor(t):
        count[0]+=1
        if count[0]==5 or count[0]%100==0:print('BATCH',count[0],round(time.monotonic()-beg,2),'s',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB',flush=True)
    count=[0];model.add_callback('on_fit_epoch_end',epoch);model.add_callback('on_train_batch_end',monitor)
    model.train(data=str(Y/'train.yaml'),project=str(BASE/'training'),name=name,device=0,batch=batch,workers=0,
                cache=False,deterministic=False,plots=False,val=True,save=True,save_period=-1,verbose=False,pretrained=True,**PARAMS)
    best=model.trainer.best
    if not best.is_file() or best.stat().st_size<2.e7:raise RuntimeError('Missing best checkpoint')
    shutil.copyfile(best,TUNED);must(TUNED,sha(best))
    log=BASE/'training'/name/'results.csv';shutil.copyfile(log,RESULT/'epochs.csv')
    save(TRAINED,dict(started_from=info['original_detector'],sha256=sha(TUNED),size=TUNED.stat().st_size,
           params=PARAMS,batch=batch,device=torch.cuda.get_device_name(0),torch=torch.__version__,ultralytics=version,
           logs=sha(RESULT/'epochs.csv'),train=sha(RESULT/'training_data.csv'),plan=sha(PLAN),code=sha(Path(__file__)),
           elapsed=round(time.monotonic()-beg,2),completed=now(),selection='Best native validation fitness on sequence 2, frozen before out-of-camera testing.'))
    print('COMPLETE TRAINING',sha(TUNED),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','train']);ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--run',default='far_1');opt=ap.parse_args()
    if opt.action=='prepare':make()
    else:train(opt.batch,opt.run)
