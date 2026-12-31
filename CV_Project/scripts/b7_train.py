"""Fine-tune a one-class YOLOv8 on disjoint windows. Production metrics use the project evaluator."""
import argparse,json,os,time
from pathlib import Path
import yaml, sys
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['s','m','l'],default='s')
    p.add_argument('--size',type=int,default=768)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--freeze',type=int,default=6)
    p.add_argument('--precision',default='bf16',choices=['bf16','fp32'])
    p.add_argument('--run',required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]; os.chdir(root)
    if not a.run.replace('_','').isalnum():raise ValueError(a.run)
    for k,n in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','mpl'),('TORCH_HOME','torch'),('TMP','tmp'),('TEMP','tmp')]:
        d=root/'.cache'/n;d.mkdir(exist_ok=True,parents=True);os.environ[k]=str(d)
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',WANDB_MODE='disabled',COMET_MODE='DISABLED',CLEARML_OFFLINE_MODE='1',MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING='false')
    import cv2,torch
    torch.set_num_threads(2);cv2.setNumThreads(1)
    from ultralytics import YOLO,settings
    from ultralytics import __version__ as version
    settings.update({k:False for k in ('sync','hub','clearml','comet','dvc','mlflow','neptune','raytune','tensorboard','wandb','vscode_msg') if k in settings})
    print('env',version,torch.__version__,torch.cuda.get_device_name(0),flush=True)
    dataset=root/'.cache/b7_data';conf=dataset/'scout.yaml'
    assert len(list((dataset/'images/train').glob('*.jpg')))==1592 and len(list((dataset/'images/val').glob('*.jpg')))==320
    if not conf.exists():conf.write_text(yaml.safe_dump(dict(path=dataset.as_posix(),train='images/train',val='images/val',names={0:'person'},nc=1)),encoding='utf8')
    project=root/'.cache/b7_training'
    if (project/a.run).exists():raise FileExistsError(a.run)
    model=YOLO(str(root/f'weights/yolov8{a.model}.pt'))
    def epoch(t):
        print('EPOCH',t.epoch+1,'metrics',t.metrics,'at',time.strftime('%H:%M:%S'),flush=True)
    model.add_callback('on_fit_epoch_end',epoch)
    model.train(data=str(conf),project=str(project),name=a.run,epochs=a.epochs,imgsz=a.size,device=0,batch=a.batch,workers=0,
                cache=False,rect=True,amp=a.precision,optimizer='AdamW',lr0=.001,lrf=.055,cos_lr=True,
                weight_decay=.0005,nbs=24,warmup_epochs=1.0,warmup_bias_lr=.001,freeze=a.freeze,close_mosaic=0,
                mosaic=0.0,mixup=0.0,fliplr=.50,scale=.15,translate=.065,hsv_h=.012,hsv_s=.45,hsv_v=.32,
                deterministic=False,seed=1229,plots=False,val=True,save=True,save_period=-1,patience=6,
                max_det=200,verbose=False,pretrained=True)
    print('TRAINING_DONE',model.trainer.best,flush=True)
if __name__=='__main__':run()
