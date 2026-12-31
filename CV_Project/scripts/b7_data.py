"""Construct SCOUT training frames from authorized local sources. Carry no identity labels."""
from pathlib import Path
import json,os,sys,argparse,time,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.scout_gt import load_scout_mot_gt, compute_iou_xyxy
E=ROOT/'experiments/b7'
CAMS=(12,15,23,24)
def frame_ids(c,part):
    if part=='train':return list(range(20,960,8))+list(range(4480,6720,8))
    if part=='val':return list(range(1200 if c<20 else 3000,2400 if c<20 else 4200,15))
    if part=='test':return list(range(7200 if c<20 else 8400,8400 if c<20 else 9600))
    if part=='fresh':return list(range(10000,11200))
    raise ValueError(part)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,type=Path)
    args=p.parse_args()
    root=args.source
    assert root.is_dir()
    cv2.setNumThreads(1)
    out=ROOT/'.cache/b7_data';out.mkdir(exist_ok=True,parents=True)
    counts=[];split={}
    for c in CAMS:
        ann=root/f'annotations/mot_format/sequence_2/cam_{c}.txt'
        split[str(c)]={k:frame_ids(c,k) for k in ('train','val','test','fresh')}
        all_ids=sum(split[str(c)].values(),[])
        assert len(all_ids)==len(set(all_ids))
        for part in ('train','val'):
            ids=frame_ids(c,part)
            gt=load_scout_mot_gt(ann,source_frame_ids=ids)
            ims=out/'images'/part
            labels=out/'labels'/part
            for d in (ims,labels):d.mkdir(exist_ok=True,parents=True)
            def convert(item):
                i,f=item
                name=f'{c}_{f:05d}'
                tmp=ims/(name+'.jpg')
                if not tmp.is_file():
                    img=cv2.imdecode(np.fromfile(root/f'images/sequence_2/cam_{c}/image_{f}.jpg',dtype='uint8'),1)
                    assert img.shape==(1080,1920,3)
                    img=cv2.resize(img,(1024,576),interpolation=cv2.INTER_AREA)
                    ok,enc=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,94])
                    assert ok
                    enc.tofile(tmp)
                keep=[];lines=[]
                for r in gt.get(i,[]):
                    b=r['bbox_xyxy'];x,y,rgt,bot=b;w=rgt-x;h=bot-y
                    if w<7 or h<22 or any(compute_iou_xyxy(b,prev)>.90 for prev in keep):continue
                    keep.append(b)
                    lines.append('0 '+' '.join(f'{v:.8f}' for v in [(rgt+x)/3840,(y+bot)/2160,w/1920,h/1080]))
                (labels/(name+'.txt')).write_text('\n'.join(lines),encoding='ascii')
                return len(keep)
            with ThreadPoolExecutor(max_workers=3) as pool:cnt=list(pool.map(convert,enumerate(ids)))
            rec=dict(camera=c,part=part,frames=len(ids),boxes=sum(cnt),empty=cnt.count(0))
            print(rec,flush=True);counts.append(rec)
    conf=dict(path=out.as_posix(),train='images/train',val='images/val',names={0:'person'},nc=1)
    (out/'scout.yaml').write_text(yaml.safe_dump(conf),encoding='utf8')
    plan=dict(version=1,data='SCOUT sequence_2',size=[1024,576],counts=counts,ids=split)
    (E/'split.json').write_text(json.dumps(plan,separators=(',',':')),encoding='ascii')
    print('DATA READY',flush=True)
if __name__=='__main__':main()
