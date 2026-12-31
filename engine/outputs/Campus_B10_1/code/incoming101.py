"""Local paired video / numbered image input. Generates no annotations or identities."""
from pathlib import Path
import cv2,numpy as np,math,re,json
from dataclasses import dataclass,field
IMG_EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
def numeric(s):
    return [int(q) if q.isdigit() else q.casefold() for q in re.split(r'(\d+)',s)]
def read(path):
    img=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None:raise ValueError(f'无法解码图片 {path}')
    return img
@dataclass
class Stream:
    path:Path
    fps:float
    width:int
    height:int
    count:int
    refs:list=field(default_factory=list,repr=False)
    paths:list=field(default_factory=list,repr=False)
    source:list=field(default_factory=list,repr=False)
    ids:list=field(default_factory=list,repr=False)
    def resize_plan(self):
        factor=min(1920/self.width,1080/self.height)
        w=round(self.width*factor);h=round(self.height*factor)
        if min(w,h)<1:raise ValueError('画面尺寸无效')
        return w,h,(1920-w)//2,(1080-h)//2
    def transform(self):
        w,h,x,y=self.resize_plan()
        return np.array([[w/self.width,0.,x],[0.,h/self.height,y],[0.,0.,1.]])
    def original_box(self,bbox):
        w,h,x,y=self.resize_plan()
        a=(np.array(bbox).reshape(2,2)-[x,y])*[self.width/w,self.height/h]
        return np.clip(a,[0,0],[self.width,self.height]).round(2).ravel().tolist()
    def load(self,i):
        a=read(self.paths[i])
        if a.shape[:2]!=(self.height,self.width):raise ValueError('视频或图片序列的分辨率发生变化')
        if (self.width,self.height)==(1920,1080):return a
        w,h,x,y=self.resize_plan()
        z=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA if w<self.width else cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(z,y,1080-h-y,x,1920-w-x,cv2.BORDER_CONSTANT,value=(114,114,114))
    def read_time(self,f):
        return self.load(self._index[int(f)])
    def populate(self,source,ids,tmp):
        if len(set(source))!=len(source) or len(set(ids))!=len(ids):raise ValueError('禁止重复帧凑窗口')
        if not source:raise ValueError('没有共同采样时段')
        self.ids=ids;self.source=source;self._index={v:i for i,v in enumerate(ids)}
        if self.refs:
            self.paths=[self.refs[i] for i in source]
            return
        cap=cv2.VideoCapture(str(self.path));tmp=Path(tmp);tmp.mkdir(parents=True,exist_ok=True)
        if not cap.isOpened():raise ValueError('视频无法重新打开')
        try:
            self.paths=[]
            start=source[0]
            if start>0:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,start) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-start)>1:
                    raise ValueError('无法精确定位视频起点，请先裁剪视频')
            pending=set(source)
            for i in range(start,source[-1]+1):
                if not cap.grab():raise ValueError(f'视频提前结束，源帧 {i}')
                if i not in pending:continue
                ok,img=cap.retrieve()
                if not ok or img.shape[:2]!=(self.height,self.width):raise ValueError('视频解码失败或分辨率发生变化')
                out=tmp/f'{i}.jpg'
                ok,buf=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,97])
                if not ok:raise RuntimeError('临时帧写入失败')
                buf.tofile(out);self.paths.append(out)
        finally:cap.release()
        if len(self.paths)!=len(source):raise RuntimeError('解码帧数不符')
    def describe(self):
        n=len(self.source)
        return dict(fps=float(self.fps),width=self.width,height=self.height,source_frames=self.count,analyzed=n,
            start_sec=round(self.source[0]/self.fps,3) if n else None,last_sec=round(self.source[-1]/self.fps,3) if n else None)
def inspect(path,fps=None):
    src=Path(path).expanduser().resolve(strict=True)
    if src.is_dir():
        paths=sorted([x for x in src.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXT],key=lambda x:numeric(x.name))
        if not paths:raise ValueError('图片目录中没有支持的图片')
        h,w=read(paths[0]).shape[:2]
        # Reject non-consecutive numbered sequences instead of hiding skipped frames.
        names=[re.fullmatch(r'(.*?)(\d+)\.[^.]+',x.name) for x in paths]
        if all(names) and len({m.group(1) for m in names})==1 and len(names)>1:
            if np.any(np.diff([int(m.group(2)) for m in names])!=1):
                raise ValueError('图片帧号不连续，请选取一个连续时段')
        obj=Stream(src,10. if fps is None else float(fps),w,h,len(paths),paths)
    else:
        cap=cv2.VideoCapture(str(src))
        if not cap.isOpened():raise ValueError('视频文件无法打开')
        try:
            val=cap.get(cv2.CAP_PROP_FPS) if fps is None else float(fps)
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok,a=cap.read()
            if not ok:raise ValueError('无法解码首帧')
            h,w=a.shape[:2]
        finally:cap.release()
        obj=Stream(src,val,w,h,n)
    if not np.isfinite(obj.fps) or obj.fps<=0 or obj.count<=0 or min(obj.width,obj.height)<24:raise ValueError('请核对画面尺寸、时长和帧率')
    return obj
def plan(streams,seconds=60.,start_a=0.,start_b=0.):
    if not np.isfinite([seconds,start_a,start_b]).all() or min(start_a,start_b)<0 or seconds<=0:raise ValueError('无效时段')
    rate=min([10.]+[q.fps for q in streams])
    n=int(math.ceil(seconds*rate-1.e-9));starts=[start_a,start_b]
    if n>3000:raise ValueError('一次最多 3000 个采样时刻，长视频请分段运行')
    t=np.arange(n,dtype=float)/rate
    ids=np.floor(10.*t+.5).astype(int)
    src=[np.floor((t+s)*r.fps+.5).astype(int) for r,s in zip(streams,starts)]
    valid=np.logical_and.reduce([x<r.count for x,r in zip(src,streams)])
    idx=ids[valid].tolist()
    if len(idx)<2:raise ValueError('两路视频在选定起点后可用时长太短')
    result=[a[valid].tolist() for a in src]
    if any(not np.all(np.diff(x)>0) for x in [idx,*result]):raise ValueError('采样帧重复')
    return rate,idx,result
def calibration(file,stream):
    x=json.loads(Path(file).read_text(encoding='utf-8-sig'))
    q={k:np.asarray(x[k],float) for k in ['K','R','T','dist']}
    for key in ('K','R'):
        if q[key].shape!=(3,3):raise ValueError('K 与 R 应为 3×3 矩阵')
    if q['T'].size!=3 or q['dist'].size not in (4,5,8,12,14) or not all(np.isfinite(a).all() for a in q.values()):
        raise ValueError('标定参数维数错误或包含非数值')
    if min(q['K'][0,0],q['K'][1,1])<=0 or not np.allclose(q['R']@q['R'].T,np.eye(3),atol=1.e-3) or np.linalg.det(q['R'])<.999:
        raise ValueError('相机内参或旋转矩阵异常')
    if 'image_size' in x:
        size=np.asarray(x['image_size'],float)
        if size.shape!=(2,) or not np.isfinite(size).all() or (size<=0).any():raise ValueError('标定分辨率必须为正数')
        sx,sy=np.array([stream.width,stream.height])/size
        if not np.isclose(sx,sy,rtol=1.e-4,atol=1.e-7):raise ValueError('标定与输入的宽高比不同，无法判断是否经过裁切')
        q['K']=np.diag([sx,sy,1.])@q['K']
    q['K']=stream.transform()@q['K'];q['dist']=q['dist'].ravel()
    return {k:v.tolist() for k,v in q.items()}
def prepare_pair(inputs,tmp,seconds,starts,rates,files):
    if bool(files[0])!=bool(files[1]):raise ValueError('请提供两份标定文件，或两份都不提供')
    streams=[inspect(p,r) for p,r in zip(inputs,rates)]
    if streams[0].path==streams[1].path:raise ValueError('请选择两个不同的输入')
    freq,ids,sources=plan(streams,seconds,*starts)
    for i,u in enumerate(streams):u.populate(sources[i],ids,Path(tmp)/str(i))
    calibs=[calibration(p,s) for p,s in zip(files,streams)] if files[0] else None
    return streams,ids,freq,calibs
