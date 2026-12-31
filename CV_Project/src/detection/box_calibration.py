"""Validation-only box regression, applied *before* tracking. No annotation I/O at inference."""
from __future__ import annotations
import numpy as np
from src.data_manager.schemas import Detection

def features(b,w,h):
    a=np.asarray(b,dtype=np.float64).reshape(-1,4)
    wh=np.maximum(a[:,2:]-a[:,:2],1)
    ctr=(a[:,:2]+a[:,2:])*.5
    x,y=(2*ctr/[w,h]-1).T
    ratio=np.log(np.clip(wh[:,0]/wh[:,1],.2,1.15)/.45)
    size=np.clip(np.log(wh[:,1]/(.2*h)),-1.7,1.4)
    return np.stack([np.ones(len(x)),x,y,ratio,size],axis=1),wh,ctr

def fit_boxes(pred,gt,w=1920,h=1080):
    # Regularized robust regression of normalized center offsets and log-scales.
    X,wh,ctr=features(pred,w,h)
    _,twh,tctr=features(gt,w,h)
    if len(X)<32:raise ValueError('too few matched pairs')
    Y=np.column_stack(((tctr-ctr)/wh,np.log(twh/wh)))
    Y=np.clip(Y,[-.6,-.35,-.30,-.2],[.6,.35,.85,.5])
    coefs=[]
    for y in Y.T:
        wt=np.ones(len(X))
        for _ in range(10):
            A=X.T*wt
            co=np.linalg.solve(A@X+np.diag([.01,1.,1.,2.,2.]),A@y)
            err=np.abs(X@co-y)
            wt=np.minimum(1.,max(.035,np.median(err)*1.6)/(err+1e-9))
        coefs.append(co)
    return np.asarray(coefs).T.round(9).tolist()

def correct(boxes, coeff, width=1920, height=1080):
    coeff=np.asarray(coeff,dtype=np.float64)
    if coeff.shape!=(5,4) or not np.isfinite(coeff).all():
        raise ValueError('Invalid box calibration')
    if not len(boxes):return np.empty((0,4))
    boxes=np.asarray(boxes,dtype=np.float64)
    if boxes.ndim!=2 or boxes.shape[1]!=4 or not np.isfinite(boxes).all() or min(width,height)<1:
        raise ValueError('Invalid input boxes or image size')
    X,wh,ctr=features(boxes,width,height)
    d=X@np.asarray(coeff)
    center=ctr+np.clip(d[:,:2],[-.32,-.12],[.32,.12])*wh
    half=.5*wh*np.exp(np.clip(d[:,2:],[0.,-.03],[.78,.32]))
    lo=np.clip(center-half,[0.,0.],[width-1.,height-1.])
    hi=np.minimum(np.maximum(center+half,lo+1.),[width,height])
    return np.column_stack((lo,hi))

class CalibratedDetector:
    """Apply the same fitted transform to all inference entry points."""
    def __init__(self,detector,coeff):
        self.detector=detector
        self.coeff=np.array(coeff,dtype=np.float64,copy=True)
        if self.coeff.shape!=(5,4) or not np.isfinite(self.coeff).all():
            raise ValueError('Invalid box calibration')
    def __getattr__(self,k):
        return getattr(self.detector,k)
    @staticmethod
    def _check_frame(frame):
        if frame.shape[:2]!=(1080,1920):
            raise ValueError('SCOUT B6 仅适配 1920×1080 原视频。')
    def _convert(self,detections):
        if not detections:return []
        xy=correct([d.bbox_xyxy for d in detections],self.coeff)
        return [Detection(tuple(bb.tolist()),d.conf,d.cls_id) for bb,d in zip(xy,detections)]
    def detect_frame(self,frame_bgr,conf=None):
        self._check_frame(frame_bgr)
        return self._convert(self.detector.detect_frame(frame_bgr,conf=conf))
    def detect(self,frame_bgr,conf=None):
        return self.detect_frame(frame_bgr,conf=conf)
    def detect_batch(self,frames_bgr,conf=None):
        frames=frames_bgr
        for frame in frames:self._check_frame(frame)
        if not frames:return []
        groups=self.detector.detect_batch(frames,conf=conf)
        if len(groups)!=len(frames):raise RuntimeError('Incomplete batch from detector')
        return [self._convert(ds) for ds in groups]

def for_scout_camera(detector,coefficients,spec,metadata):
    """Only apply the calibration to the model, stream and geometry on which it was fitted."""
    from pathlib import Path
    if not isinstance(coefficients,dict):
        raise ValueError('Expected a camera coefficient mapping')
    coeff=coefficients.get(spec.camera_id)
    if (coeff is None or metadata.get("sequence")!='sequence_2' or not metadata.get("root")
            or Path(metadata["root"]).name.lower()!='scout'):
        return detector
    expected=Path(metadata["root"])/'images'/'sequence_2'/spec.camera_id
    if expected.resolve()!=Path(spec.source_path).resolve():
        return detector
    if (tuple(metadata.get('resolution') or ())!=(1920,1080) or detector.imgsz!=960
         or Path(detector.weights_path).name!='yolov8m.pt' or detector.second_size):
        raise ValueError('SCOUT B6 框校准需要 1920×1080 原视频和单尺度 YOLOv8m 960。')
    return CalibratedDetector(detector,coeff)

def scoped_detectors(detector,coefficients,specs,metadata,geometry=False):
    """Never mix calibrated and uncalibrated views or apply old foot-point geometry."""
    if not coefficients:return {},''
    matched={s.camera_id:for_scout_camera(detector,coefficients,s,metadata) for s in specs}
    if not matched or any(v is detector for v in matched.values()):
        return {},'含有未经拟合的机位或数据源，整组沿用原检测框，仅使用检测与跟踪参数。'
    if geometry:
        raise ValueError('B6 框校准会移动脚点。请使用原始框运行固定 A3 几何实验。')
    return matched,''
