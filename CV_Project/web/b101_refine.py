"""Explicit, read-only review actions on the locally masked B10.1 media."""
from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

LOCK = threading.Lock()
LOG = logging.getLogger("uvicorn.error")


class FrameBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame: int = Field(ge=0, strict=True)
    box: list[int] = Field(min_length=4, max_length=4)


class Motion(FrameBox):
    camera: str = Field(pattern="^[AB]$")
    packet: str = Field(max_length=80)
    steps: int = Field(ge=1, le=60, strict=True)


class View(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[AB]M?[0-9]{3,8}$")
    points: list[FrameBox] = Field(min_length=1, max_length=8)


class Compare(BaseModel):
    model_config = ConfigDict(extra="forbid")
    packet: str = Field(max_length=80)
    query: View
    candidates: list[View] = Field(min_length=1, max_length=256)


def validate(store, run, packet):
    folder = store.resolve_run_dir(run)
    info = json.loads((folder / "run_summary.json").read_bytes())
    if info.get("association_scheme") != "b101" or info.get("sample_id") != packet:
        raise ValueError("任务已变化，请刷新页面。")
    if info["settings"]["privacy"] != "masked":
        raise ValueError("该任务没有保留遮挡后的场景画面。")
    return {c["camera_id"][-1]: c for c in info["cameras"]}


@contextmanager
def reader(store, run, side):
    path = store.resolve_run_file(run, f"phase2_association/global_cam_{side}.mp4")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("没有可用的纠错视频。")
        yield cap
    finally:
        cap.release()


def coords(item, cam, width, height):
    x,y,u,v = item.box
    w,h = cam["width"],cam["height"]
    if not (0 <= x < u <= w and 0 <= y < v <= h and item.frame < cam["processed_frames"]):
        raise ValueError("画框超出当前视频范围。")
    return np.rint(np.array([x,y,u,v]) * [width/w,height/h,width/w,height/h]).astype(int).tolist()


def predict_motion(store, run, cam, job):
    """Bounded forward/backward optical flow. No extrapolation after losing texture."""
    with reader(store,run,job.camera) as cap:
        if job.frame >= cam["processed_frames"]-1:
            return {"frames":[],"reason":"已到最后一帧"}
        cap.set(cv2.CAP_PROP_POS_FRAMES, job.frame)
        ok, image = cap.read()
        if not ok:
            raise ValueError("无法读取起始帧。")
        H,W = image.shape[:2]
        x,y,r,b = coords(job,cam,W,H)
        w,h = r-x,b-y
        if w < 9 or h < 20:
            return {"frames":[],"reason":"框太小，请在更清晰的画面手动补框"}
        prev = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        n = min(job.steps, int(cam["fps"]*2), cam["processed_frames"]-1-job.frame)
        output = []
        reason = "已到预览终点"
        origin = np.array([x,y],dtype=np.float32)
        ref = prev[y+round(.39*h):b,x:r]
        spread = float(ref.std())
        if spread < 3:
            return {"frames":[],"reason":"框内缺少可跟踪的纹理"}
        template = cv2.resize(ref,(24,40)).astype(np.float32)
        flags = dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.03))
        last_motion = None
        for step in range(1,n+1):
            ok, image = cap.read()
            if not ok:
                reason = "画面中断"
                break
            now = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            mask = np.zeros_like(prev)
            mask[y+round(.39*h):y+round(.95*h),x+round(.1*w):x+round(.9*w)] = 255
            pts = cv2.goodFeaturesToTrack(prev,60,.008,3,mask=mask,blockSize=3)
            if pts is None or len(pts)<4:
                reason = "可用跟踪点不足"
                break
            nxt,good,_ = cv2.calcOpticalFlowPyrLK(prev,now,pts,None,**flags)
            back,ret,_ = cv2.calcOpticalFlowPyrLK(now,prev,nxt,None,**flags)
            valid = (good.ravel()==1)&(ret.ravel()==1)&(np.linalg.norm((pts-back).reshape(-1,2),axis=1)<1.6)
            delta = (nxt-pts).reshape(-1,2)[valid]
            if len(delta) < max(4,len(pts)*.38):
                reason = "可能被遮挡"
                break
            move = np.median(delta,axis=0)
            agree = np.linalg.norm(delta-move,axis=1) < max(2.5,w*.11)
            if np.count_nonzero(agree) < max(4,len(delta)*.55) or np.linalg.norm(move)>max(8,.45*h):
                reason = "运动方向不稳定"
                break
            shift = np.median(delta[agree],axis=0)
            if last_motion is not None and np.linalg.norm(last_motion)>3 and (
                np.linalg.norm(shift)<.25*np.linalg.norm(last_motion) or np.dot(shift,last_motion)<0):
                reason = "目标运动发生突变"
                break
            last_motion = shift if last_motion is None else last_motion*.65+shift*.35
            origin += shift
            x,y = np.rint(origin).astype(int).tolist()
            if x<0 or y<0 or x+w>W or y+h>H:
                reason = "接近画面边缘"
                break
            patch = cv2.resize(now[y+round(.39*h):y+h,x:x+w],(24,40)).astype(np.float32)
            corr = float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0])
            if corr<.24 or float(np.mean(np.abs(template-patch))) > max(24,min(42,spread*1.1)):
                reason = "外观变化过大"
                break
            box = np.rint(np.array([x,y,x+w,y+h])*[cam["width"]/W,cam["height"]/H,cam["width"]/W,cam["height"]/H]).astype(int).tolist()
            output.append({"frame":job.frame+step,"box":box})
            prev = now
        return {"frames":output,"reason":reason}


def crops_for(store, run, side, cam, views):
    plan = {}
    for v in views:
        for p in v.points:
            plan.setdefault(p.frame,[]).append((v.name,p))
    crops, keys = [], []
    with reader(store,run,side) as cap:
        cursor = 0
        for f,items in sorted(plan.items()):
            if f>=cam["processed_frames"]:
                raise ValueError("帧号无效。")
            if f-cursor>14:
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                cursor=f
            while cursor<f:
                if not cap.grab():
                    raise ValueError("读取预览视频失败。")
                cursor+=1
            ok, image = cap.read()
            if not ok:
                raise ValueError("读取预览画面失败。")
            cursor+=1
            H,W=image.shape[:2]
            for name,p in items:
                x,y,r,b=coords(p,cam,W,H)
                if b-y<20 or r-x<8:
                    continue
                # A missed detection might have no baked-in mask. Mask its upper part too.
                chip=cv2.resize(image[y:b,x:r],(128,256),interpolation=cv2.INTER_LINEAR)
                chip[:95]=(57,68,68)
                keys.append(name)
                crops.append(chip)
    return keys,crops


def colour(crops):
    parts=[]
    for c in crops:
        hsv=cv2.cvtColor(c,cv2.COLOR_BGR2HSV)
        v=[]
        for a,b in ((96,165),(165,240)):
            hist=cv2.calcHist([hsv[a:b,20:108]],[0,1,2],None,[10,4,6],[0,180,0,256,0,256])
            v.append(np.sqrt(hist.ravel()/max(float(hist.sum()),1)))
        parts.append(np.concatenate(v))
    return np.vstack(parts)


class Refiner:
    def __init__(self,store):
        self.store=store
        self.net=None

    def encode(self,crops):
        root=self.store.project_root
        try:
            if self.net is None:
                cfg=root/"configs/b7_corridor.yaml"
                if not cfg.is_file() or not (root/"weights").is_dir():
                    return "color",colour(crops)
                import yaml
                cfg=yaml.safe_load(cfg.read_text(encoding="utf8"))["reid"]
                path=root/"weights"/cfg["weights"]
                if not path.is_file():
                    return "color",colour(crops)
                import torch
                from src.reid.osnet_extractor import OSNetExtractor
                self.net=OSNetExtractor(weights_path=path,arch=cfg["arch"],input_size=tuple(cfg["input_size"]),
                    batch_size=32,device="cuda:0" if torch.cuda.is_available() else "cpu")
            feats=self.net.extract_crops(crops,flip_tta=False)
            if not np.isfinite(feats).all():
                raise ValueError("nonfinite")
            return "OSNet",feats
        except (OSError,ImportError,RuntimeError,ValueError,KeyError) as exc:
            LOG.warning("Review only: OSNet unavailable (%s). Using clothing colour.",type(exc).__name__)
            return "color",colour(crops)

    def compare(self,run,cams,job):
        query=job.query.name
        side=query[0]
        peer="B" if side=="A" else "A"
        if len({t.name for t in job.candidates})!=len(job.candidates) or any(t.name[0]!=peer for t in job.candidates):
            raise ValueError("仅可比较另一机位的独立候选。")
        if sum(len(t.points) for t in job.candidates)>640:
            raise ValueError("单次候选过多，请缩小范围。")
        qkeys,qcrops=crops_for(self.store,run,side,cams[side],[job.query])
        if not qkeys:
            return dict(count=0,top=[],method="none")
        keys,images=crops_for(self.store,run,peer,cams[peer],job.candidates)
        if not keys:
            return dict(count=len(qkeys),top=[],method="none")
        method,feats=self.encode(qcrops+images)
        feats=feats/np.maximum(1e-8,np.linalg.norm(feats,axis=1,keepdims=True))
        scores=(feats[len(qkeys):]@feats[:len(qkeys)].T).mean(axis=1)
        results={}
        for name,score in zip(keys,scores):
            results.setdefault(name,[]).append(float(score))
        ranked=[dict(id=k,count=len(v),score=round(sum(v)/len(v),5)) for k,v in results.items()]
        ranked.sort(key=lambda t:(-t["score"],t["id"]))
        return dict(method=method,count=len(qkeys),top=ranked[:3])


def attach_review(router,store):
    scorer=Refiner(store)

    def guard(request):
        origin=request.headers.get("origin")
        if (origin and urlsplit(origin).netloc.lower()!=request.headers.get("host","").lower()) or request.headers.get("sec-fetch-site")=="cross-site":
            raise HTTPException(status_code=403,detail="请从本机主站操作。")
        if not LOCK.acquire(blocking=False):
            raise HTTPException(status_code=409,detail="正在处理另一条轨迹，请稍后再试。")

    @router.post("/api/runs/{run_id}/review/motion")
    def motion(run_id:str,job:Motion,request:Request):
        guard(request)
        try:
            cams=validate(store,run_id,job.packet)
            return predict_motion(store,run_id,cams[job.camera],job)
        finally:
            LOCK.release()

    @router.post("/api/runs/{run_id}/review/match")
    def match(run_id:str,job:Compare,request:Request):
        guard(request)
        try:
            cams=validate(store,run_id,job.packet)
            return scorer.compare(run_id,cams,job)
        finally:
            LOCK.release()
