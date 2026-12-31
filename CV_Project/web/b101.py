"""B10.1 tasks for the local Campus Vision dashboard. No arbitrary server paths in requests."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from web.availability import media_status, has_asset

LOG=logging.getLogger("uvicorn.error")
MOVIES={".mp4",".avi",".mov",".mkv",".m4v",".webm"}
ARTICLES={
    "gait":"01_步态纠错实验.html",
    "validation":"00_跨镜检索与步态实测.html",
    "transfer":"00_新机位与训练对照.html",
    "detection":"00_远景检测与全流程.html",
    "guide":"复现说明.html", "experiments":"实验记录.html",
    "index":"index.html", "privacy":"隐私与授权.html",
}

class Settings(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    source: Literal["sample","upload"]="sample"
    start_a: float=Field(0,ge=0)
    start_b: float=Field(0,ge=0)
    seconds: float=Field(10,gt=0,le=300)
    mode: Literal["auto","overlap","transit","unspecified","selfmap","epipolar"]="auto"
    ranking: Literal["trained","fixed"]="trained"
    detector: Literal["detail","adaptive","standard"]="detail"
    gait: Literal["compare","rerank","off"]="compare"
    privacy: Literal["masked","tracks"]="masked"
    sample_calibration: bool=False

    def check_pair(self,calibrated):
        if self.mode in {"selfmap","unspecified"} and calibrated:
            raise ValueError("当前模式不使用标定，请移除两份标定。")
        if self.mode=="epipolar" and not calibrated:
            raise ValueError("极线约束需要两路相机标定。")
        if self.ranking=="trained":
            if self.mode in {"unspecified","epipolar"}:
                raise ValueError("仅外观和极线模式请使用固定排序。")
            if self.mode in {"transit","overlap"} and not calibrated:
                raise ValueError("学习权重的重叠或通行模式需要两份标定。无标定可选自动场景或固定排序。")


def layout(root):
    bundled=root.parent/"engine/outputs/Campus_B10_1"
    default=bundled if bundled.is_dir() else root.parents[1]/"Campus_B10_1"
    engine=Path(os.environ.get("CAMPUS_B101_DIR",default)).resolve()
    working=Path(os.environ.get("B101_WORK",engine.parents[1]/"work/b101")).resolve()
    media=working/"demo_boot/media"
    sample=[media/(k+".mp4") for k in "AB"]
    calroot=Path(os.environ.get("B101_DATA",root/"Datasets/SCOUT/scout"))/"calibrations"
    calibs=[next((p for p in [media/n,calroot/n] if p.is_file()),None) for n in ("cam_6.json","cam_7.json")]
    return engine,working,sample,calibs


def runtime_paths(engine,working):
    return {
        "B101_WORK":str(working),
        "B101_TEN":os.environ.get("B101_TEN",str(engine.parent/"Campus_B10")),
        "B10_WORK":os.environ.get("B10_WORK",str(engine.parents[1]/"work/b10/run")),
    }


def runtime_available(root,engine,working):
    paths=runtime_paths(engine,working)
    lib=Path(paths["B10_WORK"])
    required=(engine/"code/demo101.py",engine/"design/frozen.json",engine/"design/metric.json",
              Path(paths["B101_TEN"])/"code/common10.py",working/"dino/model.safetensors",
              working/"distance/distance_m.pt",lib/"models/DeepGaitV2-60000.pt",
              lib/"models/yolo11s-seg.pt",lib/"ref/OpenGait.zip",root/"weights/MANIFEST.json")
    return all(f.is_file() for f in required)


def copy_input(upload,directory,label,calib=False):
    suffix=Path(upload.filename or "").suffix.lower()
    if suffix not in ({".json"} if calib else MOVIES):
        raise ValueError("标定文件应为 JSON。" if calib else "请选择 MP4、MOV、AVI、MKV、M4V 或 WebM 视频文件。")
    file=directory/(label+suffix)
    digest=hashlib.sha256()
    total=0
    with file.open("xb") as dest:
        while chunk:=upload.file.read(1024*1024):
            total+=len(chunk)
            if calib and total>1024*1024:
                raise ValueError("标定文件过大，请检查是否选中了正确的 JSON。")
            digest.update(chunk)
            dest.write(chunk)
    if total==0:
        raise ValueError("选中的输入为空文件。")
    if calib:
        try:
            obj=json.loads(file.read_text(encoding="utf-8-sig"))
            if not isinstance(obj,dict) or not all(k in obj for k in ('K','R','T','dist')):
                raise ValueError
        except (UnicodeError, ValueError):
            raise ValueError("请检查相机标定 JSON，必须包含 K、R、T 和 dist。") from None
    return file,digest.hexdigest()


def prepare(root,config,inputs,calibration,directory):
    engine,working,sample,calibs=layout(root)
    if not runtime_available(root,engine,working):
        raise ValueError("未找到本机 B10.1 运行包。请检查运行目录。")
    if config.source=="sample":
        if any(inputs+calibration):
            raise ValueError("使用内置样片时无需选择上传文件。")
        if not all(p.is_file() for p in sample):
            raise ValueError("授权样片缺失，请选择两路本地视频。")
        if config.sample_calibration and not all(calibs):
            raise ValueError("未找到授权样片对应的两份标定。")
        clips=sample
        pair=calibs if config.sample_calibration else [None,None]
    else:
        if not all(inputs) or config.sample_calibration:
            raise ValueError("请分别选择 A、B 两路视频，不可使用内置样片的标定。")
        if bool(calibration[0])!=bool(calibration[1]):
            raise ValueError("请提交两份标定文件或同时留空。")
        if sum(f.size or 0 for f in inputs) >= shutil.disk_usage(directory).free:
            raise ValueError("本地空间不足，请裁剪后重试。")
        copied=[copy_input(f,directory,label) for f,label in zip(inputs,"AB")]
        if copied[0][1]==copied[1][1]:
            raise ValueError("两路视频内容相同，请选择两个不同的机位。")
        clips=[e[0] for e in copied]
        pair=[copy_input(f,directory,"calib_"+k,True)[0] if f else None for k,f in zip("AB",calibration)]
    config.check_pair(all(pair))
    return dict(settings=config.model_dump(),inputs=list(map(str,clips)),runtime=runtime_paths(engine,working),
                calibration=[str(p) if p else None for p in pair],
                scratch=str(directory),engine=str(engine/"code"))


def detail_for(folder,run_id,summary):
    """Adapt the immutable B10.1 packet to the main player's local-track and timeline APIs."""
    packet=json.loads((folder/"analytics/analytics_summary.json").read_bytes())
    if packet["packet"]!=summary["sample_id"]:
        raise ValueError("该任务的匿名轨迹与运行摘要不一致。")
    meta=packet["meta"]
    hz=meta["sample_rate"]
    frames=meta["frames"]
    clock=[round(i/hz,6) for i in range(frames)]
    cameras={};occupancy={};mapping={};track_info={};playback={};trajectories={};identities=[]
    for i,cam in enumerate(summary["cameras"]):
        key=cam["camera_id"]
        cameras[key]=dict(cam,frame_timestamps_sec=clock,media=media_status(folder,key))
        occupancy[key]=packet["zones"][i]["occupancy"][-1]
        trajectories[key]=[]
    for track in packet["tracks"]:
        name=track["id"];num=int(name[1:]);cid="cam_"+name[0]
        cam=cameras[cid];w=cam["width"];h=cam["height"];key=cid+":T"+str(num)
        points=track["points"]
        if not points:
            continue
        rects=[[round(t*hz),round((x-bw/2)*w),round((y-bh)*h),round((x+bw/2)*w),round(y*h)]
               for t,x,y,bw,bh,flag in points]
        mapping[key]=name
        playback[key]=dict(stitched_key=key,boxes=rects)
        track_info[key]=dict(camera_id=cid,local_track_id=num,start_frame=rects[0][0],
                             end_frame=rects[-1][0],start_time_sec=points[0][0],end_time_sec=points[-1][0],
                             duration_sec=round(sum(not p[-1] for p in points)/hz,3))
        identities.append(dict(anon_id=name,cameras=[cid],tracklet_keys=[key]))
        trajectories[cid].append(dict(anon_id=name,tracklet_key=key,color="#188e7c" if name[0]=='A' else "#c48539"))
    catalog=dict(tables=[],json=[],videos=[])
    for kind,title,relative in [
        ("tables","双向检索与步态对照","b101/candidates.csv"),
        ("tables","轨迹、源帧与实测标记","b101/trajectories.csv"),
        ("tables","九宫格人数与停留时长","b101/regions.csv"),
        ("tables","逐帧人数与源帧对照","b101/occupancy.csv"),
        ("json","步态质量、输入与耗时","b101/summary.json"),
        ("json","匿名轨迹与候选数据","analytics/analytics_summary.json"),
        ("json","任务设置","run_summary.json"),
        ("videos","机位 A 带框回放","phase1_tracking/tracked_cam_A.mp4"),
        ("videos","机位 B 带框回放","phase1_tracking/tracked_cam_B.mp4")
    ]:
        if has_asset(folder,relative):
            catalog[kind].append(dict(label=title,rel_path=relative,
                url=f"/api/runs/{run_id}/files/{relative}",size_kb=round((folder/relative).stat().st_size/1024,1)))
    # Keep candidate recommendations out of the legacy identity graph until a human reviews them.
    return dict(run_id=run_id,summary=summary,b101=packet,cameras=cameras,identities=identities,
        review_media=all(c['media']['global'] for c in cameras.values()) and summary["settings"]["privacy"]=="masked",
        review_scores=has_asset(folder,"phase2_association/segment_scores.json"),
        links=[],tracklet_to_anon=mapping,tracklet_info=track_info,replay_tracks=playback,tracklet_crops={},
        similarity_matrix={"tracklet_keys":[],"matrix":[]},region_stats=[],trajectories=trajectories,
        occupancy_timeseries={"cameras":occupancy},topology_graph={"nodes":[],"edges":[]},chart_urls={},
        kpis=dict(total_cameras=2,total_tracklets=len(mapping),total_frames_all_cams=2*frames,
                  paired_candidates=meta["paired_candidates"],total_elapsed_sec=summary["total_elapsed_sec"]),
        downloads=catalog,export_zip_url=f"/api/runs/{run_id}/export-zip",
        privacy_status=dict(anonymous_id_only=True,blur_head=True,retain_raw_crops=False,
                            retain_raw_biometrics=False,storage_root=f"outputs/{run_id}"))


def attach(app,store,manager):
    from .services import validate_run_id, get_system_health
    root=store.project_root
    router=APIRouter()
    from .b101_refine import attach_review
    attach_review(router,store)
    @router.get("/api/b101/status")
    def status():
        engine,working,sample,cal=layout(root)
        gpu=get_system_health(root,manager)["gpu"]["cuda_available"]
        return dict(sample=all(p.is_file() for p in sample),calibrated=all(cal),
                    ready=runtime_available(root,engine,working) and gpu,cuda=gpu,
                    version="B10.1",max_seconds=300)
    @router.post("/api/tasks/b101")
    def submit(request:Request,run_name:str=Form(...),settings:str=Form(...),
               a:UploadFile|None=File(None),b:UploadFile|None=File(None),
               calib_a:UploadFile|None=File(None),calib_b:UploadFile|None=File(None)):
        origin=request.headers.get("origin")
        if (origin and urlsplit(origin).netloc.lower()!=request.headers.get("host","").lower()) or request.headers.get("sec-fetch-site")=="cross-site":
            raise HTTPException(status_code=403,detail="请从本机主站提交任务。")
        clean=validate_run_id(run_name.strip())
        try:
            opts=Settings.model_validate_json(settings)
        except ValidationError:
            raise ValueError("请检查分析时长、起点和模型设置。时长应大于 0 且不超过 300 秒。") from None
        if (store.outputs_dir/clean).exists():
            from .services import RunConflictError
            raise RunConflictError("已有同名任务，请使用新名称。")
        if not get_system_health(root,manager)["gpu"]["cuda_available"]:
            raise HTTPException(status_code=503,detail="新视频分析需要 NVIDIA CUDA，已保存任务仍可回放。")
        base=root/".cache"/"pair_inputs"
        base.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(prefix="pair_",dir=base)
        try:
            job=prepare(root,opts,[a,b],[calib_a,calib_b],Path(temp.name))
            return {"task":manager.submit_b101(clean,job,temp)}
        except Exception:
            temp.cleanup()
            raise

    @router.get("/b101/reference/{path:path}")
    def reference(path:str):
        # Only publish the release's numeric, static teaching material, never raw captures or project internals.
        engine=layout(root)[0]
        path=ARTICLES.get(path,path)
        if any(c in path for c in ("\\",":","\x00")) or ".." in Path(path).parts or Path(path).is_absolute():
            raise FileNotFoundError("未找到该教学材料")
        p=(engine/path).resolve()
        allowed=(p.parent==engine and p.suffix.lower() in {".html",".md",".pdf",".docx",".pptx",".srt",".mp4"}
                 or p.is_relative_to(engine/"demo") and p.suffix.lower() in {".html",".csv",".json"}
                 or any(p.is_relative_to(engine/k) for k in ("results","design")) and p.suffix.lower() in {".csv",".json"})
        if not allowed or not p.is_file():
            raise FileNotFoundError("未找到该教学材料")
        return FileResponse(p,headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})
    app.include_router(router)


def execute(manager,job_id,clean,job,temp):
    """Use the existing single GPU queue and atomically publish a complete result, never an upload."""
    root=manager.store.project_root
    start=time.monotonic()
    def update(**values):
        with manager._lock:
            manager._tasks[job_id].update(values)
    def now():
        return datetime.now().isoformat(timespec="seconds")
    update(started_at=now(),status="running",message="正在启动 B10.1 本机推理")
    issue="请检查视频格式、时间范围与本机推理环境。"
    try:
        with temp, tempfile.TemporaryDirectory(prefix=".pair_",dir=manager.store.outputs_dir) as tmp:
            stage=Path(tmp)/"result"
            job["output"]=str(stage)
            spec=Path(temp.name)/"job.json"
            spec.write_text(json.dumps(job,ensure_ascii=False),encoding="utf8")
            env=dict(os.environ,PROJECT_ROOT=str(root),CAMPUS_MTMCT_ROOT=str(root),
                     PYTHONUTF8="1",PYTHONIOENCODING="utf-8",HF_HUB_OFFLINE="1",
                     TRANSFORMERS_OFFLINE="1",B10_BASE=str(root),**job["runtime"])
            command=[sys.executable,"-B","-u",str(root/"scripts/run_b101_web.py"),str(spec)]
            with subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  encoding="utf-8",errors="replace",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                for raw in proc.stdout:
                    text=raw.strip()
                    if text.startswith("PROGRESS "):
                        update(message=text[9:])
                    elif text.startswith("ISSUE "):
                        issue=text[6:]
                    else:
                        LOG.info("B10.1 %s: %s",job_id,text[:260])
                if proc.wait():
                    raise RuntimeError(issue)
            report=stage/"run_summary.json"
            data=json.loads(report.read_bytes())
            data['total_elapsed_sec']=round(time.monotonic()-start,2)
            report.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
            if not all(media_status(stage,c['camera_id'])['local'] for c in data['cameras']):
                raise RuntimeError("回放文件缺失")
            manager._publish(clean,stage,manager.store.outputs_dir/clean)
            manager.store.invalidate_run_cache(clean)
            manager.frame_cache.invalidate_run(clean)
        update(status="completed",finished_at=now(),message=(
             f"完成 · {data['total_tracklets']} 条轨迹 · {data['paired_candidates']} 对优先复核 · {data['total_elapsed_sec']} 秒"),
             summary={k:data[k] for k in ["total_tracklets","paired_candidates","queries","total_elapsed_sec"]})
    except Exception as exc:
        LOG.exception("B10.1 job %s failed",job_id)
        if type(exc).__name__=="RunConflictError":
            issue="已存在同名结果，本次未覆盖。"
        update(status="failed",finished_at=now(),message="分析未完成 · "+issue,error=issue)
