"""FastAPI application for the campus cross-camera pedestrian tracking & analytics dashboard."""

from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from fastapi import FastAPI, Query, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.data_manager.video_loader import DataSourceError  # noqa: E402
from web.services import (  # noqa: E402
    FrameCache,
    RunConflictError,
    RunStore,
    TaskManager,
    get_system_health,
)

INSTANCE = uuid.uuid4().hex
store = RunStore(PROJECT_ROOT)
frame_cache = FrameCache(store)
task_manager = TaskManager(store, frame_cache)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        task_manager.shutdown(wait=True)
        frame_cache.close_all()


app = FastAPI(
    title="校园跨摄像头行人检测与轨迹分析系统",
    description="YOLOv8 + ByteTrack + OSNet + 时空拓扑约束 + 匿名可视化演示平台",
    version="1.1.12",
    lifespan=lifespan,
)

STATIC_DIR = PROJECT_ROOT / "web" / "static"
TEMPLATE_INDEX = PROJECT_ROOT / "web" / "templates" / "index.html"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
from web.b101 import attach as attach_b101
attach_b101(app,store,task_manager)


class RunTaskRequest(BaseModel):
    cameras_config: str = Field(..., description="configs/ 下的摄像头 YAML 文件名")
    run_name: str = Field(..., description="输出任务目录名（字母/数字/-/_）")
    similarity_threshold: float = Field(0.65, ge=0.0, le=1.0)
    pooling: str = Field("mean", description="mean、confidence_weighted 或 quality_weighted")
    flip_tta: bool = False
    retain_raw_crops: bool = False
    blur_head: bool = True
    save_video: bool = True
    max_frames: int | None = Field(None, gt=0)
    param_preset: str = Field("default", description="参数预设 default、b6_selected 或 b7_selected")


@app.exception_handler(DataSourceError)
async def _handle_data_error(_: Request, exc: DataSourceError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": "数据源异常", "detail": str(exc)})


@app.exception_handler(ValueError)
async def _handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": "参数错误", "detail": str(exc)})


@app.exception_handler(RunConflictError)
async def _handle_conflict_error(_: Request, exc: RunConflictError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": "任务冲突", "detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def _handle_not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": "资源不存在", "detail": str(exc)})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not TEMPLATE_INDEX.is_file():
        return HTMLResponse("<h1>缺少前端模板 index.html</h1>", status_code=500)
    return HTMLResponse(TEMPLATE_INDEX.read_text(encoding="utf-8"))


@app.get("/api/health")
def api_health() -> dict:
    return {**get_system_health(PROJECT_ROOT, task_manager), "edition": "topic5-course-v1", "instance": INSTANCE}


@app.get("/api/configs")
def api_configs(max_frames: int | None = Query(None, gt=0)) -> dict:
    return {"configs": store.list_configs(max_frames), "presets": store.list_param_presets()}


@app.get("/api/presets")
def api_presets() -> dict:
    return {"presets": store.list_param_presets()}


@app.get("/api/runs")
def api_runs() -> dict:
    return {"runs": store.list_runs()}


@app.get("/api/runs/{run_id}")
def api_run_detail(run_id: str) -> dict:
    return store.get_run_detail(run_id)


@app.get("/api/runs/{run_id}/cameras/{camera_id}/frame/{frame_idx}")
def api_camera_frame(
    run_id: str,
    camera_id: str,
    frame_idx: int,
    mode: str = Query("global", pattern="^(global|local)$"),
) -> Response:
    jpeg_bytes = frame_cache.get_frame_jpeg(run_id, camera_id, frame_idx, mode=mode)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/runs/{run_id}/files/{rel_path:path}")
def api_run_file(run_id: str, rel_path: str) -> FileResponse:
    file_path = store.resolve_run_file(run_id, rel_path)
    # Serve only the types used by the dashboard. Appearance embeddings stay local.
    if file_path.suffix.lower() not in {".csv", ".json", ".png", ".jpg", ".jpeg", ".mp4"}:
        raise FileNotFoundError("此类文件未开放下载。")
    if "crops" in file_path.parts and not store.get_run_detail(run_id)["privacy_status"]["retain_raw_crops"]:
        raise FileNotFoundError("本任务未开启裁剪留存。")
    return FileResponse(path=str(file_path), filename=file_path.name,
                        headers={"Cache-Control": "private, no-store"})


@app.get("/api/runs/{run_id}/export-zip")
def api_export_zip(run_id: str) -> StreamingResponse:
    zip_iter = store.build_export_zip_iter(run_id)
    return StreamingResponse(
        zip_iter,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_report_bundle.zip"'},
    )


@app.post("/api/tasks/run")
def api_submit_task(req: RunTaskRequest) -> dict:
    task = task_manager.submit_run(
        cameras_config=req.cameras_config,
        run_name=req.run_name,
        similarity_threshold=req.similarity_threshold,
        pooling=req.pooling,
        flip_tta=req.flip_tta,
        retain_raw_crops=req.retain_raw_crops,
        blur_head=req.blur_head,
        save_video=req.save_video,
        max_frames=req.max_frames,
        param_preset=req.param_preset,
    )
    return {"task": task}


@app.get("/api/tasks")
def api_list_tasks() -> dict:
    return {"tasks": task_manager.list_tasks()}


@app.get("/api/tasks/{job_id}")
def api_get_task(job_id: str) -> dict:
    return {"task": task_manager.get_task(job_id)}


@app.get("/api/course/review")
def api_review(version: str = "final") -> JSONResponse:
    from web.course_metrics import evaluation
    try:
        return JSONResponse(evaluation(version), headers={"Cache-Control": "no-store"})
    except (OSError, LookupError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else "实验或标注文件缺失，请核对同版主包和更新清单。"
        return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/api/course/panels/{case_id}")
def api_review_panel(case_id: str) -> FileResponse:
    from web.course_metrics import get_panel
    return FileResponse(get_panel(case_id), media_type="image/png",
                        headers={"Cache-Control": "private, no-store"})


@app.get("/api/course/baseline")
def api_baseline() -> list:
    from web.course_metrics import baseline
    return baseline()


@app.get("/api/course/b7")
def api_b7() -> JSONResponse:
    from web.b7_metrics import fixed_results
    try:
        result=fixed_results()
    except (OSError, ValueError, TypeError, LookupError, AssertionError):
        result={"available":False,"reason":"B7 成绩或配置校验失败。"}
    return JSONResponse(result,headers={"Cache-Control":"no-store"})


@app.get("/api/course/b6")
def api_b6() -> JSONResponse:
    from web.b6_metrics import fixed_results
    try:
        result = fixed_results()
    except (OSError, LookupError, ValueError):
        result = {"available": False, "rows": [], "reason": "B6 实验记录与冻结参数无法核对。"}
    return JSONResponse(result, headers={"Cache-Control": "no-store"})
