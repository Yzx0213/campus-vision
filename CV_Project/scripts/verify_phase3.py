"""End-to-end verification for Phase 3 analytics engine and FastAPI Web dashboard."""

from __future__ import annotations

import io
import shutil
import tempfile
import sys
import time
import zipfile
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

from src.analytics.metrics_analytics import analyze_run  # noqa: E402


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))
    return ok


def main() -> int:
    from fastapi.testclient import TestClient
    from web.app import app, store

    print("=== Phase 3 Analytics & Web System Verification ===")
    cache = PROJECT_ROOT / ".cache" / "tmp"
    cache.mkdir(exist_ok=True, parents=True)
    # A private run store avoids touching any existing result, even web_smoke_test.
    with tempfile.TemporaryDirectory(dir=cache, prefix="verify_web_") as tmp:
        original = store.outputs_dir
        store.outputs_dir = Path(tmp)
        try:
            with TestClient(app) as client:
                return verify(client, store.outputs_dir)
        finally:
            store.outputs_dir = original


def verify(client, workspace: Path) -> int:
    all_ok = True
    tmp_demo_dir = workspace / "phase1_2_demo"
    shutil.copytree(PROJECT_ROOT / "outputs" / "phase1_2_demo", tmp_demo_dir)
    analytics = analyze_run(tmp_demo_dir)
    analytics_dir = tmp_demo_dir / "analytics"
    expected_artifacts = [
        analytics_dir / "analytics_summary.json",
        analytics_dir / "trajectories.json",
        analytics_dir / "region_stats.csv",
        analytics_dir / "occupancy_timeseries.csv",
        analytics_dir / "heatmap_cam_01.png",
        analytics_dir / "heatmap_cam_02.png",
        analytics_dir / "trajectory_map_cam_01.png",
        analytics_dir / "trajectory_map_cam_02.png",
        analytics_dir / "region_flow_chart.png",
        analytics_dir / "topology_flow_map.png",
    ]
    missing = [str(p.name) for p in expected_artifacts if not p.exists() or p.stat().st_size == 0]
    all_ok &= check(
        f"Analytics engine outputs ({len(expected_artifacts)} artifacts in temp copy)",
        len(missing) == 0,
        f"all OK, region_rows={len(analytics['region_stats'])}" if not missing else f"missing={missing}",
    )

    r_home = client.get("/")
    all_ok &= check("GET / returns HTML dashboard", r_home.status_code == 200 and "校园跨摄像头行人检测与轨迹分析系统" in r_home.text)

    r_health = client.get("/api/health")
    h = r_health.json()
    all_ok &= check(
        "GET /api/health",
        r_health.status_code == 200 and h.get("status") == "ok" and h.get("edition") == "topic5-course-v1"
        and "disks" not in h and "project_root" not in h,
        f"gpu={h.get('gpu', {}).get('name')}, cuda={h.get('gpu', {}).get('cuda_version')}",
    )

    r_cfg = client.get("/api/configs")
    cfg_names = [c["filename"] for c in r_cfg.json().get("configs", [])]
    all_ok &= check("GET /api/configs lists demo_cameras.yaml", r_cfg.status_code == 200 and "demo_cameras.yaml" in cfg_names, f"configs={cfg_names}")

    r_runs = client.get("/api/runs")
    run_ids = [r["run_id"] for r in r_runs.json().get("runs", [])]
    all_ok &= check("GET /api/runs lists phase1_2_demo", r_runs.status_code == 200 and "phase1_2_demo" in run_ids, f"runs={run_ids}")

    r_det = client.get("/api/runs/phase1_2_demo")
    d = r_det.json()
    sim_mat = d.get("similarity_matrix", {}).get("matrix", [])
    has_features = (tmp_demo_dir / "phase2_association/tracklet_embeddings.npz").is_file()
    matrix_ok = (len(sim_mat) == 6 and all(len(row) == 6 for row in sim_mat)) if has_features else sim_mat == []
    det_ok = (
        r_det.status_code == 200
        and len(d.get("identities", [])) == 4
        and len(d.get("links", [])) == 2
        and matrix_ok
        and len(d.get("region_stats", [])) >= 2
        and len(d.get("trajectories", {}).get("cam_01", [])) == 3
    )
    all_ok &= check("GET /api/runs/phase1_2_demo payload", det_ok, f"ids={len(d.get('identities', []))}, links={len(d.get('links', []))}, sim={len(sim_mat)}x{len(sim_mat[0]) if sim_mat else 0}")

    # Frame sync endpoints (global & local)
    r_fg = client.get("/api/runs/phase1_2_demo/cameras/cam_01/frame/10?mode=global")
    r_fl = client.get("/api/runs/phase1_2_demo/cameras/cam_01/frame/10?mode=local")
    frames_ok = (
        r_fg.status_code == 200
        and r_fg.headers.get("content-type", "").startswith("image/jpeg")
        and len(r_fg.content) > 5000
        and r_fl.status_code == 200
        and len(r_fl.content) > 5000
    )
    all_ok &= check("Frame-sync JPEG endpoints (global & local)", frames_ok, f"global={len(r_fg.content)}B, local={len(r_fl.content)}B")

    # Static PNG serving
    r_png = client.get("/api/runs/phase1_2_demo/files/analytics/heatmap_cam_01.png")
    all_ok &= check("Static file serving (heatmap PNG)", r_png.status_code == 200 and r_png.content.startswith(b"\x89PNG"), f"size={len(r_png.content)}B")

    # Export ZIP bundle
    r_zip = client.get("/api/runs/phase1_2_demo/export-zip")
    zip_ok = False
    zip_names: list[str] = []
    if r_zip.status_code == 200 and "application/zip" in r_zip.headers.get("content-type", ""):
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            zip_names = zf.namelist()
            zip_ok = (
                any(n.endswith("region_stats.csv") for n in zip_names)
                and any(n.endswith("global_identities.json") for n in zip_names)
                and any(n.endswith("heatmap_cam_01.png") for n in zip_names)
            )
    all_ok &= check("GET /api/runs/phase1_2_demo/export-zip", zip_ok, f"entries={len(zip_names)}, bytes={len(r_zip.content)}")

    # Security & error handling checks
    r_trav = client.get("/api/runs/phase1_2_demo/files/..%2F..%2Fconfigs%2Fbase_config.yaml")
    r_bad_run = client.get("/api/runs/nonexistent_run_999")
    r_bad_frame = client.get("/api/runs/phase1_2_demo/cameras/cam_01/frame/99999?mode=global")
    r_bad_task = client.post(
        "/api/tasks/run",
        json={"cameras_config": "does_not_exist.yaml", "run_name": "bad_run"},
    )
    sec_ok = (
        r_trav.status_code in {400, 403, 404}
        and r_bad_run.status_code == 404
        and r_bad_frame.status_code in {400, 404}
        and r_bad_task.status_code in {400, 404}
    )
    all_ok &= check(
        "Security & error handling (traversal/404/bad frame/bad task)",
        sec_ok,
        f"trav={r_trav.status_code}, run404={r_bad_run.status_code}, frame={r_bad_frame.status_code}, task={r_bad_task.status_code}",
    )

    # Async inference task submission + poll until complete
    smoke_name = "web_smoke_test"
    smoke_dir = workspace / smoke_name

    r_sub = client.post(
        "/api/tasks/run",
        json={
            "cameras_config": "demo_cameras.yaml",
            "run_name": smoke_name,
            "similarity_threshold": 0.65,
            "pooling": "mean",
            "blur_head": True,
            "save_video": True,
            "max_frames": 120,
        },
    )
    task_ok = False
    task_msg = ""
    if r_sub.status_code == 200:
        job_id = r_sub.json()["task"]["job_id"]
        for _ in range(180):
            rt = client.get(f"/api/tasks/{job_id}")
            t = rt.json()["task"]
            if t["status"] in {"completed", "failed"}:
                task_msg = f"status={t['status']}, msg={t.get('message')}"
                if t["status"] == "completed":
                    r_smoke_runs = client.get("/api/runs")
                    r_smoke_frame = client.get(f"/api/runs/{smoke_name}/cameras/cam_01/frame/5?mode=global")
                    smoke_detail = client.get(f"/api/runs/{smoke_name}").json()
                    matrix = smoke_detail["similarity_matrix"]["matrix"]
                    task_msg += f", new matrix size={len(matrix)}"
                    task_ok = (
                        len(matrix) == 6 and all(len(row) == 6 for row in matrix)
                        and all(abs(matrix[i][i] - 1) < 1e-3 for i in range(6))
                        and len(smoke_detail["identities"]) == 4 and len(smoke_detail["links"]) == 2
                        and any(r["run_id"] == smoke_name for r in r_smoke_runs.json().get("runs", []))
                        and r_smoke_frame.status_code == 200
                        and len(r_smoke_frame.content) > 5000
                        and (smoke_dir / "analytics" / "analytics_summary.json").is_file()
                    )
                break
            time.sleep(1.0)
    else:
        task_msg = f"submit failed: {r_sub.status_code} {r_sub.text}"
    all_ok &= check("Async POST /api/tasks/run -> complete -> frame & analytics ready", task_ok, task_msg)

    print("=== SUMMARY:", "ALL PASS" if all_ok else "SOME CHECKS FAILED", "===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
