"""Acceptance tests for M6a Web/FastAPI concurrency, ref-counted FrameCache, staging, and JS sync."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import yaml
from fastapi.testclient import TestClient

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

import web.app as web_app
import web.services as web_services
from web.services import FrameCache, RunConflictError, RunStore, TaskManager


def _create_isolated_run(
    outputs_root: Path,
    run_id: str,
    video_sources: dict[str, Path],
    retain_raw_crops: bool = False,
    frame_timestamps_sec: dict[str, list[float]] | None = None,
) -> Path:
    run_dir = outputs_root / run_id
    p1_dir = run_dir / "phase1_tracking"
    p2_dir = run_dir / "phase2_association"
    an_dir = run_dir / "analytics"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)
    an_dir.mkdir(parents=True, exist_ok=True)

    cams_summary = []
    cams_analytics = {}
    for cid, src_mp4 in video_sources.items():
        shutil.copy2(src_mp4, p2_dir / f"global_{cid}.mp4")
        shutil.copy2(src_mp4, p1_dir / f"tracked_{cid}.mp4")
        ts_list = (frame_timestamps_sec or {}).get(cid) or [round(i * 0.1, 4) for i in range(15)]
        cams_summary.append(
            {
                "camera_id": cid,
                "label": cid,
                "width": 1280,
                "height": 720,
                "fps": 10.0,
                "processed_frames": len(ts_list),
                "frame_timestamps_sec": ts_list,
            }
        )
        cams_analytics[cid] = {
            "camera_id": cid,
            "label": cid,
            "width": 1280,
            "height": 720,
            "fps": 10.0,
            "processed_frames": len(ts_list),
            "frame_timestamps_sec": ts_list,
            "tracklets_count": 1,
            "unique_visitors": 1,
            "peak_occupancy": 1,
            "rois": [],
        }
        (p1_dir / f"tracks_{cid}.json").write_text(
            json.dumps(
                {
                    "stats": {"frame_timestamps_sec": ts_list},
                    "tracklets": [
                        {
                            "tracklet_key": f"{cid}:T1",
                            "camera_id": cid,
                            "local_track_id": 1,
                            "start_frame": 0,
                            "end_frame": 4,
                            "start_time_sec": ts_list[0],
                            "end_time_sec": ts_list[min(4, len(ts_list) - 1)],
                            "duration_sec": 0.4,
                            "observations": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "dataset": {"name": "test_ds"},
                "similarity_threshold": 0.65,
                "blur_head": True,
                "retain_raw_crops": retain_raw_crops,
                "pooling": "quality_weighted",
                "flip_tta": False,
                "cameras": cams_summary,
                "total_tracklets": len(video_sources),
                "total_identities": 1,
                "cross_camera_identities": 1 if len(video_sources) > 1 else 0,
                "total_links": 1 if len(video_sources) > 1 else 0,
                "total_elapsed_sec": 0.5,
            }
        ),
        encoding="utf-8",
    )

    cam_ids = sorted(video_sources.keys())
    links = []
    if len(cam_ids) >= 2:
        links.append(
            {
                "src_key": f"{cam_ids[0]}:T1",
                "dst_key": f"{cam_ids[1]}:T1",
                "src_cam": cam_ids[0],
                "dst_cam": cam_ids[1],
                "src_track_id": 1,
                "dst_track_id": 1,
                "cosine_sim": 0.91,
                "dt_sec": 0.5,
                "overlap": False,
                "direction": f"{cam_ids[0]}->{cam_ids[1]}",
            }
        )

    (p2_dir / "global_identities.json").write_text(
        json.dumps(
            {
                "tracklet_to_anon": {f"{cid}:T1": "Anon-001" for cid in cam_ids},
                "identities": [
                    {
                        "anon_id": "Anon-001",
                        "tracklet_keys": [f"{cid}:T1" for cid in cam_ids],
                        "cameras": cam_ids,
                        "is_cross_camera": len(cam_ids) > 1,
                        "first_seen_sec": 0.0,
                        "last_seen_sec": 1.0,
                    }
                ],
                "links": links,
            }
        ),
        encoding="utf-8",
    )
    (p2_dir / "cross_camera_matches.csv").write_text("anon_id,src_key,dst_key\n", encoding="utf-8")
    (an_dir / "trajectories.json").write_text(json.dumps({"trajectories": {c: [] for c in cam_ids}}), encoding="utf-8")
    (an_dir / "analytics_summary.json").write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "cameras": cams_analytics,
                "kpis": {"total_cameras": len(cam_ids), "total_identities": 1},
                "region_stats": [],
                "occupancy_timeseries": {"frame_indices": [0], "timestamps_sec": [0.0], "cameras": {}},
                "topology_graph": {"nodes": [], "edges": []},
                "charts": {},
                "backgrounds": {},
            }
        ),
        encoding="utf-8",
    )
    return run_dir


class TestFrameCacheConcurrency(unittest.TestCase):
    def test_concurrent_reads_with_lru_capture_eviction(self) -> None:
        v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        v2 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_02.mp4"
        if not v1.is_file() or not v2.is_file():
            self.skipTest("Synthetic demo videos missing")

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            fake_root = Path(tmp_dir)
            (fake_root / "configs").mkdir(parents=True, exist_ok=True)
            (fake_root / "configs" / "base_config.yaml").write_text("data: {}\n", encoding="utf-8")
            store = RunStore(fake_root)
            _create_isolated_run(
                store.outputs_dir,
                "lru_stress_run",
                {"cam_01": v1, "cam_02": v2, "cam_03": v1},
            )

            # max_captures=2 across 4 distinct (cam, mode) streams forces continuous LRU eviction under contention
            cache = FrameCache(store, max_jpeg_items=8, max_captures=2)
            streams = [
                ("cam_01", "global"),
                ("cam_02", "global"),
                ("cam_03", "global"),
                ("cam_01", "local"),
            ]

            def _worker(worker_id: int) -> int:
                reads = 0
                for step in range(20):
                    cam_id, mode = streams[(worker_id + step) % len(streams)]
                    frame_idx = (worker_id * 3 + step) % 15
                    jpeg = cache.get_frame_jpeg("lru_stress_run", cam_id, frame_idx, mode=mode)
                    if not jpeg.startswith(b"\xff\xd8"):
                        raise AssertionError(f"Invalid JPEG header from {cam_id}/{mode}/{frame_idx}")
                    reads += 1
                return reads

            try:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futures = [pool.submit(_worker, wid) for wid in range(8)]
                    counts = [f.result(timeout=30) for f in futures]
                self.assertEqual(sum(counts), 160)
            finally:
                cache.close_all()
                self.assertEqual(len(cache._captures), 0)
                self.assertEqual(len(cache._jpegs), 0)


class TestFastAPILifespanPlaybackAndZip(unittest.TestCase):
    def test_playback_streaming_zip_and_lifespan(self) -> None:
        demo_dir = PROJECT_ROOT / "outputs" / "phase1_2_demo"
        if not (demo_dir / "run_summary.json").is_file():
            self.skipTest("Pre-audit outputs/phase1_2_demo missing")

        # Use fresh store/frame_cache/task_manager bound to real PROJECT_ROOT so module-level singleton is untouched
        local_store = RunStore(PROJECT_ROOT)
        local_cache = FrameCache(local_store)
        local_tm = TaskManager(local_store, local_cache)

        with (
            mock.patch.object(web_app, "store", local_store),
            mock.patch.object(web_app, "frame_cache", local_cache),
            mock.patch.object(web_app, "task_manager", local_tm),
        ):
            with TestClient(web_app.app) as client:
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)

                # Sustained multi-camera frame playback (30+ frames per camera)
                for frame_idx in range(32):
                    for cam_id in ("cam_01", "cam_02"):
                        resp = client.get(f"/api/runs/phase1_2_demo/cameras/{cam_id}/frame/{frame_idx}?mode=global")
                        self.assertEqual(resp.status_code, 200, msg=f"{cam_id} frame {frame_idx}")
                        self.assertEqual(resp.headers["content-type"], "image/jpeg")
                        self.assertTrue(resp.content.startswith(b"\xff\xd8"))

                # Streaming ZIP export check (contains JSON/CSV/PNG, excludes crops/)
                zip_resp = client.get("/api/runs/phase1_2_demo/export-zip")
                self.assertEqual(zip_resp.status_code, 200)
                self.assertIn("application/zip", zip_resp.headers["content-type"])
                with zipfile.ZipFile(io.BytesIO(zip_resp.content), mode="r") as zf:
                    names = zf.namelist()
                    self.assertTrue(any(n.endswith(".json") for n in names))
                    self.assertTrue(any(n.endswith(".csv") for n in names))
                    self.assertTrue(any(n.endswith(".png") for n in names))
                    self.assertFalse(any("/crops/" in n for n in names), msg=f"crops leaked in ZIP: {names}")

            # Verify lifespan shutdown cleaned up executor & frame cache handles
            self.assertTrue(local_tm._shutdown)
            self.assertEqual(len(local_cache._captures), 0)

    def test_run_detail_null_crops_and_frame_timestamps(self) -> None:
        v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        v2 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_02.mp4"
        if not v1.is_file() or not v2.is_file():
            self.skipTest("Synthetic demo videos missing")

        ts1 = [0.0, 0.1, 0.35, 0.45, 0.55]
        ts2 = [0.05, 0.15, 0.25, 0.40, 0.50]
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            fake_root = Path(tmp_dir)
            (fake_root / "configs").mkdir(parents=True, exist_ok=True)
            (fake_root / "configs" / "base_config.yaml").write_text("data: {}\n", encoding="utf-8")
            store = RunStore(fake_root)
            _create_isolated_run(
                store.outputs_dir,
                "null_crop_run",
                {"cam_01": v1, "cam_02": v2},
                retain_raw_crops=False,
                frame_timestamps_sec={"cam_01": ts1, "cam_02": ts2},
            )
            detail = store.get_run_detail("null_crop_run")
            self.assertFalse(detail["privacy_status"]["retain_raw_crops"])
            self.assertEqual(len(detail["links"]), 1)
            self.assertIsNone(detail["links"][0]["src_crop_url"])
            self.assertIsNone(detail["links"][0]["dst_crop_url"])
            self.assertEqual(detail["cameras"]["cam_01"]["frame_timestamps_sec"], ts1)
            self.assertEqual(detail["cameras"]["cam_02"]["frame_timestamps_sec"], ts2)


class TestTaskConflictAndAtomicStaging(unittest.TestCase):
    def _setup_temp_project(self, tmp_root: Path) -> None:
        (tmp_root / "configs").mkdir(parents=True, exist_ok=True)
        (tmp_root / "configs" / "base_config.yaml").write_text(
            (PROJECT_ROOT / "configs" / "base_config.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        demo_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "demo_cameras.yaml").read_text(encoding="utf-8"))
        for cam in demo_cfg["cameras"]:
            if cam.get("video_path"):
                cam["video_path"] = str((PROJECT_ROOT / "data" / "synthetic_demo" / Path(cam["video_path"]).name).resolve())
        (tmp_root / "configs" / "demo_cameras.yaml").write_text(yaml.safe_dump(demo_cfg), encoding="utf-8")

    def test_duplicate_run_409_conflict_and_atomic_staging(self) -> None:
        v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        if not v1.is_file():
            self.skipTest("Synthetic demo video missing")

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tmp_root = Path(tmp_dir)
            self._setup_temp_project(tmp_root)
            local_store = RunStore(tmp_root)
            local_cache = FrameCache(local_store)
            local_tm = TaskManager(local_store, local_cache)

            started_ev = threading.Event()
            release_ev = threading.Event()

            def _fake_run_pipeline(**kwargs):
                out_dir = Path(kwargs["out_dir"])
                started_ev.set()
                release_ev.wait(timeout=10.0)
                _create_isolated_run(out_dir.parent, out_dir.name, {"cam_01": v1})
                return json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))

            with (
                mock.patch.object(web_app, "store", local_store),
                mock.patch.object(web_app, "frame_cache", local_cache),
                mock.patch.object(web_app, "task_manager", local_tm),
                mock.patch.object(web_services, "run_pipeline", side_effect=_fake_run_pipeline),
            ):
                with TestClient(web_app.app) as client:
                    payload = {
                        "cameras_config": "demo_cameras.yaml",
                        "run_name": "conflict_run",
                        "max_frames": 5,
                    }
                    r1 = client.post("/api/tasks/run", json=payload)
                    self.assertEqual(r1.status_code, 200)
                    job_id = r1.json()["task"]["job_id"]
                    self.assertTrue(started_ev.wait(timeout=5.0))

                    # While running: staging dir must NOT appear in list_runs()
                    runs_during = local_store.list_runs()
                    self.assertFalse(any(r["run_id"].startswith(".staging_") for r in runs_during))

                    # Duplicate run_name while active -> HTTP 409 Conflict
                    r_conflict = client.post("/api/tasks/run", json=payload)
                    self.assertEqual(r_conflict.status_code, 409)

                    # Invalid run_name -> HTTP 400
                    r_bad = client.post("/api/tasks/run", json={**payload, "run_name": "../bad"})
                    self.assertEqual(r_bad.status_code, 400)

                    # Allow worker to finish
                    release_ev.set()
                    for _ in range(50):
                        st = client.get(f"/api/tasks/{job_id}").json()["task"]["status"]
                        if st == "completed":
                            break
                        time.sleep(0.05)
                    self.assertEqual(st, "completed")

                    target_dir = local_store.outputs_dir / "conflict_run"
                    self.assertTrue((target_dir / "run_summary.json").is_file())
                    self.assertEqual(list(local_store.outputs_dir.glob(".staging_*")), [])
                    self.assertNotIn(".staging_", (target_dir / "run_summary.json").read_text(encoding="utf-8"))
                    self.assertNotIn(".staging_", (target_dir / "analytics" / "analytics_summary.json").read_text(encoding="utf-8"))

                    # Completed names remain protected, including case-insensitive duplicates.
                    previous = (target_dir / "run_summary.json").read_bytes()
                    for duplicate in ("conflict_run", "CONFLICT_RUN"):
                        self.assertEqual(client.post("/api/tasks/run", json={**payload, "run_name": duplicate}).status_code, 409)
                    self.assertEqual(previous, (target_dir / "run_summary.json").read_bytes())

                    # A failing new job cleans up staging and preserves older results.
                    def _failing_pipeline(**kwargs):
                        Path(kwargs["out_dir"]).mkdir(parents=True, exist_ok=True)
                        (Path(kwargs["out_dir"]) / "partial.txt").write_text("partial", encoding="utf-8")
                        raise RuntimeError("simulated failure")

                    with mock.patch.object(web_services, "run_pipeline", side_effect=_failing_pipeline):
                        r_fail = client.post("/api/tasks/run", json={**payload, "run_name": "failure_run"})
                        self.assertEqual(r_fail.status_code, 200)
                        fail_job = r_fail.json()["task"]["job_id"]
                        for _ in range(50):
                            fst = client.get(f"/api/tasks/{fail_job}").json()["task"]["status"]
                            if fst == "failed":
                                break
                            time.sleep(0.05)
                        self.assertEqual(fst, "failed")
                        self.assertEqual(list(local_store.outputs_dir.glob(".staging_*")), [])
                        self.assertTrue((target_dir / "run_summary.json").is_file())


class TestFrontendAndZeroHardcodedPaths(unittest.TestCase):
    def test_app_js_syntax_and_sync_features(self) -> None:
        js_path = PROJECT_ROOT / "web" / "static" / "app.js"
        js_text = js_path.read_text(encoding="utf-8")

        for required_token in (
            "AbortController",
            "URL.revokeObjectURL",
            "frame_timestamps_sec",
            "renderCropTile",
            "未留存原始裁剪图",
        ):
            self.assertIn(required_token, js_text, msg=f"Missing {required_token} in app.js")

        node_exe = shutil.which("node")
        if node_exe:
            proc = subprocess.run([node_exe, "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"node --check failed: {proc.stderr}")

    def test_zero_hardcoded_f_drive_paths_in_web(self) -> None:
        web_files = [
            PROJECT_ROOT / "web" / "app.py",
            PROJECT_ROOT / "web" / "services.py",
            PROJECT_ROOT / "web" / "static" / "app.js",
            PROJECT_ROOT / "web" / "templates" / "index.html",
        ]
        for wf in web_files:
            if not wf.is_file():
                continue
            text = wf.read_text(encoding="utf-8")
            self.assertNotIn("F:/CV_Project", text, msg=f"Hardcoded path in {wf}")
            self.assertNotIn("F:\\CV_Project", text, msg=f"Hardcoded path in {wf}")
            self.assertNotIn("F:\\\\CV_Project", text, msg=f"Hardcoded path in {wf}")


if __name__ == "__main__":
    unittest.main()
