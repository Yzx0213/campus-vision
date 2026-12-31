"""Minimal regression tests for v1.1.8 Plaza A3 replay integration and optional B6 preset."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml
from fastapi.testclient import TestClient

from src.utils.env_setup import configure_f_drive_env

ROOT = configure_f_drive_env()
TMP = ROOT / ".cache" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_a3_replay  # noqa: E402
from web import app as dashboard  # noqa: E402
from web.services import FrameCache, RunStore, TaskManager  # noqa: E402


def _norm_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestA3ReplayArtifactsAndSolver(unittest.TestCase):
    def test_scout_plaza_a3_matches_frozen_22_edges_privacy_and_fresh_videos(self) -> None:
        a0_dir = ROOT / "outputs" / "scout_plaza_replay"
        a3_dir = ROOT / "outputs" / "scout_plaza_a3"
        ref_path = (
            ROOT
            / "experiments"
            / "geo_stage1"
            / "runs"
            / "test"
            / "qa_r2"
            / "a3"
            / "phase2_association"
            / "global_identities.json"
        )
        self.assertTrue(a3_dir.is_dir(), "outputs/scout_plaza_a3 must exist")
        self.assertFalse((a3_dir / "phase2_association" / "crops").exists())

        summary = json.loads((a3_dir / "run_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["geometry_enabled"])
        self.assertEqual(summary["geometry_mode"], "soft_full")
        self.assertEqual(summary["association_scheme"], "a3")
        self.assertTrue(summary["blur_head"])
        self.assertFalse(summary["retain_raw_crops"])
        self.assertTrue(summary["use_real_timestamps"])
        self.assertEqual(summary["total_links"], 22)
        self.assertEqual(summary["total_identities"], 45)
        self.assertEqual(summary["cross_camera_identities"], 22)

        gid_a3 = json.loads((a3_dir / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
        gid_ref = json.loads(ref_path.read_text(encoding="utf-8"))
        edges_a3 = {_norm_pair(l["src_key"], l["dst_key"]) for l in gid_a3["links"]}
        edges_ref = {_norm_pair(l["src_key"], l["dst_key"]) for l in gid_ref["links"]}
        self.assertEqual(len(edges_a3), 22)
        self.assertEqual(edges_a3, edges_ref)
        self.assertEqual(gid_a3["raw_to_stitched"], gid_ref["raw_to_stitched"])
        self.assertEqual(gid_a3["tracklet_to_anon"], gid_ref["tracklet_to_anon"])

        # Analytics consistency with new A3 identities
        ana = json.loads((a3_dir / "analytics" / "analytics_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(ana["kpis"]["total_links"], 22)
        self.assertEqual(ana["kpis"]["total_identities"], 45)
        self.assertEqual(ana["kpis"]["cross_camera_identities"], 22)
        traj = json.loads((a3_dir / "analytics" / "trajectories.json").read_text(encoding="utf-8"))
        for cam_items in traj["trajectories"].values():
            for item in cam_items:
                self.assertEqual(item["anon_id"], gid_a3["tracklet_to_anon"][item["tracklet_key"]])
        for rel in (
            "analytics/heatmap_cam_23.png",
            "analytics/heatmap_cam_24.png",
            "analytics/trajectory_map_cam_23.png",
            "analytics/trajectory_map_cam_24.png",
            "analytics/region_flow_chart.png",
            "analytics/topology_flow_map.png",
            "analytics/region_stats.csv",
            "analytics/occupancy_timeseries.csv",
            "phase2_association/cross_camera_matches.csv",
            "phase2_association/cross_camera_matches.png",
        ):
            self.assertGreater((a3_dir / rel).stat().st_size, 0, rel)

        # Freshly rendered global videos must differ from A0 videos and keep 1200 frames
        for cam in ("cam_23", "cam_24"):
            g_a3 = a3_dir / "phase2_association" / f"global_{cam}.mp4"
            g_a0 = a0_dir / "phase2_association" / f"global_{cam}.mp4"
            l_a3 = a3_dir / "phase1_tracking" / f"tracked_{cam}.mp4"
            self.assertNotEqual(_sha256(g_a3), _sha256(g_a0), f"global_{cam}.mp4 must not reuse A0 video")
            for vp in (g_a3, l_a3):
                cap = cv2.VideoCapture(str(vp))
                try:
                    self.assertTrue(cap.isOpened(), str(vp))
                    self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1200, str(vp))
                finally:
                    cap.release()

    def test_build_a3_replay_recomputes_independently_and_guards_overwrite_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
            out_dir = Path(td) / "a3_repro"
            summary = build_a3_replay.build_a3_replay(
                out_dir=out_dir,
                skip_video=True,
                project_root=ROOT,
            )
            self.assertEqual(summary["total_links"], 22)
            self.assertTrue(summary["a3_frozen_verification"]["exact_22_edges_match"])
            self.assertFalse((out_dir / "phase2_association" / "crops").exists())

            # Existing output dir must raise FileExistsError
            with self.assertRaises(FileExistsError):
                build_a3_replay.build_a3_replay(out_dir=out_dir, skip_video=True, project_root=ROOT)

            # Tampered frozen YAML must abort before solving
            bad_yaml = Path(td) / "frozen_tampered.yaml"
            orig_yaml = ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.yaml"
            bad_yaml.write_text(orig_yaml.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_a3_replay.build_a3_replay(
                    out_dir=Path(td) / "should_not_exist",
                    frozen_yaml=bad_yaml,
                    skip_video=True,
                    project_root=ROOT,
                )
            self.assertFalse((Path(td) / "should_not_exist").exists())


class TestWebA0A3SwitcherAndB6Preset(unittest.TestCase):
    def test_web_exposes_distinct_a0_a3_and_keeps_legacy_demos_working(self) -> None:
        with TestClient(dashboard.app) as client:
            runs = client.get("/api/runs").json()["runs"]
            by_id = {r["run_id"]: r for r in runs}
            self.assertIn("scout_plaza_replay", by_id)
            self.assertIn("scout_plaza_a3", by_id)
            self.assertIn("scout_corridor_replay", by_id)
            self.assertIn("phase1_2_demo", by_id)

            self.assertEqual(by_id["scout_plaza_replay"]["association_scheme"], "a0")
            self.assertEqual(by_id["scout_plaza_replay"]["total_links"], 24)
            self.assertEqual(by_id["scout_plaza_a3"]["association_scheme"], "a3")
            self.assertTrue(by_id["scout_plaza_a3"]["geometry_enabled"])
            self.assertEqual(by_id["scout_plaza_a3"]["total_links"], 22)

            for rid, cam in (
                ("scout_plaza_a3", "cam_23"),
                ("scout_plaza_replay", "cam_23"),
                ("scout_corridor_replay", "cam_12"),
                ("phase1_2_demo", "cam_01"),
            ):
                detail = client.get(f"/api/runs/{rid}")
                self.assertEqual(detail.status_code, 200, rid)
                for mode in ("global", "local"):
                    fr = client.get(f"/api/runs/{rid}/cameras/{cam}/frame/0?mode={mode}")
                    self.assertEqual(fr.status_code, 200, f"{rid}/{cam}/{mode}")
                    self.assertEqual(fr.headers["content-type"], "image/jpeg")

            # Verify UI text explicitly distinguishes A0/A3 and frozen 52-pair review scope
            app_js = (ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
            core_js = (ROOT / "web" / "static" / "core.js").read_text(encoding="utf-8")
            review_js = (ROOT / "web" / "static" / "review.js").read_text(encoding="utf-8")
            self.assertIn("真实广场 · 双机位 · A0 基线", core_js)
            self.assertIn("真实广场 · 双机位 · A3 几何", core_js)
            self.assertIn("switchRun", app_js)
            self.assertIn("52 对人工复核分数仅适用于冻结实验", app_js)
            self.assertIn("52 对人工复核分数仅适用于冻结的 Stage 1 实验候选池", review_js)

    def test_b6_preset_disabled_when_missing_or_invalid_and_enabled_when_present(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
            fake_root = Path(td)
            cfg_dir = fake_root / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            base_cfg = cfg_dir / "base_config.yaml"
            base_cfg.write_text(
                yaml.safe_dump(
                    {
                        "detector": {"conf": 0.05, "iou": 0.5, "imgsz": 640},
                        "tracker": {"track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6},
                        "reid": {"pooling": "quality_weighted", "flip_tta": False},
                        "association": {"similarity_threshold": 0.65},
                        "privacy": {"blur_head": True, "retain_raw_crops": False},
                    }
                ),
                encoding="utf-8",
            )
            cam_dir = fake_root / "frames" / "cam_a"
            cam_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (cam_dir / "image_0.jpg").write_bytes(enc.tobytes())
            (cfg_dir / "sample_cam.yaml").write_text(
                yaml.safe_dump(
                    {
                        "dataset": {"name": "tiny", "fps": 10},
                        "cameras": [{"id": "cam_a", "frames_dir": str(cam_dir), "start_frame": 0, "end_frame": 0}],
                    }
                ),
                encoding="utf-8",
            )

            store = RunStore(fake_root)
            cache = FrameCache(store)
            tm = TaskManager(store, cache)
            self.addCleanup(cache.close_all)
            self.addCleanup(tm.shutdown)

            def _fake_pipeline(**kwargs):
                out = Path(kwargs["out_dir"])
                (out / "phase1_tracking").mkdir(parents=True, exist_ok=True)
                (out / "phase2_association").mkdir(parents=True, exist_ok=True)
                summary = {
                    "dataset": {"name": "tiny"},
                    "base_config": str(kwargs["base_config_path"]),
                    "total_identities": 0,
                    "cross_camera_identities": 0,
                    "total_links": 0,
                    "total_elapsed_sec": 0.01,
                    "cameras": [],
                }
                (out / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                return summary

            with (
                patch.object(dashboard, "store", store),
                patch.object(dashboard, "frame_cache", cache),
                patch.object(dashboard, "task_manager", tm),
                patch("web.services.run_pipeline", side_effect=_fake_pipeline) as mock_pipe,
                TestClient(dashboard.app) as client,
            ):
                # 1) Missing b6_selected.yaml -> disabled and rejected with HTTP 400
                r_cfg = client.get("/api/configs").json()
                presets = {p["id"]: p for p in r_cfg["presets"]}
                self.assertTrue(presets["default"]["available"])
                self.assertFalse(presets["b6_selected"]["available"])
                self.assertIsNone(presets["b6_selected"]["defaults"])

                bad_sub = client.post(
                    "/api/tasks/run",
                    json={"cameras_config": "sample_cam.yaml", "run_name": "try_b6_missing", "param_preset": "b6_selected"},
                )
                self.assertEqual(bad_sub.status_code, 400)
                self.assertEqual(len(tm.list_tasks()), 0)

                # 2) Valid b6_selected.yaml -> excluded from camera configs, enabled as preset, passed to run_pipeline
                b6_cfg = cfg_dir / "b6_selected.yaml"
                b6_cfg.write_text(
                    yaml.safe_dump(
                        {
                            "detector": {"conf": 0.12, "iou": 0.55, "imgsz": 960},
                            "tracker": {"track_high_thresh": 0.45, "track_low_thresh": 0.08, "new_track_thresh": 0.55},
                            "reid": {"pooling": "mean", "flip_tta": True},
                            "association": {"similarity_threshold": 0.70},
                            "privacy": {"blur_head": True, "retain_raw_crops": False},
                        }
                    ),
                    encoding="utf-8",
                )
                r_cfg2 = client.get("/api/configs").json()
                self.assertNotIn("b6_selected.yaml", [c["filename"] for c in r_cfg2["configs"]])
                presets2 = {p["id"]: p for p in r_cfg2["presets"]}
                self.assertTrue(presets2["b6_selected"]["available"])
                self.assertEqual(presets2["b6_selected"]["summary"]["detector.imgsz"], 960)
                self.assertEqual(presets2["b6_selected"]["defaults"]["similarity_threshold"], 0.70)

                ok_sub = client.post(
                    "/api/tasks/run",
                    json={"cameras_config": "sample_cam.yaml", "run_name": "try_b6_ok", "param_preset": "b6_selected"},
                )
                self.assertEqual(ok_sub.status_code, 200)
                job_id = ok_sub.json()["task"]["job_id"]
                tm._executor.submit(lambda: None).result(timeout=5)
                task = tm.get_task(job_id)
                self.assertEqual(task["status"], "completed")
                self.assertEqual(Path(mock_pipe.call_args.kwargs["base_config_path"]).name, "b6_selected.yaml")

                # 3) Corrupted b6_selected.yaml -> safely disabled and rejected
                b6_cfg.write_text("{broken yaml", encoding="utf-8")
                presets3 = {p["id"]: p for p in client.get("/api/presets").json()["presets"]}
                self.assertFalse(presets3["b6_selected"]["available"])
                bad_sub2 = client.post(
                    "/api/tasks/run",
                    json={"cameras_config": "sample_cam.yaml", "run_name": "try_b6_bad", "param_preset": "b6_selected"},
                )
                self.assertEqual(bad_sub2.status_code, 400)


if __name__ == "__main__":
    unittest.main()
