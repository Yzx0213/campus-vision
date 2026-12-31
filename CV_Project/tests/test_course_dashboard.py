"""Course edition regressions. Uses only the 00 package and the two reviewer CSVs."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml
from fastapi.testclient import TestClient

from src.data_manager.video_loader import load_cameras_config
from src.pipeline import runtime_device
from src.utils.env_setup import configure_f_drive_env
from web import app as dashboard
from web import course_metrics as review
from web.availability import source_status
from web.services import FrameCache, RunConflictError, RunStore, TaskManager, validate_run_id

ROOT = configure_f_drive_env()
TMP = ROOT / ".cache" / "tmp"


class AssessmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = review.evaluation("first")
        cls.final = review.evaluation("final")

    def test_final_confirmations_match_question_order(self):
        self.assertEqual(self.first["same"], 24)
        self.assertEqual(self.final["same"], 25)
        self.assertEqual(self.final["different"], 27)
        diffs = [b["num"] for a, b in zip(self.first["cases"], self.final["cases"]) if a["same"] != b["same"]]
        self.assertEqual(diffs, [35])
        self.assertEqual(self.final["cases"][34]["id"], "CASE_026")
        self.assertEqual({c["num"]: c["same"] for c in self.final["cases"] if c["reviewed"]},
                         {10: True, 13: False, 32: True, 35: True, 41: False, 47: False})

    def test_six_methods_agree_with_official_scorer(self):
        self.assertEqual([r["method"] for r in self.final["scores"]], list(review.METHODS))
        self.assertEqual([(r["tp"], r["fp"], r["fn"], r["tn"]) for r in self.final["scores"]],
                         [(17, 7, 8, 20), (16, 7, 9, 20)] + [(17, 5, 8, 22)] * 4)
        self.assertEqual(self.first["scores"][-1]["tp"], 16)
        self.assertAlmostEqual(self.final["scores"][-1]["f"], 34/47)
        self.assertFalse(self.final["uses_test_data"])
        self.assertEqual(self.final["selected_union"], 31)
        self.assertEqual((self.final["max_pairs"], self.final["max_after_gate"]), (18, 17))

    def test_errors_have_an_auditable_cause(self):
        missed = {c["num"]: c["methods"]["a3"]["outcome"] for c in self.final["cases"]
                  if c["same"] and not c["methods"]["a3"]["selected"]}
        self.assertEqual({n for n, why in missed.items() if why == "below_sim_threshold"}, {1, 32})
        self.assertEqual({n for n, why in missed.items() if why == "lost_competition"}, {2, 6, 10, 38, 42, 50})
        self.assertEqual({c["num"] for c in self.final["cases"] if not c["same"] and c["methods"]["a3"]["selected"]},
                         {13, 20, 28, 36, 41})
        self.assertEqual({c["num"] for c in self.final["cases"]
                          if c["methods"]["a2"]["selected"] != c["methods"]["a3"]["selected"]}, {46, 50})

    def test_evaluation_rejects_bad_version_or_modified_file(self):
        with self.assertRaises(ValueError):
            review.evaluation("../")
        with patch.dict(review.SHEETS, {"final": (review.SHEETS["final"][0], "0" * 64)}):
            with self.assertRaisesRegex(ValueError, "人工表"):
                review.evaluation("final")

    def test_panel_allowlist_and_results_separation(self):
        self.assertEqual(len(review.panel_index()), 52)
        self.assertTrue(all(p.is_file() for p in review.panel_index().values()))
        self.assertNotIn("PRIVATE_KEY", json.dumps(self.final))
        self.assertNotIn("cam23_key", json.dumps(self.final))
        client = TestClient(dashboard.app)
        self.assertEqual(client.get("/api/course/panels/CASE_004").headers["content-type"], "image/png")
        self.assertEqual(client.get("/api/course/panels/UNKNOWN").status_code, 404)
        self.assertEqual(client.get("/api/course/review?version=bad").status_code, 422)
        self.assertNotIn("cases", client.get("/api/course/baseline").text)
        self.assertEqual(client.get("/api/course/review").json()["same"], 25)
        client.close()

    def test_reported_tracking_metrics_use_single_view_protocol(self):
        rows = {r["scenario"]: r for r in review.baseline()}
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows["plaza"]["idf1"], 0.2846)
        self.assertEqual(rows["corridor"]["map50"], 0.1636)
        self.assertEqual(rows["plaza"]["retrieval"][0]["rank1"], 0.5868)
        self.assertNotIn("global_IDF1", rows["plaza"])


class AvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "configs"
        self.config.mkdir()
        (self.config / "base_config.yaml").write_text("data: {}\n", "utf-8")
        self.src = self.root / "SCOUT" / "images" / "sequence_2" / "cam_23"
        self.cfg = self.config / "small.yaml"
        body = {"dataset": {"name": "fixture", "fps": 10},
                "cameras": [{"id":"cam_23", "frames_dir": str(self.src), "start_frame":8400, "end_frame":8403}]}
        self.cfg.write_text(yaml.safe_dump(body, allow_unicode=True), "utf-8")
        self.store = RunStore(self.root)
        self.cache = FrameCache(self.store)
        self.tm = TaskManager(self.store, self.cache)
        self.addCleanup(self.cache.close_all)
        self.addCleanup(self.tm.shutdown)

    def test_missing_images_cannot_enter_queue(self):
        cfg = self.store.list_configs()[0]
        self.assertFalse(cfg["available"])
        self.assertEqual(cfg["required_packs"], ["01"])
        with (patch.object(dashboard, "task_manager", self.tm),
              patch.object(dashboard, "frame_cache", self.cache), TestClient(dashboard.app) as client):
            response = client.post("/api/tasks/run", json={"run_name": "new", "cameras_config": self.cfg.name})
            self.assertEqual(response.status_code, 400)
            self.assertIn("8400", response.text)
        self.assertFalse(self.tm.list_tasks())

    def test_partial_source_allows_only_contiguous_requested_subset(self):
        self.src.mkdir(parents=True)
        _, specs, _ = load_cameras_config(self.cfg)
        def frame(n):
            ok, encoded = cv2.imencode(".jpg", np.zeros((24, 24, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (self.src / f"image_{n}.jpg").write_bytes(encoded.tobytes())
        for n in (8400, 8401, 8403):
            frame(n)
        self.assertTrue(source_status(specs, 2)["available"])
        self.assertFalse(source_status(specs, 3)["available"])
        self.assertFalse(source_status(specs)["available"])
        frame(8402)
        self.assertTrue(source_status(specs)["available"])
        (self.src / "image_8400.jpg").write_bytes(b"")
        self.assertFalse(source_status(specs)["available"])

    def test_result_created_while_worker_runs_is_not_replaced(self):
        target = self.store.outputs_dir / "Existing"
        target.mkdir()
        (target / "keep").write_bytes(b"previous result")
        staging = self.store.outputs_dir / ".staging_other"
        staging.mkdir()
        with self.assertRaises(RunConflictError):
            self.tm._publish("existing", staging, self.store.outputs_dir / "existing")
        self.assertEqual((target / "keep").read_bytes(), b"previous result")

    def test_invalid_windows_names(self):
        for name in ["CON", "NUl.txt", "LPT1", "invalid.", "../x", "bad name", "bad\n"]:
            with self.assertRaises(ValueError, msg=name):
                validate_run_id(name)
        self.assertEqual(validate_run_id("course-01_2"), "course-01_2")

    def test_inventory_invalidates_cached_resources_when_files_change(self):
        root = self.store.outputs_dir / "fixture"
        for sub in ["phase2_association", "analytics"]:
            (root / sub).mkdir(parents=True, exist_ok=True)
        (root / "run_summary.json").write_text('{"cameras": [{"camera_id": "cam_23"}]}', "utf-8")
        charts = {"cameras": {"cam_23": {"camera_id": "cam_23", "fps": 10, "processed_frames": 2}},
                  "charts":{"heatmaps":{"cam_23":"analytics/heat.png"}}}
        (root / "analytics/analytics_summary.json").write_text(json.dumps(charts), "utf-8")
        media = root / "phase2_association/global_cam_23.mp4"
        chart = root / "analytics/heat.png"
        for expected in (False, True, False):
            if expected:
                media.write_bytes(b"media")
                chart.write_bytes(b"chart")
            elif media.exists():
                media.write_bytes(b"")
                chart.write_bytes(b"")
            data = self.store.get_run_detail("fixture")
            self.assertEqual(data["cameras"]["cam_23"]["media"]["global"], expected)
            self.assertEqual(bool(data["chart_urls"]["heatmaps"]), expected)
            self.assertEqual(bool(data["downloads"]["videos"]), expected)
            self.assertNotIn("cam_23", data["chart_urls"]["backgrounds"])

    def test_summary_only_zip_removes_absolute_paths_and_features(self):
        target = self.store.outputs_dir / "run"
        (target / "crops").mkdir(parents=True)
        (target / "crops/test.png").write_bytes(b"x")
        (target / "features.npz").write_bytes(b"x")
        (target / "source.mp4").write_bytes(b"x")
        summary = {"base_config":str(self.cfg),"total_links":7}
        (target / "run_summary.json").write_text(json.dumps(summary), "utf-8")
        data = b"".join(self.store.build_export_zip_iter("run"))
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(z.namelist(), ["run/run_summary.json"])
            self.assertEqual(json.loads(z.read(z.namelist()[0])), {"base_config":"small.yaml","total_links":7})
        self.assertEqual(json.loads((target / "run_summary.json").read_bytes()), summary)

    def test_device_choice_is_portable(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(runtime_device("cuda:0"), "cpu")
            self.assertEqual(runtime_device("cpu"), "cpu")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(runtime_device("cuda:0"), "cuda:0")
