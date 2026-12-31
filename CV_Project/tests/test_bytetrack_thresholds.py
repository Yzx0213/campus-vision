"""Acceptance tests for M3 YOLO/ByteTrack thresholds, Stage-2 instrumentation, and SHA256 verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.data_manager.schemas import CameraStreamSpec, Detection
from src.detection.yolo_detector import YOLODetector
from src.tracking.bytetrack_tracker import ByteTrackTracker, track_camera_stream


def _pick_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class TestByteTrackConfigDefaults(unittest.TestCase):
    def test_base_config_and_tracker_defaults_consistent(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "base_config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        det_cfg = cfg["detector"]
        trk_cfg = cfg["tracker"]
        self.assertAlmostEqual(float(det_cfg["conf"]), 0.05, places=6)
        self.assertAlmostEqual(float(trk_cfg["track_high_thresh"]), 0.50, places=6)
        self.assertAlmostEqual(float(trk_cfg["track_low_thresh"]), 0.10, places=6)
        self.assertAlmostEqual(float(trk_cfg["new_track_thresh"]), 0.60, places=6)
        self.assertGreaterEqual(float(trk_cfg["new_track_thresh"]), float(trk_cfg["track_high_thresh"]))
        self.assertEqual(int(trk_cfg["track_buffer"]), 30)
        self.assertTrue(bool(trk_cfg["fuse_score"]))
        self.assertEqual(int(trk_cfg["min_track_frames"]), 3)

        tracker = ByteTrackTracker()
        self.assertAlmostEqual(tracker.track_high_thresh, 0.50, places=6)
        self.assertAlmostEqual(tracker.track_low_thresh, 0.10, places=6)
        self.assertAlmostEqual(tracker.new_track_thresh, 0.60, places=6)
        self.assertGreaterEqual(tracker.new_track_thresh, tracker.track_high_thresh)
        self.assertEqual(tracker.track_buffer, 30)
        self.assertTrue(tracker.fuse_score)
        self.assertEqual(tracker.min_track_frames, 3)

        with self.assertRaises(AssertionError):
            ByteTrackTracker(track_high_thresh=0.50, new_track_thresh=0.40)


class TestByteTrackStage2Instrumentation(unittest.TestCase):
    def test_stage2_maintains_track_strictly_above_low_thresh(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bbox = (100.0, 120.0, 180.0, 320.0)
        bbox_shifted = (104.0, 122.0, 184.0, 322.0)

        # Case A: Detection strictly inside (track_low_thresh=0.10, track_high_thresh=0.50)
        tracker_mid = ByteTrackTracker(
            track_high_thresh=0.50,
            track_low_thresh=0.10,
            new_track_thresh=0.60,
            track_buffer=30,
            fuse_score=True,
        )
        out0 = tracker_mid.update([Detection(bbox_xyxy=bbox, conf=0.85, cls_id=0)], frame_bgr=frame)
        out1 = tracker_mid.update([Detection(bbox_xyxy=bbox, conf=0.82, cls_id=0)], frame_bgr=frame)
        self.assertEqual(len(out0), 1)
        self.assertEqual(len(out1), 1)
        tid = out1[0][0]

        # Frame 2: drop confidence to 0.25 -> must be matched via Stage 2
        out2 = tracker_mid.update([Detection(bbox_xyxy=bbox_shifted, conf=0.25, cls_id=0)], frame_bgr=frame)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0][0], tid)

        stats_mid = tracker_mid.get_stage_stats()
        self.assertEqual(stats_mid["stage1_high_candidates"], 2)
        self.assertEqual(stats_mid["stage1_matched_count"], 2)
        self.assertGreater(stats_mid["stage2_low_candidates"], 0)
        self.assertGreater(stats_mid["stage2_matched_count"], 0)
        self.assertIn(tid, stats_mid["stage2_track_ids"])

        # Case B: Exact boundary conf == track_low_thresh (0.10) is excluded by strict `>`
        tracker_eq = ByteTrackTracker(
            track_high_thresh=0.50,
            track_low_thresh=0.10,
            new_track_thresh=0.60,
            track_buffer=30,
            fuse_score=True,
        )
        tracker_eq.update([Detection(bbox_xyxy=bbox, conf=0.85, cls_id=0)], frame_bgr=frame)
        tracker_eq.update([Detection(bbox_xyxy=bbox, conf=0.82, cls_id=0)], frame_bgr=frame)
        out_eq = tracker_eq.update([Detection(bbox_xyxy=bbox_shifted, conf=0.10, cls_id=0)], frame_bgr=frame)
        self.assertEqual(out_eq, [])

        stats_eq = tracker_eq.get_stage_stats()
        self.assertEqual(stats_eq["stage2_low_candidates"], 0)
        self.assertEqual(stats_eq["stage2_matched_count"], 0)
        self.assertEqual(stats_eq["stage2_track_ids"], [])

        # Case C: Below track_low_thresh (0.05) is also excluded from Stage 2
        tracker_low = ByteTrackTracker(
            track_high_thresh=0.50,
            track_low_thresh=0.10,
            new_track_thresh=0.60,
            track_buffer=30,
            fuse_score=True,
        )
        tracker_low.update([Detection(bbox_xyxy=bbox, conf=0.85, cls_id=0)], frame_bgr=frame)
        tracker_low.update([Detection(bbox_xyxy=bbox, conf=0.82, cls_id=0)], frame_bgr=frame)
        out_low = tracker_low.update([Detection(bbox_xyxy=bbox_shifted, conf=0.05, cls_id=0)], frame_bgr=frame)
        self.assertEqual(out_low, [])
        self.assertEqual(tracker_low.get_stage_stats()["stage2_matched_count"], 0)


class TestYoloDetectorAndStreamIntegration(unittest.TestCase):
    WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolov8s.pt"
    MANIFEST_PATH = PROJECT_ROOT / "weights" / "MANIFEST.json"
    DEMO_VIDEO = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"

    def test_yolo_sha256_pass_and_mismatch(self) -> None:
        if not self.WEIGHTS_PATH.is_file():
            self.skipTest(f"YOLO weights missing: {self.WEIGHTS_PATH}")

        manifest = json.loads(self.MANIFEST_PATH.read_text(encoding="utf-8"))
        expected_sha = manifest["models"]["detector"]["sha256"]
        device = _pick_device()

        det = YOLODetector(
            weights_path=self.WEIGHTS_PATH,
            conf=0.05,
            device=device,
            manifest_path=self.MANIFEST_PATH,
            verify_sha256=True,
        )
        self.assertEqual(det.weights_sha256, expected_sha)

        with self.assertRaises(RuntimeError):
            YOLODetector(
                weights_path=self.WEIGHTS_PATH,
                conf=0.05,
                device=device,
                expected_sha256="f" * 64,
            )

    def test_synthetic_demo_conf_sweep_and_stream_outputs(self) -> None:
        if not self.WEIGHTS_PATH.is_file() or not self.DEMO_VIDEO.is_file():
            self.skipTest("YOLO weights or synthetic_demo/cam_01.mp4 missing")

        device = _pick_device()
        tracker_cfg = {
            "track_high_thresh": 0.50,
            "track_low_thresh": 0.10,
            "new_track_thresh": 0.60,
            "track_buffer": 30,
            "match_thresh": 0.80,
            "fuse_score": True,
            "min_track_frames": 3,
        }

        detector = YOLODetector(
            weights_path=self.WEIGHTS_PATH,
            conf=0.35,
            iou=0.50,
            imgsz=640,
            classes=(0,),
            device=device,
            verify_sha256=True,
        )

        spec = CameraStreamSpec(
            camera_id="cam_01",
            label="Demo Cam 01",
            source_path=str(self.DEMO_VIDEO),
            fps=10.0,
            max_frames=20,
        )

        results_by_conf: dict[float, dict] = {}
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            for conf_val in (0.35, 0.10, 0.05):
                detector.conf = conf_val
                out_dir = Path(tmp_dir) / f"conf_{conf_val:.2f}"
                res = track_camera_stream(
                    spec=spec,
                    detector=detector,
                    tracker_cfg=tracker_cfg,
                    out_dir=out_dir,
                    save_video=False,
                    use_real_timestamps=False,
                )
                results_by_conf[conf_val] = res
                stats = res["stats"]

                self.assertEqual(stats["processed_frames"], 20)
                self.assertGreater(stats["processing_fps"], 0.0)
                if torch.cuda.is_available() and device.startswith("cuda"):
                    self.assertIsNotNone(stats["peak_vram_mb"])
                    self.assertGreater(stats["peak_vram_mb"], 0.0)
                self.assertIn("stage_stats", stats)
                self.assertIn("stage2_low_candidates", stats["stage_stats"])
                self.assertIn("stage2_matched_count", stats["stage_stats"])
                self.assertEqual(len(stats["frame_timestamps_sec"]), 20)
                self.assertEqual(len(stats["frame_timestamp_valid"]), 20)

                for trk in res["tracklets"]:
                    for obs in trk.observations:
                        self.assertGreaterEqual(obs.source_frame, 0)
                        self.assertIsInstance(obs.timestamp_valid, bool)

        # At conf=0.35, zero detections in (0.10, 0.50) below 0.35 exist, whereas conf=0.05 allows >= as many detections
        self.assertGreaterEqual(
            results_by_conf[0.05]["stats"]["total_detections"],
            results_by_conf[0.35]["stats"]["total_detections"],
        )
        self.assertGreaterEqual(
            results_by_conf[0.10]["stats"]["total_detections"],
            results_by_conf[0.35]["stats"]["total_detections"],
        )


if __name__ == "__main__":
    unittest.main()
