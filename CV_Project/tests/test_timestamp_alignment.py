"""Acceptance tests for M1 path/weight utilities and M2 real timestamp alignment."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.data_manager.schemas import CameraStreamSpec
from src.data_manager.video_loader import FrameSource, TimestampResolver
from src.utils.paths import resolve_path_token, resolve_project_root, verify_weight_sha256


def _write_dummy_frames(frame_dir: Path, frame_indices: list[int], width: int = 64, height: int = 48) -> None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for idx in frame_indices:
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            raise RuntimeError("Failed to encode synthetic JPEG frame")
        (frame_dir / f"image_{idx}.jpg").write_bytes(buf.tobytes())


class TestPathsAndWeightVerification(unittest.TestCase):
    def test_resolve_project_root_and_path_token_with_env_override(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            fake_root = Path(tmp_dir) / "custom_repo"
            fake_root.mkdir(parents=True, exist_ok=True)

            with mock.patch.dict(os.environ, {"CAMPUS_MTMCT_ROOT": str(fake_root)}, clear=False):
                resolved = resolve_project_root()
                self.assertEqual(resolved, fake_root.resolve())

                self.assertEqual(resolve_path_token("${PROJECT_ROOT}"), fake_root.resolve())
                self.assertEqual(
                    resolve_path_token("${PROJECT_ROOT}/configs/base_config.yaml"),
                    (fake_root / "configs" / "base_config.yaml").resolve(),
                )
                self.assertEqual(
                    resolve_path_token("$PROJECT_ROOT\\weights\\yolov8s.pt"),
                    (fake_root / "weights" / "yolov8s.pt").resolve(),
                )
                self.assertEqual(
                    resolve_path_token("data/sample.mp4"),
                    (fake_root / "data" / "sample.mp4").resolve(),
                )
                self.assertEqual(
                    resolve_path_token("F:/CV_Project/Datasets/SCOUT/scout"),
                    (fake_root / "Datasets" / "SCOUT" / "scout").resolve(),
                )
                self.assertEqual(
                    resolve_path_token(r"f:\CV_Project\configs\demo_cameras.yaml"),
                    (fake_root / "configs" / "demo_cameras.yaml").resolve(),
                )

    def test_verify_weight_sha256_pass_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tmp_path = Path(tmp_dir)
            weight_file = tmp_path / "dummy_model.pth"
            payload = b"campus-mtmct-dummy-weight-bytes-123456"
            weight_file.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest().lower()

            # Explicit hash pass
            self.assertEqual(verify_weight_sha256(weight_file, expected_sha256=expected_sha), expected_sha)

            # Manifest lookup pass
            manifest_file = tmp_path / "MANIFEST.json"
            manifest_file.write_text(
                json.dumps(
                    {
                        "models": {
                            "dummy": {
                                "filename": "dummy_model.pth",
                                "local_path": "weights/dummy_model.pth",
                                "sha256": expected_sha,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(verify_weight_sha256(weight_file, manifest_path=manifest_file), expected_sha)

            # Mismatch raises RuntimeError
            bad_sha = "0" * 64
            with self.assertRaises(RuntimeError):
                verify_weight_sha256(weight_file, expected_sha256=bad_sha)

            manifest_file.write_text(
                json.dumps(
                    {
                        "models": {
                            "dummy": {
                                "filename": "dummy_model.pth",
                                "sha256": bad_sha,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                verify_weight_sha256(weight_file, manifest_path=manifest_file)


class TestTimestampResolverSynthetic(unittest.TestCase):
    def test_cam_key_mapping(self) -> None:
        available = {"cam12", "cam15", "Cam23"}
        self.assertEqual(TimestampResolver.resolve_cam_key("cam_12", available_keys=available), "cam12")
        self.assertEqual(TimestampResolver.resolve_cam_key("cam15", available_keys=available), "cam15")
        self.assertEqual(TimestampResolver.resolve_cam_key("cam_23", available_keys=available), "Cam23")
        self.assertEqual(
            TimestampResolver.resolve_cam_key("cam_12", explicit_key="custom_key", available_keys=available),
            "custom_key",
        )

    def test_source_frame_lookup_not_clip_index(self) -> None:
        # JSON keys are 100..104 while clip indices are 0..4.
        ts_data = {
            "0": {"cam12": 1000.0},
            "1": {"cam12": 1000.1},
            "100": {"cam12": 5000.0},
            "101": {"cam12": 5000.2},
            "102": {"cam12": 5000.5},
        }
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            frames_dir = Path(tmp_dir) / "cam_12"
            _write_dummy_frames(frames_dir, [100, 101, 102])
            ts_path = Path(tmp_dir) / "timestamps.json"
            ts_path.write_text(json.dumps(ts_data), encoding="utf-8")

            src = FrameSource(
                source_path=frames_dir,
                fallback_fps=10.0,
                start_frame=100,
                end_frame=102,
                timestamps_json=ts_path,
                camera_id="cam_12",
                use_real_timestamps=True,
            )
            packets = list(src.iter_frame_packets())
            self.assertEqual([p[0] for p in packets], [0, 1, 2])
            self.assertEqual([p[1] for p in packets], [100, 101, 102])
            self.assertTrue(all(p[3] for p in packets))
            self.assertAlmostEqual(packets[0][2], 0.0, places=6)
            self.assertAlmostEqual(packets[1][2], 0.2, places=6)
            self.assertAlmostEqual(packets[2][2], 0.5, places=6)

    def test_duplicates_jumps_non_monotonic_missing_and_fallback(self) -> None:
        # Source frames 10..16:
        # 10: 100.0 (valid, ref)
        # 11: 100.0 (valid, duplicate: dt=0.0)
        # 12: 100.6 (valid, jump: dt=0.6 > 2.5/10=0.25)
        # 13: 100.4 (invalid, non-monotonic < 100.6)
        # 14: missing frame key (invalid, missing)
        # 15: NaN / non-finite -> missing/invalid
        # 16: 100.7 (valid, dt = 100.7 - 100.6 = 0.1)
        ts_data = {
            "10": {"cam12": 100.0, "cam15": 100.5},
            "11": {"cam12": 100.0, "cam15": 100.6},
            "12": {"cam12": 100.6, "cam15": 100.7},
            "13": {"cam12": 100.4, "cam15": 100.8},
            "15": {"cam12": None, "cam15": 101.0},
            "16": {"cam12": 100.7, "cam15": 101.1},
        }
        resolver = TimestampResolver(ts_data)
        source_frames = [10, 11, 12, 13, 14, 15, 16]
        timeline, valid_flags, stats = resolver.resolve_timeline(
            camera_id="cam_12",
            source_frames=source_frames,
            fps=10.0,
            start_time_sec=2.0,
            peer_cam_keys=["cam_15"],
        )

        self.assertEqual(valid_flags, [True, True, True, False, False, False, True])
        self.assertEqual(stats["total_frames"], 7)
        self.assertEqual(stats["valid_count"], 4)
        self.assertEqual(stats["invalid_count"], 3)
        self.assertEqual(stats["missing_count"], 2)
        self.assertEqual(stats["duplicate_count"], 1)
        self.assertEqual(stats["non_monotonic_count"], 1)
        self.assertEqual(stats["jump_count"], 1)
        self.assertAlmostEqual(stats["max_dt_sec"], 0.6, places=5)
        self.assertTrue(stats["use_real_timestamps"])

        # Valid frames use start_time_sec + (raw - ref_t0); invalid frames use start_time_sec + clip_idx / fps
        self.assertAlmostEqual(timeline[0], 2.0, places=6)
        self.assertAlmostEqual(timeline[1], 2.0, places=6)
        self.assertAlmostEqual(timeline[2], 2.6, places=6)
        self.assertAlmostEqual(timeline[3], 2.3, places=6)
        self.assertAlmostEqual(timeline[4], 2.4, places=6)
        self.assertAlmostEqual(timeline[5], 2.5, places=6)
        self.assertAlmostEqual(timeline[6], 2.7, places=6)
        self.assertIn("cam15", stats["sync_skew_stats"])

        # Verify FrameSource with use_real_timestamps=False fallback
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            frames_dir = Path(tmp_dir) / "cam_12"
            _write_dummy_frames(frames_dir, source_frames)
            ts_path = Path(tmp_dir) / "timestamps.json"
            ts_path.write_text(json.dumps(ts_data), encoding="utf-8")

            spec = CameraStreamSpec(
                camera_id="cam_12",
                label="Cam 12",
                source_path=str(frames_dir),
                fps=10.0,
                start_time_sec=1.5,
                start_frame=10,
                end_frame=16,
                timestamps_json=str(ts_path),
            )
            src_real = FrameSource.from_spec(spec, use_real_timestamps=True)
            tl_real, vf_real = src_real.get_frame_timeline()
            self.assertEqual(vf_real, [True, True, True, False, False, False, True])
            self.assertAlmostEqual(tl_real[2], 2.1, places=6)
            self.assertEqual(src_real.get_timestamp_stats()["duplicate_count"], 1)

            # Test max_frames truncation updates get_frame_timeline() & get_timestamp_stats()
            consumed = list(src_real.iter_frame_packets(max_frames=3))
            self.assertEqual(len(consumed), 3)
            tl_sub, vf_sub = src_real.get_frame_timeline()
            self.assertEqual(len(tl_sub), 3)
            self.assertEqual(vf_sub, [True, True, True])
            stats_sub = src_real.get_timestamp_stats()
            self.assertEqual(stats_sub["total_frames"], 3)
            self.assertEqual(stats_sub["valid_count"], 3)
            self.assertEqual(stats_sub["invalid_count"], 0)

            src_synth = FrameSource.from_spec(spec, use_real_timestamps=False)
            tl_synth, vf_synth = src_synth.get_frame_timeline()
            stats_synth = src_synth.get_timestamp_stats()
            self.assertEqual(vf_synth, [True] * 7)
            self.assertFalse(stats_synth["use_real_timestamps"])
            for i in range(7):
                self.assertAlmostEqual(tl_synth[i], 1.5 + i / 10.0, places=6)


class TestRealScoutTimestamps(unittest.TestCase):
    SCOUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"
    TS_PATH = SCOUT_ROOT / "timestamps" / "timestamps_sequence_2.json"

    def setUp(self) -> None:
        if not self.TS_PATH.is_file():
            self.skipTest(f"SCOUT timestamps file not found: {self.TS_PATH}")
        self.resolver = TimestampResolver(self.TS_PATH)

    def test_sequence_2_valid_invalid_and_anomaly_counts(self) -> None:
        full_frames = list(range(11970))  # 0..11969 (image folder length)
        expected_anomalies = {
            "cam_12": (628, 32),
            "cam_15": (389, 33),
            "cam_23": (139, 15),
            "cam_24": (120, 16),
        }

        for cam_id, (exp_dups, exp_jumps) in expected_anomalies.items():
            timeline, valid_flags, stats = self.resolver.resolve_timeline(
                camera_id=cam_id,
                source_frames=full_frames,
                fps=10.0,
            )
            self.assertEqual(len(timeline), 11970, msg=cam_id)
            self.assertEqual(stats["valid_count"], 11960, msg=cam_id)
            self.assertEqual(stats["invalid_count"], 10, msg=cam_id)
            self.assertEqual(stats["missing_count"], 10, msg=cam_id)
            self.assertEqual(stats["non_monotonic_count"], 0, msg=cam_id)
            self.assertTrue(all(valid_flags[:11960]), msg=f"{cam_id} head should be valid")
            self.assertTrue(all(not f for f in valid_flags[11960:]), msg=f"{cam_id} tail 11960..11969 invalid")
            self.assertEqual(stats["duplicate_count"], exp_dups, msg=cam_id)
            self.assertEqual(stats["jump_count"], exp_jumps, msg=cam_id)
            self.assertGreater(stats["max_dt_sec"], 1.0, msg=cam_id)

    def test_inter_camera_clock_skew_corridor_and_plaza(self) -> None:
        corridor_frames = list(range(7200, 8400))
        corridor_skew = self.resolver.compute_sync_skew("cam12", "cam15", corridor_frames)
        self.assertEqual(corridor_skew["count"], 1200)
        self.assertGreater(corridor_skew["abs_max_sec"], 1.4)
        self.assertLess(corridor_skew["min_sec"], -1.0)
        self.assertGreater(corridor_skew["max_sec"], 1.0)
        self.assertGreater(corridor_skew["std_sec"], 0.1)

        plaza_frames = list(range(8400, 9600))
        plaza_skew = self.resolver.compute_sync_skew("cam23", "cam24", plaza_frames)
        self.assertEqual(plaza_skew["count"], 1200)
        self.assertGreater(plaza_skew["abs_max_sec"], 0.8)
        self.assertLess(plaza_skew["min_sec"], -0.5)
        self.assertGreater(plaza_skew["max_sec"], 0.5)
        self.assertGreater(plaza_skew["std_sec"], 0.05)

    def test_real_scout_frame_source_timeline_and_stats(self) -> None:
        cam12_dir = self.SCOUT_ROOT / "images" / "sequence_2" / "cam_12"
        cam15_dir = self.SCOUT_ROOT / "images" / "sequence_2" / "cam_15"
        if not cam12_dir.is_dir() or not cam15_dir.is_dir():
            self.skipTest("SCOUT sequence_2 cam_12/cam_15 image dirs not found")

        shared_t0 = self.resolver.compute_shared_t0(
            {"cam_12": list(range(7200, 7205)), "cam_15": list(range(7200, 7205))}
        )
        self.assertIsNotNone(shared_t0)

        src12 = FrameSource(
            source_path=cam12_dir,
            fallback_fps=10.0,
            start_frame=7200,
            end_frame=7210,
            timestamps_json=self.TS_PATH,
            camera_id="cam_12",
            use_real_timestamps=True,
            t0_sec=shared_t0,
            peer_cam_keys=["cam_15"],
        )
        tl, vf = src12.get_frame_timeline()
        stats = src12.get_timestamp_stats()
        self.assertEqual(len(tl), 11)
        self.assertEqual(vf, [True] * 11)
        self.assertEqual(stats["cam_key"], "cam12")
        self.assertIn("cam15", stats["sync_skew_stats"])
        self.assertEqual(stats["sync_skew_stats"]["cam15"]["count"], 11)

        packets = list(src12.iter_frame_packets(max_frames=3))
        self.assertEqual(len(packets), 3)
        self.assertEqual([p[1] for p in packets], [7200, 7201, 7202])
        tl_after, vf_after = src12.get_frame_timeline()
        self.assertEqual(len(tl_after), 3)
        self.assertEqual(vf_after, [True, True, True])


if __name__ == "__main__":
    unittest.main()
