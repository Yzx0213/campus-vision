"""Acceptance tests for M2 3D camera calibration, projection, and SCOUT geometry audit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.geometry import (
    CameraCalibration,
    backproject_pixel_to_ground,
    evaluate_scout_geometry,
    load_calibration,
    project_world_to_image,
)
from src.geometry.calibration import UNDISTORT_CRITERIA


def _make_synthetic_calib(with_distortion: bool = True) -> CameraCalibration:
    K = np.array(
        [
            [1000.0, 0.0, 960.0],
            [0.0, 1000.0, 540.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Camera tilted downward looking along +Y in world frame, positioned at (0, 0, 3.0)
    theta = np.deg2rad(110.0)
    R = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta)],
            [0.0, np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )
    C_w = np.array([[0.0], [0.0], [3.0]], dtype=np.float64)
    T = -R @ C_w
    if with_distortion:
        dist = np.array(
            [-0.12, 0.04, 0.001, -0.001, 0.005, 0.02, -0.01, 0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
    else:
        dist = np.zeros(5, dtype=np.float64)
    return CameraCalibration(
        camera_id="synthetic_cam",
        K=K,
        R=R,
        T=T,
        dist=dist,
        view_id="syn_0",
    )


class TestCalibrationLoading(unittest.TestCase):
    SCOUT_CAL_DIR = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout" / "calibrations"

    def test_load_all_real_scout_calibrations(self) -> None:
        if not self.SCOUT_CAL_DIR.is_dir():
            self.skipTest(f"SCOUT calibration directory not found: {self.SCOUT_CAL_DIR}")

        cal_files = sorted(self.SCOUT_CAL_DIR.glob("cam_*.json"))
        self.assertGreaterEqual(len(cal_files), 5)

        for cal_file in cal_files:
            calib = load_calibration(cal_file)
            self.assertEqual(calib.K.shape, (3, 3))
            self.assertGreater(calib.fx, 0.0)
            self.assertGreater(calib.fy, 0.0)
            self.assertEqual(calib.R.shape, (3, 3))
            self.assertLess(calib.ortho_error, 1e-4)
            self.assertAlmostEqual(calib.det_r, 1.0, places=4)
            self.assertEqual(calib.T.shape, (3, 1))
            self.assertEqual(len(calib.dist), 14)
            expected_cw = (-calib.R.T @ calib.T).reshape(3)
            np.testing.assert_allclose(calib.camera_center, expected_cw, atol=1e-9)

        # Spot check known camera centers from SCOUT sequence_2
        cam12 = load_calibration(self.SCOUT_CAL_DIR / "cam_12.json", camera_id="cam_12")
        self.assertAlmostEqual(cam12.camera_center[2], 2.80, delta=0.1)

    def test_load_synthetic_case_insensitive_json_and_yaml(self) -> None:
        base = _make_synthetic_calib(with_distortion=True)
        payload = {
            "k": base.K.tolist(),
            "r": base.R.tolist(),
            "tvec": base.T.reshape(3).tolist(),
            "DIST": base.dist.tolist(),
            "View_ID": "test_view",
        }
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            json_path = Path(tmp_dir) / "syn.json"
            yaml_path = Path(tmp_dir) / "syn.yaml"
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

            for p in (json_path, yaml_path):
                loaded = load_calibration(p, camera_id="cam_syn")
                self.assertEqual(loaded.camera_id, "cam_syn")
                self.assertEqual(loaded.view_id, "test_view")
                self.assertEqual(loaded.T.shape, (3, 1))
                self.assertEqual(len(loaded.dist), 14)
                np.testing.assert_allclose(loaded.camera_center, np.array([0.0, 0.0, 3.0]), atol=1e-6)

    def test_invalid_calibration_rejected(self) -> None:
        base = _make_synthetic_calib(with_distortion=False)
        # Non-orthogonal R
        bad_r = base.R.copy()
        bad_r[0, 0] = 2.0
        with self.assertRaises(ValueError):
            CameraCalibration("bad_ortho", base.K, bad_r, base.T, base.dist)

        # Reflection det(R) = -1
        reflect_r = base.R.copy()
        reflect_r[:, 0] *= -1.0
        with self.assertRaises(ValueError):
            CameraCalibration("bad_det", base.K, reflect_r, base.T, base.dist)

        # Invalid distortion length
        with self.assertRaises(ValueError):
            CameraCalibration("bad_dist", base.K, base.R, base.T, np.zeros(7, dtype=np.float64))


class TestProjectionAndBackprojection(unittest.TestCase):
    def test_exact_roundtrip_with_and_without_rational_distortion(self) -> None:
        for use_dist in (False, True):
            calib = _make_synthetic_calib(with_distortion=use_dist)
            pts_world = np.array(
                [
                    [-1.5, 8.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [2.0, 14.0, 0.25],
                    [-0.8, 12.0, -0.15],
                ],
                dtype=np.float64,
            )
            uv, valid_proj = project_world_to_image(
                pts_world, calib, img_wh=(1920, 1080), use_distortion=use_dist
            )
            self.assertTrue(np.all(valid_proj), msg=f"use_dist={use_dist}, uv={uv}")

            # Scalar z_plane test on Z=0 points
            bp0, valid_bp0 = backproject_pixel_to_ground(
                uv[:2], calib, z_plane=0.0, use_distortion=use_dist
            )
            self.assertTrue(np.all(valid_bp0))
            np.testing.assert_allclose(bp0, pts_world[:2], atol=1e-3)

            # Per-point z_plane array test
            bp_all, valid_bp_all = backproject_pixel_to_ground(
                uv, calib, z_plane=pts_world[:, 2], use_distortion=use_dist
            )
            self.assertTrue(np.all(valid_bp_all))
            np.testing.assert_allclose(bp_all, pts_world, atol=1e-3)

    def test_projection_guards_behind_camera_wraparound_and_bounds(self) -> None:
        calib = _make_synthetic_calib(with_distortion=True)
        # 1) Valid in-FOV point
        pt_valid = np.array([0.0, 10.0, 0.0])
        # 2) Behind camera (Z_c < 0): point behind camera center along -Y
        pt_behind = np.array([0.0, -10.0, 5.0])
        # 3) Very close to camera plane (0 < Z_c <= 0.1)
        pt_too_close = calib.camera_center + calib.R.T @ np.array([0.0, 0.0, 0.05])
        # 4) Extreme normalized radius > max_norm_radius=2.5 (rational distortion wraparound risk)
        pt_wide_radius = calib.camera_center + calib.R.T @ np.array([10.0, 0.0, 2.0])
        # 5) In front and within max_norm_radius=2.5, but far outside 1920x1080 image bounds
        pt_out_bounds = calib.camera_center + calib.R.T @ np.array([3.5, 0.0, 2.0])

        pts = np.vstack([pt_valid, pt_behind, pt_too_close, pt_wide_radius, pt_out_bounds])
        uv, valid = project_world_to_image(
            pts, calib, img_wh=(1920, 1080), max_norm_radius=2.5, margin_px=0.0, use_distortion=True
        )
        self.assertEqual(valid.tolist(), [True, False, False, False, False])
        self.assertTrue(np.all(np.isnan(uv[1])))
        self.assertTrue(np.all(np.isnan(uv[2])))
        self.assertTrue(np.all(np.isnan(uv[3])))
        self.assertTrue(np.all(np.isfinite(uv[4])))

    def test_backprojection_horizon_and_range_guards(self) -> None:
        calib = _make_synthetic_calib(with_distortion=False)
        # Pixel near top of image (y=0) tilts ray above camera's horizontal plane (d_w,z > 0),
        # so intersecting Z=0.0 yields lambda < 0 -> must be rejected!
        pts_uv = np.array(
            [
                [960.0, 540.0],  # valid downward ground hit
                [960.0, 0.0],    # above horizon / upward ray -> invalid for Z=0
            ],
            dtype=np.float64,
        )
        world, valid = backproject_pixel_to_ground(
            pts_uv, calib, z_plane=0.0, max_range_m=500.0, use_distortion=False
        )
        self.assertEqual(valid.tolist(), [True, False])
        self.assertTrue(np.all(np.isnan(world[1])))

        # Exceeding max_range_m must also mark invalid
        _, valid_short = backproject_pixel_to_ground(
            pts_uv[:1], calib, z_plane=0.0, max_range_m=1.0, use_distortion=False
        )
        self.assertFalse(bool(valid_short[0]))


class TestScoutGeometryEvaluation(unittest.TestCase):
    SCOUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"

    def test_evaluate_scout_geometry_subset(self) -> None:
        cal_dir = self.SCOUT_ROOT / "calibrations"
        mot_dir = self.SCOUT_ROOT / "annotations" / "mot_format" / "sequence_2"
        if not cal_dir.is_dir() or not mot_dir.is_dir():
            self.skipTest("SCOUT calibrations or sequence_2 MOT annotations not found")

        report = evaluate_scout_geometry(
            self.SCOUT_ROOT,
            cameras=("cam_12", "cam_15", "cam_19", "cam_23", "cam_24"),
            max_samples=1000,
        )
        self.assertIn("cameras", report)
        self.assertIn("summary", report)
        self.assertIsNotNone(report["summary"]["median_xy_err_z0_across_cams_m"])
        self.assertIsNotNone(report["summary"]["median_xy_err_zworld_across_cams_m"])
        self.assertTrue(np.isfinite(report["summary"]["median_xy_err_z0_across_cams_m"]))
        self.assertTrue(np.isfinite(report["summary"]["median_xy_err_zworld_across_cams_m"]))

        for cam in ("cam_12", "cam_15", "cam_19", "cam_23", "cam_24"):
            cam_rep = report["cameras"][cam]
            self.assertNotIn("error", cam_rep)
            reproj = cam_rep["reproj_3d_to_2d"]
            self.assertGreater(reproj["valid_fov_count"], 0)
            self.assertIsNotNone(reproj["with_dist_valid_fov_px"]["median"])
            self.assertIsNotNone(reproj["no_dist_valid_fov_px"]["median"])
            self.assertTrue(np.isfinite(reproj["with_dist_valid_fov_px"]["median"]))
            self.assertTrue(np.isfinite(reproj["no_dist_valid_fov_px"]["median"]))

            bp = cam_rep["backproj_2d_to_3d"]
            self.assertGreater(bp["z_zero_xy_m"]["count"], 0)
            self.assertGreater(bp["z_world_xy_m"]["count"], 0)
            self.assertTrue(np.isfinite(bp["z_zero_xy_m"]["median"]))
            self.assertTrue(np.isfinite(bp["z_world_xy_m"]["median"]))

    def test_undistort_corner_convergence_regression(self) -> None:
        # Synthetic rational distortion check
        syn = _make_synthetic_calib(with_distortion=True)
        syn_uv = np.array([[20.0, 1060.0], [1900.0, 1060.0], [960.0, 700.0]], dtype=np.float64)
        w_syn, ok_syn = backproject_pixel_to_ground(syn_uv, syn, z_plane=0.0, use_distortion=True)
        self.assertTrue(np.all(ok_syn))
        uv_syn_rt, ok_syn_rt = project_world_to_image(w_syn, syn, img_wh=(1920, 1080), use_distortion=True)
        self.assertTrue(np.all(ok_syn_rt))
        self.assertLess(float(np.max(np.linalg.norm(uv_syn_rt - syn_uv, axis=1))), 1e-2)

        cal_dir = self.SCOUT_ROOT / "calibrations"
        if not (cal_dir / "cam_23.json").is_file() or not (cal_dir / "cam_24.json").is_file():
            self.skipTest("SCOUT cam_23/cam_24 calibrations not found")

        W, H = 1920, 1080
        gx, gy = np.meshgrid(np.linspace(10, W - 10, 20), np.linspace(10, H - 10, 12))
        grid_uv = np.column_stack([gx.ravel(), gy.ravel()])
        corners = np.array([[0.0, 0.0], [W - 1.0, 0.0], [0.0, H - 1.0], [W - 1.0, H - 1.0]], dtype=np.float64)

        for cam_id in ("cam_23", "cam_24"):
            calib = load_calibration(cal_dir / f"{cam_id}.json", camera_id=cam_id)
            # Confirm default 5-iter undistortPoints diverges materially vs 50-iter EPS=1e-9 on wide-FOV grid
            undist_def = cv2.undistortPoints(grid_uv.reshape(-1, 1, 2), calib.K, calib.dist).reshape(-1, 2)
            undist_hi = cv2.undistortPoints(
                grid_uv.reshape(-1, 1, 2), calib.K, calib.dist, None, None, None, UNDISTORT_CRITERIA
            ).reshape(-1, 2)
            max_def_diff_px = float(np.max(np.linalg.norm(undist_def - undist_hi, axis=1) * calib.fx))
            self.assertGreater(max_def_diff_px, 10.0)

            # Confirm all 4 corners roundtrip accurately with UNDISTORT_CRITERIA
            c_undist = cv2.undistortPoints(
                corners.reshape(-1, 1, 2), calib.K, calib.dist, None, None, None, UNDISTORT_CRITERIA
            ).reshape(-1, 2)
            c_reproj, _ = cv2.projectPoints(
                np.column_stack([c_undist, np.ones(4)]).reshape(-1, 1, 3),
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                calib.K,
                calib.dist,
            )
            self.assertLess(float(np.max(np.linalg.norm(c_reproj.reshape(-1, 2) - corners, axis=1))), 1e-2)

            # Confirm backproject_pixel_to_ground (which now uses UNDISTORT_CRITERIA) roundtrips tightly
            w_bp, ok_bp = backproject_pixel_to_ground(
                np.vstack([grid_uv, corners[2:]]), calib, z_plane=0.0, max_range_m=500.0, use_distortion=True
            )
            self.assertGreater(int(ok_bp.sum()), 150)
            uv_rt, ok_rt = project_world_to_image(
                w_bp[ok_bp], calib, img_wh=(W, H), max_norm_radius=2.5, use_distortion=True
            )
            self.assertTrue(np.all(ok_rt))
            rt_errs = np.linalg.norm(uv_rt - np.vstack([grid_uv, corners[2:]])[ok_bp], axis=1)
            self.assertLess(float(np.max(rt_errs)), 1e-2)


if __name__ == "__main__":
    unittest.main()
