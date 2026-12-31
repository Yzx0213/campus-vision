"""Unit tests for Stage 1 3D geometry association (A0-A3 & sub-ablations)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.association.cross_camera import CrossCameraAssociator
from src.association.geometry_cost import GeometryCostConfig, GeometryCostEvaluator
from src.association.topology import CameraTopology, TopologyEdge
from src.data_manager.schemas import Tracklet, TrackObservation
from src.geometry.calibration import (
    CameraCalibration,
    SlantedPlane,
    backproject_pixel_to_plane,
    compute_foot_vertical_jacobian,
    project_world_to_image,
    skew_ray_closest_distance,
    undistort_pixel_rays_world,
)
from src.pipeline import run_pipeline
import run_geo_stage1 as s1_runner


def _unit_vec(dim: int, idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _make_facing_cams() -> tuple[CameraCalibration, CameraCalibration, SlantedPlane]:
    """Two clean facing cameras looking at a slightly tilted plane near (0, 0, 0.2)."""
    K = np.array([[900.0, 0.0, 960.0], [0.0, 900.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    def _look_at(pos: list[float], target: list[float]) -> tuple[np.ndarray, np.ndarray]:
        c = np.asarray(pos, dtype=np.float64)
        z = np.asarray(target, dtype=np.float64) - c
        z = z / np.linalg.norm(z)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x = np.cross(z, up)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.vstack([x, y, z])
        T = (-R @ c).reshape(3, 1)
        return R, T

    R1, T1 = _look_at([0.0, -8.0, 3.0], [0.0, 0.0, 0.2])
    R2, T2 = _look_at([0.0, 8.0, 3.0], [0.0, 0.0, 0.2])
    c1 = CameraCalibration("cam_23", K, R1, T1, dist)
    c2 = CameraCalibration("cam_24", K, R2, T2, dist)
    plane = SlantedPlane.from_abc(0.0, 0.01, 0.2)
    return c1, c2, plane


def _project_tracklet(
    cam_id: str,
    tid: int,
    calib: CameraCalibration,
    plane: SlantedPlane,
    times: list[float],
    xy_points: list[tuple[float, float]],
    emb: np.ndarray,
    box_w: float = 50.0,
    box_h: float = 140.0,
    valid_flags: list[bool] | None = None,
    force_trunc: bool = False,
) -> Tracklet:
    obs: list[TrackObservation] = []
    for i, (t, (x, y)) in enumerate(zip(times, xy_points)):
        z = float(plane.a * x + plane.b * y + plane.c)
        uv, ok = project_world_to_image(
            np.array([[x, y, z]], dtype=np.float64), calib, img_wh=(1920, 1080), use_distortion=True
        )
        assert ok[0], f"Point {(x, y, z)} out of FOV for {cam_id}"
        u, v = float(uv[0, 0]), float(uv[0, 1])
        if force_trunc:
            v = 1078.0
        b = (u - box_w / 2.0, v - box_h, u + box_w / 2.0, v)
        obs.append(
            TrackObservation(
                frame_idx=i,
                timestamp_sec=float(t),
                bbox_xyxy=b,
                conf=0.9,
                source_frame=100 + i,
                timestamp_valid=True if valid_flags is None else bool(valid_flags[i]),
            )
        )
    return Tracklet(camera_id=cam_id, local_track_id=tid, observations=obs, embedding=emb, quality_score=0.9)


class TestGeometryPrimitives(unittest.TestCase):
    def test_plane_backprojection_and_skew_ray_guards(self) -> None:
        c1, c2, plane = _make_facing_cams()
        pts_w = np.array([[0.0, 0.0, 0.2], [1.5, 1.0, 0.21], [-1.2, -0.5, 0.195]], dtype=np.float64)
        uv1, ok1 = project_world_to_image(pts_w, c1, img_wh=(1920, 1080))
        uv2, ok2 = project_world_to_image(pts_w, c2, img_wh=(1920, 1080))
        self.assertTrue(np.all(ok1) and np.all(ok2))

        bp1, bp_ok = backproject_pixel_to_plane(uv1, c1, plane)
        self.assertTrue(np.all(bp_ok))
        np.testing.assert_allclose(bp1, pts_w, atol=1e-4)

        u1, r1 = undistort_pixel_rays_world(uv1, c1)
        u2, r2 = undistort_pixel_rays_world(uv2, c2)
        self.assertTrue(np.all(r1) and np.all(r2))
        dr, dok, s, t = skew_ray_closest_distance(c1.camera_center, u1[0], c2.camera_center, u2[0])
        self.assertTrue(dok and s > 0 and t > 0)
        self.assertLess(dr, 1e-4)

        # Parallel rays rejected
        _, par_ok, _, _ = skew_ray_closest_distance(c1.camera_center, u1[0], c2.camera_center, u1[0])
        self.assertFalse(par_ok)
        # Behind-camera rays rejected
        _, beh_ok, _, _ = skew_ray_closest_distance(c1.camera_center, -u1[0], c2.camera_center, -u2[0])
        self.assertFalse(beh_ok)

        # Farther point (smaller v / higher in image) has larger vertical Jacobian
        jv, jok = compute_foot_vertical_jacobian(
            np.array([[960.0, 400.0], [960.0, 900.0]], dtype=np.float64), c1, plane
        )
        self.assertTrue(np.all(jok))
        self.assertGreater(float(jv[0]), float(jv[1]))


class TestGeometryAssociationInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.c1, self.c2, self.plane = _make_facing_cams()
        self.calibs = {"cam_23": self.c1, "cam_24": self.c2}
        self.topo = CameraTopology(
            edges=[TopologyEdge("cam_23", "cam_24", overlap=True, t_min_sec=0.0, t_max_sec=5.0, bidirectional=True)],
            use_topology=True,
        )

    def test_hard_gate_before_hungarian_enables_alternative_assignment(self) -> None:
        e0 = _unit_vec(8, 0)
        e1 = _unit_vec(8, 1)
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        # cam_23:T1 at (0,0) looks MORE like cam_24:T2 (far at (5,0), cos=0.95) than cam_24:T1 (same spot (0,0), cos=0.80)
        emb_a = e0
        emb_b_far = (0.95 * e0 + np.sqrt(1 - 0.95 ** 2) * e1).astype(np.float32)
        emb_b_close = (0.80 * e0 + np.sqrt(1 - 0.80 ** 2) * e1).astype(np.float32)

        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, times, [(0.0, 0.0)] * 5, emb_a)
        tb_far = _project_tracklet("cam_24", 2, self.c2, self.plane, times, [(5.0, 0.0)] * 5, emb_b_far)
        tb_close = _project_tracklet("cam_24", 1, self.c2, self.plane, times, [(0.0, 0.0)] * 5, emb_b_close)

        # A0 picks the far distractor (higher appearance cosine 0.95 > 0.80)
        res_a0 = CrossCameraAssociator(self.topo, similarity_threshold=0.65).associate([ta, tb_far, tb_close])
        self.assertEqual([(l.src_key, l.dst_key) for l in res_a0["links"]], [("cam_23:T1", "cam_24:T2")])

        # A1 hard-gates far pair BEFORE Hungarian -> frees cam_23:T1 to match cam_24:T1!
        ge = GeometryCostEvaluator(self.calibs, self.plane, GeometryCostConfig(mode="hard_gate", tau_slp_hard=2.5, tau_ray_hard=0.8))
        res_a1 = CrossCameraAssociator(self.topo, similarity_threshold=0.65, geometry_evaluator=ge).associate([ta, tb_far, tb_close])
        self.assertEqual([(l.src_key, l.dst_key) for l in res_a1["links"]], [("cam_23:T1", "cam_24:T1")])
        rej = [r for r in res_a1["rejected_candidates"] if r["reason"].startswith("geometry_hard_reject")]
        self.assertEqual(len(rej), 1)
        self.assertEqual(rej[0]["dst_key"], "cam_24:T2")

    def test_soft_cost_pushes_pair_above_dummy_boundary_for_rejection(self) -> None:
        e0, e1 = _unit_vec(8, 0), _unit_vec(8, 1)
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        # Moderate appearance (0.70, a0_cost=0.30 < dummy_pair_threshold=0.45), but ~2.3m apart
        emb_b = (0.70 * e0 + np.sqrt(1 - 0.70 ** 2) * e1).astype(np.float32)
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, times, [(0.0, 0.0)] * 5, e0)
        tb = _project_tracklet("cam_24", 1, self.c2, self.plane, times, [(2.3, 0.0)] * 5, emb_b)

        res_a0 = CrossCameraAssociator(self.topo, similarity_threshold=0.65, temporal_prior_weight=0.10).associate([ta, tb])
        self.assertEqual(len(res_a0["links"]), 1)

        # Hard gate allows 2.3m (< 3.2m), soft cost pushes total cost > 0.45 -> dummy unmatched!
        ge = GeometryCostEvaluator(
            self.calibs,
            self.plane,
            GeometryCostConfig(mode="soft_fixed", tau_slp_hard=3.5, tau_ray_hard=1.2, sigma_slp_fixed=0.8, sigma_ray_fixed=0.3, lambda_g=0.35),
        )
        res_a2 = CrossCameraAssociator(self.topo, similarity_threshold=0.65, temporal_prior_weight=0.10, geometry_evaluator=ge).associate([ta, tb])
        self.assertEqual(len(res_a2["links"]), 0)
        self.assertEqual(res_a2["candidate_audit"][0]["assignment_outcome"], "dummy_rejected_above_boundary")
        self.assertGreater(res_a2["candidate_audit"][0]["final_cost"], 0.45)

    def test_duplicate_timestamps_and_reused_target_do_not_inflate_support(self) -> None:
        e0 = _unit_vec(8, 0)
        # 5 identical duplicate timestamps at t=0.0 -> must collapse to 1 unique observation (< min_support=3)!
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, [0.0] * 5, [(0.0, 0.0)] * 5, e0)
        tb = _project_tracklet("cam_24", 1, self.c2, self.plane, [0.0, 0.0, 0.0], [(4.0, 0.0)] * 3, e0)
        ge = GeometryCostEvaluator(self.calibs, self.plane, GeometryCostConfig(mode="soft_fixed", min_support_frames=3))
        ev = ge.evaluate_pair(ta, tb, overlap=True)
        self.assertTrue(ev.fallback_to_a0)
        self.assertEqual(ev.geo_cost, 0.0)
        self.assertEqual(ev.dup_ts_collapsed_a, 4)
        self.assertEqual(ev.dup_ts_collapsed_b, 2)
        self.assertEqual(ev.n_aligned, 1)

        # 5 distinct A timestamps near 1 single frozen B timestamp -> unique target enforces n_aligned=1!
        ta2 = _project_tracklet("cam_23", 2, self.c1, self.plane, [0.00, 0.02, 0.04, 0.06, 0.08], [(0.0, 0.0)] * 5, e0)
        tb2 = _project_tracklet("cam_24", 2, self.c2, self.plane, [0.04], [(4.0, 0.0)], e0)
        ev2 = ge.evaluate_pair(ta2, tb2, overlap=True)
        self.assertEqual(ev2.n_aligned, 1)
        self.assertEqual(ev2.reused_targets_dropped, 4)
        self.assertTrue(ev2.fallback_to_a0)
        self.assertEqual(ev2.geo_cost, 0.0)

    def test_linear_interp_no_extrapolation_and_no_cross_gap(self) -> None:
        e0 = _unit_vec(8, 0)
        # B has a 2.0s stitching gap [0.1 -> 2.1]; A queries inside gap [0.5, 1.0, 1.5] and outside [-0.2, 2.5]
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, [-0.2, 0.5, 1.0, 1.5, 2.5], [(0.0, 0.0)] * 5, e0)
        tb = _project_tracklet("cam_24", 1, self.c2, self.plane, [0.0, 0.1, 2.1, 2.2], [(0.0, 0.0)] * 4, e0)
        ge = GeometryCostEvaluator(self.calibs, self.plane, GeometryCostConfig(mode="soft_interp", max_interp_span_sec=0.35))
        ev = ge.evaluate_pair(ta, tb, overlap=True)
        self.assertEqual(ev.n_aligned, 0)
        self.assertEqual(ev.interp_skipped_extrap, 2)
        self.assertEqual(ev.interp_skipped_large_span, 3)
        self.assertTrue(ev.fallback_to_a0)
        self.assertEqual(ev.geo_cost, 0.0)

    def test_non_overlap_corridor_passthrough_and_neutral_invalid_ts_fallback(self) -> None:
        e0 = _unit_vec(8, 0)
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, [0.0, 0.1, 0.2], [(0.0, 0.0)] * 3, e0)
        tb = _project_tracklet("cam_24", 1, self.c2, self.plane, [0.0, 0.1, 0.2], [(5.0, 0.0)] * 3, e0)
        ge = GeometryCostEvaluator(self.calibs, self.plane, GeometryCostConfig(mode="soft_full"))

        # Non-overlapping edge is completely untouched
        ev_no = ge.evaluate_pair(ta, tb, overlap=False)
        self.assertEqual(ev_no.status, "non_overlap_passthrough")
        self.assertFalse(ev_no.hard_reject)
        self.assertEqual(ev_no.geo_cost, 0.0)

        # Invalid timestamps fall back neutrally to A0
        ta_inv = _project_tracklet("cam_23", 2, self.c1, self.plane, [0.0, 0.1, 0.2], [(0.0, 0.0)] * 3, e0, valid_flags=[False, False, False])
        ev_inv = ge.evaluate_pair(ta_inv, tb, overlap=True)
        self.assertTrue(ev_inv.fallback_to_a0)
        self.assertEqual(ev_inv.geo_cost, 0.0)

    def test_single_modality_degradation_and_dynamic_uncertainty_attenuation(self) -> None:
        e0 = _unit_vec(8, 0)
        times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, times, [(0.0, 0.0)] * 8, e0)
        tb_ok = _project_tracklet("cam_24", 1, self.c2, self.plane, times, [(1.5, 0.0)] * 8, e0)
        tb_trunc = _project_tracklet("cam_24", 2, self.c2, self.plane, times, [(1.5, 0.0)] * 8, e0, force_trunc=True)

        # Simulate parallel rays (ray modality degraded) -> uses slanted plane alone!
        ge_dyn = GeometryCostEvaluator(self.calibs, self.plane, GeometryCostConfig(mode="soft_dynamic"))
        with mock.patch("src.association.geometry_cost.skew_ray_closest_distance", return_value=(float("inf"), False, float("nan"), float("nan"))):
            ev_deg = ge_dyn.evaluate_pair(ta, tb_ok, overlap=True)
            self.assertEqual(ev_deg.eff_beta_slp, 1.0)
            self.assertIn("ray_degraded", ev_deg.status)
            self.assertFalse(ev_deg.fallback_to_a0)

        # Dynamic uncertainty: truncated observations have larger sigma_slp and smaller reliability weight w_rel
        ev_clean = ge_dyn.evaluate_pair(ta, tb_ok, overlap=True)
        ev_tr = ge_dyn.evaluate_pair(ta, tb_trunc, overlap=True)
        self.assertGreater(ev_tr.sigma_slp_med_m, ev_clean.sigma_slp_med_m)
        self.assertLess(ev_tr.w_rel, ev_clean.w_rel)

    def test_a0_default_preservation_freeze_gate_and_pipeline_wiring(self) -> None:
        # 1) Frozen SHA256 gate passes on real frozen file and fails on tampered file
        frozen_yaml = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.yaml"
        frozen_sha = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.sha256"
        if frozen_yaml.is_file() and frozen_sha.is_file():
            sha = s1_runner.verify_frozen_params_sha256(frozen_yaml, frozen_sha)
            self.assertEqual(len(sha), 64)
            with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
                bad_yaml = Path(tmp_dir) / "tampered.yaml"
                bad_yaml.write_text(frozen_yaml.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    s1_runner.verify_frozen_params_sha256(bad_yaml, frozen_sha)

        # 2) Pipeline integration with default disabled geometry vs enabled non-overlap passthrough
        base_cfg = PROJECT_ROOT / "configs" / "base_config.yaml"
        demo_cfg = PROJECT_ROOT / "configs" / "demo_cameras.yaml"
        demo_v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        if not (base_cfg.is_file() and demo_cfg.is_file() and demo_v1.is_file()):
            self.skipTest("demo files missing")

        cal_dir = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout" / "calibrations"
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            s_off = run_pipeline(
                base_config_path=base_cfg,
                cameras_config_path=demo_cfg,
                out_dir=Path(tmp_dir) / "off",
                save_video=False,
                max_frames=12,
                retain_raw_crops=False,
                run_analytics=False,
            )
            self.assertFalse(s_off["geometry_enabled"])
            self.assertEqual(s_off["geometry_mode"], "none")

            if (cal_dir / "cam_23.json").is_file() and (cal_dir / "cam_24.json").is_file():
                g_cfg = {
                    "enabled": True,
                    "cameras": ["cam_23", "cam_24"],
                    "calibration_paths": {
                        "cam_23": str(cal_dir / "cam_23.json"),
                        "cam_24": str(cal_dir / "cam_24.json"),
                    },
                    "plane": self.plane.to_dict(),
                    "params": {"mode": "soft_full"},
                }
                s_on = run_pipeline(
                    base_config_path=base_cfg,
                    cameras_config_path=demo_cfg,
                    out_dir=Path(tmp_dir) / "on",
                    save_video=False,
                    max_frames=12,
                    retain_raw_crops=False,
                    run_analytics=False,
                    geometry_cfg=g_cfg,
                )
                self.assertTrue(s_on["geometry_enabled"])
                self.assertEqual(s_on["geometry_mode"], "soft_full")
                self.assertEqual(s_on["total_links"], s_off["total_links"])

    def test_linear_interp_caps_effective_support_by_real_participating_anchors(self) -> None:
        e0 = _unit_vec(8, 0)
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, [0.0, 0.1, 0.2, 0.3], [(0.0, 0.0)] * 4, e0)

        # 1) Exact counterexample: cam_24 has only 2 real anchors [0.0, 0.3] while cam_23 has 4 query frames.
        tb_2 = _project_tracklet("cam_24", 1, self.c2, self.plane, [0.0, 0.3], [(5.0, 0.0)] * 2, e0)
        for mode in ("soft_interp", "soft_full"):
            ge = GeometryCostEvaluator(
                self.calibs,
                self.plane,
                GeometryCostConfig(mode=mode, min_support_frames=3, full_support_frames=8),
            )
            ev = ge.evaluate_pair(ta, tb_2, overlap=True)
            self.assertEqual(ev.n_aligned, 4, mode)
            self.assertEqual(ev.n_slp, 4, mode)
            self.assertEqual(ev.n_ray, 4, mode)
            self.assertEqual(ev.n_anchors_slp_a, 4, mode)
            self.assertEqual(ev.n_anchors_slp_b, 2, mode)
            self.assertEqual(ev.n_eff_slp, 2, mode)
            self.assertEqual(ev.n_anchors_ray_a, 4, mode)
            self.assertEqual(ev.n_anchors_ray_b, 2, mode)
            self.assertEqual(ev.n_eff_ray, 2, mode)
            self.assertFalse(ev.hard_reject, mode)
            self.assertTrue(ev.fallback_to_a0, mode)
            self.assertEqual(ev.geo_cost, 0.0, mode)
            self.assertEqual(ev.w_rel, 0.0, mode)

            res_a0 = CrossCameraAssociator(self.topo, similarity_threshold=0.65).associate([ta, tb_2])
            res_geo = CrossCameraAssociator(
                self.topo, similarity_threshold=0.65, geometry_evaluator=ge
            ).associate([ta, tb_2])
            self.assertEqual(
                [(l.src_key, l.dst_key) for l in res_geo["links"]],
                [(l.src_key, l.dst_key) for l in res_a0["links"]],
                mode,
            )

        # 2) Out-of-window frames on cam_24 must NOT pad participating anchor count.
        tb_oow = _project_tracklet(
            "cam_24", 2, self.c2, self.plane, [0.0, 0.3, 2.0, 2.1, 2.2], [(5.0, 0.0)] * 5, e0
        )
        for mode in ("soft_interp", "soft_full"):
            ge = GeometryCostEvaluator(
                self.calibs,
                self.plane,
                GeometryCostConfig(mode=mode, min_support_frames=3, full_support_frames=8),
            )
            ev = ge.evaluate_pair(ta, tb_oow, overlap=True)
            self.assertEqual(ev.n_anchors_slp_b, 2, mode)
            self.assertEqual(ev.n_eff_slp, 2, mode)
            self.assertEqual(ev.n_anchors_ray_b, 2, mode)
            self.assertEqual(ev.n_eff_ray, 2, mode)
            self.assertFalse(ev.hard_reject, mode)
            self.assertTrue(ev.fallback_to_a0, mode)
            self.assertEqual(ev.geo_cost, 0.0, mode)

        # 3) Duplicate timestamps on cam_24 must collapse and NOT inflate anchor count.
        tb_dup = _project_tracklet(
            "cam_24", 3, self.c2, self.plane, [0.0, 0.0, 0.00005, 0.3, 0.3], [(5.0, 0.0)] * 5, e0
        )
        ge_dup = GeometryCostEvaluator(
            self.calibs,
            self.plane,
            GeometryCostConfig(mode="soft_full", min_support_frames=3, full_support_frames=8),
        )
        ev_dup = ge_dup.evaluate_pair(ta, tb_dup, overlap=True)
        self.assertEqual(ev_dup.dup_ts_collapsed_b, 3)
        self.assertEqual(ev_dup.n_anchors_slp_b, 2)
        self.assertEqual(ev_dup.n_eff_slp, 2)
        self.assertFalse(ev_dup.hard_reject)
        self.assertTrue(ev_dup.fallback_to_a0)
        self.assertEqual(ev_dup.geo_cost, 0.0)

        # 4) When BOTH sides have >= 3 real participating anchors, interpolation works normally
        #    and dynamic r_supp is capped by independent anchor count (3/8, not 4/8).
        tb_3_far = _project_tracklet("cam_24", 4, self.c2, self.plane, [0.0, 0.15, 0.3], [(5.0, 0.0)] * 3, e0)
        for mode in ("soft_interp", "soft_full"):
            ge = GeometryCostEvaluator(
                self.calibs,
                self.plane,
                GeometryCostConfig(
                    mode=mode,
                    min_support_frames=3,
                    full_support_frames=8,
                    tau_slp_hard=3.0,
                    tau_ray_hard=1.0,
                ),
            )
            ev = ge.evaluate_pair(ta, tb_3_far, overlap=True)
            self.assertEqual(ev.n_aligned, 4, mode)
            self.assertEqual(ev.n_eff_slp, 3, mode)
            self.assertEqual(ev.n_eff_ray, 3, mode)
            self.assertTrue(ev.hard_reject, mode)

        tb_3_mid = _project_tracklet("cam_24", 5, self.c2, self.plane, [0.0, 0.15, 0.3], [(2.0, 0.0)] * 3, e0)
        ge_si = GeometryCostEvaluator(
            self.calibs,
            self.plane,
            GeometryCostConfig(mode="soft_interp", min_support_frames=3, full_support_frames=8, tau_slp_hard=4.0, tau_ray_hard=1.5),
        )
        ev_si = ge_si.evaluate_pair(ta, tb_3_mid, overlap=True)
        self.assertFalse(ev_si.hard_reject)
        self.assertFalse(ev_si.fallback_to_a0)
        self.assertGreater(ev_si.geo_cost, 0.0)

        ge_sf = GeometryCostEvaluator(
            self.calibs,
            self.plane,
            GeometryCostConfig(mode="soft_full", min_support_frames=3, full_support_frames=8, tau_slp_hard=4.0, tau_ray_hard=1.5),
        )
        ev_sf = ge_sf.evaluate_pair(ta, tb_3_mid, overlap=True)
        self.assertFalse(ev_sf.hard_reject)
        self.assertFalse(ev_sf.fallback_to_a0)
        self.assertAlmostEqual(ev_sf.r_supp, 3.0 / 8.0, places=6)

    def test_frozen_yaml_single_source_and_json_tamper_isolation(self) -> None:
        frozen_yaml_src = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.yaml"
        frozen_json_src = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.json"
        frozen_sha_src = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.sha256"
        if not (frozen_yaml_src.is_file() and frozen_json_src.is_file() and frozen_sha_src.is_file()):
            self.skipTest("Frozen Stage 1 config files missing")

        e0, e1 = _unit_vec(8, 0), _unit_vec(8, 1)
        emb_a = e0
        emb_b_ok = (0.85 * e0 + np.sqrt(1 - 0.85 ** 2) * e1).astype(np.float32)
        emb_b_far = (0.95 * e0 + np.sqrt(1 - 0.95 ** 2) * e1).astype(np.float32)
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        ta = _project_tracklet("cam_23", 1, self.c1, self.plane, times, [(0.0, 0.0)] * 5, emb_a)
        tb_close = _project_tracklet("cam_24", 1, self.c2, self.plane, times, [(0.0, 0.0)] * 5, emb_b_ok)
        tb_far = _project_tracklet("cam_24", 2, self.c2, self.plane, times, [(5.0, 0.0)] * 5, emb_b_far)
        stitched = [ta, tb_close, tb_far]
        r2s = {t.tracklet_key: t.tracklet_key for t in stitched}
        stats_by_cam = {"cam_23": {}, "cam_24": {}}

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            td = Path(tmp_dir)
            tmp_yaml = td / "frozen.yaml"
            tmp_json = td / "frozen.json"
            tmp_sha = td / "frozen.sha256"
            shutil.copy2(frozen_yaml_src, tmp_yaml)
            shutil.copy2(frozen_json_src, tmp_json)
            shutil.copy2(frozen_sha_src, tmp_sha)

            # Save synthetic camera calibration JSONs? Reuse real cam calibrations? Instead patch load_calibration
            # so this test stays purely synthetic & fast without reading SCOUT frames.
            cams_yaml = td / "cams.yaml"
            cams_yaml.write_text(
                yaml.safe_dump(
                    {
                        "dataset": {"use_real_timestamps": False},
                        "cameras": [
                            {"id": "cam_23", "source_path": "dummy_23"},
                            {"id": "cam_24", "source_path": "dummy_24"},
                        ],
                        "topology": [
                            {
                                "from": "cam_23",
                                "to": "cam_24",
                                "overlap": True,
                                "t_min_sec": 0.0,
                                "t_max_sec": 5.0,
                                "bidirectional": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            fake_calibs = {"cam_23": self.c1, "cam_24": self.c2}

            def _fake_load_cal(_path: Path, camera_id: str) -> CameraCalibration:
                return fake_calibs[camera_id]

            # Build reference A0 identity file via pure A0 associator
            ref_res = CrossCameraAssociator(self.topo, similarity_threshold=0.65).associate(stitched)
            ref_gid = td / "ref_a0.json"
            ref_gid.write_text(
                json.dumps(
                    {
                        "total_identities": len(ref_res["identities"]),
                        "links": [lk.to_dict() for lk in ref_res["links"]],
                    }
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(s1_runner, "FROZEN_YAML", tmp_yaml),
                mock.patch.object(s1_runner, "FROZEN_JSON", tmp_json),
                mock.patch.object(s1_runner, "FROZEN_SHA", tmp_sha),
                mock.patch.object(s1_runner, "load_calibration", side_effect=_fake_load_cal),
            ):
                base_sum = s1_runner._run_split_comparison(
                    split_name="val",
                    stitched_trks=stitched,
                    raw_to_stitched=r2s,
                    cams_yaml=cams_yaml,
                    frame_range=(0, 4),
                    stats_by_cam=stats_by_cam,
                    ref_a0_gid_path=ref_gid,
                    out_root=td / "run_base",
                    gt_by_cam_override={"cam_23": {}, "cam_24": {}},
                )

                # (a) Mutate companion JSON with wildly different threshold, lambda_g, and methods
                bad_json_obj = json.loads(tmp_json.read_text(encoding="utf-8"))
                bad_json_obj["association"]["similarity_threshold"] = 0.99
                bad_json_obj["geometry_base_params"]["lambda_g"] = 99.0
                bad_json_obj["methods"] = {"a0": "none"}
                tmp_json.write_text(json.dumps(bad_json_obj), encoding="utf-8")

                mut_sum = s1_runner._run_split_comparison(
                    split_name="val",
                    stitched_trks=stitched,
                    raw_to_stitched=r2s,
                    cams_yaml=cams_yaml,
                    frame_range=(0, 4),
                    stats_by_cam=stats_by_cam,
                    ref_a0_gid_path=ref_gid,
                    out_root=td / "run_mut_json",
                    gt_by_cam_override={"cam_23": {}, "cam_24": {}},
                )
                def _strip_timing(rows: list[dict[str, object]]) -> list[dict[str, object]]:
                    return [{k: v for k, v in r.items() if k != "offline_association_replay_ms"} for r in rows]

                self.assertEqual(mut_sum["methods_executed"], base_sum["methods_executed"])
                self.assertEqual(_strip_timing(mut_sum["rows"]), _strip_timing(base_sum["rows"]))
                for m_name in base_sum["methods_executed"]:
                    c_base = json.loads((td / "run_base" / m_name / "candidate_audit.json").read_text(encoding="utf-8"))
                    c_mut = json.loads((td / "run_mut_json" / m_name / "candidate_audit.json").read_text(encoding="utf-8"))
                    self.assertEqual(c_mut["candidates"], c_base["candidates"], m_name)

                # (b) Corrupt companion JSON with invalid syntax -> must still be ignored
                tmp_json.write_text("{broken json!!!", encoding="utf-8")
                corrupt_sum = s1_runner._run_split_comparison(
                    split_name="val",
                    stitched_trks=stitched,
                    raw_to_stitched=r2s,
                    cams_yaml=cams_yaml,
                    frame_range=(0, 4),
                    stats_by_cam=stats_by_cam,
                    ref_a0_gid_path=ref_gid,
                    out_root=td / "run_corrupt_json",
                    gt_by_cam_override={"cam_23": {}, "cam_24": {}},
                )
                self.assertEqual(_strip_timing(corrupt_sum["rows"]), _strip_timing(base_sum["rows"]))

                # (c) Tamper YAML without updating .sha256 -> must abort immediately
                tmp_yaml.write_text(tmp_yaml.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    s1_runner.load_verified_frozen_params(tmp_yaml, tmp_sha)
                with self.assertRaises(ValueError):
                    s1_runner._run_split_comparison(
                        split_name="val",
                        stitched_trks=stitched,
                        raw_to_stitched=r2s,
                        cams_yaml=cams_yaml,
                        frame_range=(0, 4),
                        stats_by_cam=stats_by_cam,
                        ref_a0_gid_path=ref_gid,
                        out_root=td / "run_bad_yaml",
                        gt_by_cam_override={"cam_23": {}, "cam_24": {}},
                    )
                self.assertFalse((td / "run_bad_yaml").exists())

                # (d) Update YAML & matching SHA256 -> methods and thresholds from YAML actually take effect
                cfg_custom = yaml.safe_load(frozen_yaml_src.read_text(encoding="utf-8"))
                cfg_custom["plane"] = self.plane.to_dict()
                cfg_custom["methods"] = {"a0": "none", "a2": "soft_fixed"}
                cfg_custom["association"]["similarity_threshold"] = 0.92
                tmp_yaml.write_text(yaml.safe_dump(cfg_custom, sort_keys=False), encoding="utf-8")
                new_sha = hashlib.sha256(tmp_yaml.read_bytes()).hexdigest()
                tmp_sha.write_text(f"{new_sha}  {tmp_yaml.name}\n", encoding="utf-8")

                custom_sum = s1_runner._run_split_comparison(
                    split_name="val",
                    stitched_trks=stitched,
                    raw_to_stitched=r2s,
                    cams_yaml=cams_yaml,
                    frame_range=(0, 4),
                    stats_by_cam=stats_by_cam,
                    ref_a0_gid_path=ref_gid,
                    out_root=td / "run_custom_yaml",
                    gt_by_cam_override={"cam_23": {}, "cam_24": {}},
                )
                self.assertEqual(custom_sum["methods_executed"], ["a0", "a2"])
                # Under sim_thresh=0.92, only far pair (cos=0.95) passes app gate; a2 hard-rejects it -> 0 links
                row_map = {r["method"]: r for r in custom_sum["rows"]}
                self.assertEqual(row_map["a0"]["links_count"], 1)
                self.assertEqual(row_map["a2"]["links_count"], 0)
                self.assertEqual(row_map["a2"]["hard_rejected_geo"], 1)

    def test_out_subdir_path_safety_and_overwrite_protection(self) -> None:
        for bad in ("", " ", " qa", ".", "..", "../escape", "a/b", "a\\b", "C:\\bad", "/abs", "CON", "nul.txt", "qa r2"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                s1_runner._validate_out_subdir(bad)
        self.assertEqual(s1_runner._validate_out_subdir("qa_r2"), "qa_r2")
        self.assertEqual(s1_runner._validate_out_subdir("r2.1-test"), "r2.1-test")
        self.assertIsNone(s1_runner._validate_out_subdir(None))

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            td = Path(tmp_dir)
            fake_stage1 = td / "stage1"
            fake_cfg = fake_stage1 / "configs"
            fake_cal = fake_stage1 / "calibration"
            fake_logs = fake_stage1 / "logs"
            fake_sup = fake_stage1 / "blind_review_supplement"
            for d in (fake_cfg, fake_cal, fake_logs, fake_sup):
                d.mkdir(parents=True, exist_ok=True)
            (fake_cfg / "frozen_stage1_params.yaml").write_text("x: 1\n", encoding="utf-8")
            with (
                mock.patch.object(s1_runner, "FROZEN_YAML", fake_cfg / "frozen_stage1_params.yaml"),
                mock.patch.object(s1_runner, "FROZEN_JSON", fake_cfg / "frozen_stage1_params.json"),
                mock.patch.object(s1_runner, "FROZEN_SHA", fake_cfg / "frozen_stage1_params.sha256"),
                mock.patch.object(s1_runner, "CAL_OUT_DIR", fake_cal),
            ):
                with self.assertRaises(FileExistsError):
                    s1_runner.step_calibrate_val()

            # Existing output subdir must trigger FileExistsError before writing
            existing_run = fake_stage1 / "runs" / "val" / "qa_r2"
            existing_run.mkdir(parents=True, exist_ok=True)
            frozen_yaml_src = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.yaml"
            frozen_sha_src = PROJECT_ROOT / "experiments" / "geo_stage1" / "configs" / "frozen_stage1_params.sha256"
            if frozen_yaml_src.is_file() and frozen_sha_src.is_file():
                with (
                    mock.patch.object(s1_runner, "STAGE1_DIR", fake_stage1),
                    mock.patch.object(s1_runner, "LOGS_DIR", fake_logs),
                ):
                    with self.assertRaises(FileExistsError):
                        s1_runner.step_run_val(out_subdir="qa_r2")

            # Existing blind-gap audit file must trigger FileExistsError
            (fake_sup / "coverage_audit_qa_r2.json").write_text("{}", encoding="utf-8")
            if frozen_yaml_src.is_file() and frozen_sha_src.is_file():
                with (
                    mock.patch.object(s1_runner, "STAGE1_DIR", fake_stage1),
                    mock.patch.object(s1_runner, "LOGS_DIR", fake_logs),
                ):
                    with self.assertRaises(FileExistsError):
                        s1_runner.step_check_blind_gap(out_subdir="qa_r2")


if __name__ == "__main__":
    unittest.main()
