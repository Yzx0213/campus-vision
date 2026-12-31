"""Acceptance tests for M4 cross-camera Hungarian assignment, topology split, and temporal priors."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()

from src.association.cross_camera import CrossCameraAssociator
from src.association.topology import CameraTopology, TopologyEdge
from src.data_manager.schemas import Tracklet, TrackObservation
from src.data_manager.video_loader import load_cameras_config


def _unit_vec(dims: int, idx: int) -> np.ndarray:
    v = np.zeros(dims, dtype=np.float32)
    v[idx] = 1.0
    return v


def _blend_vec(a: np.ndarray, b: np.ndarray, cos_with_a: float) -> np.ndarray:
    """Return unit vector with exact dot(v, a) == cos_with_a when a perp b."""
    sin_part = float(np.sqrt(max(0.0, 1.0 - cos_with_a * cos_with_a)))
    v = cos_with_a * a + sin_part * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_tracklet(
    cam: str,
    tid: int,
    start_t: float,
    end_t: float,
    emb: np.ndarray | None,
) -> Tracklet:
    obs = [
        TrackObservation(frame_idx=0, timestamp_sec=float(start_t), bbox_xyxy=(100.0, 100.0, 150.0, 220.0), conf=0.9),
        TrackObservation(frame_idx=5, timestamp_sec=float(end_t), bbox_xyxy=(110.0, 100.0, 160.0, 220.0), conf=0.9),
    ]
    return Tracklet(camera_id=cam, local_track_id=tid, observations=obs, embedding=emb, quality_score=0.9)


class TestPreGatedHungarianAssignment(unittest.TestCase):
    def setUp(self) -> None:
        self.topo = CameraTopology(
            edges=[TopologyEdge(src_cam="cam_A", dst_cam="cam_B", overlap=False, t_min_sec=0.0, t_max_sec=30.0)],
            use_topology=True,
        )

    def test_2x2_optimal_over_greedy(self) -> None:
        # Matrix:
        #   A1-B1 = 0.90, A1-B2 = 0.85
        #   A2-B1 = 0.80, A2-B2 = 0.50 (below threshold 0.65!)
        # Greedy picks A1-B1 (0.90) leaving A2-B2 (infeasible/below thresh -> 1 link, total sim=0.90).
        # Optimal Hungarian picks A1-B2 (0.85) + A2-B1 (0.80) -> 2 valid links!
        e1, e2, e3 = _unit_vec(8, 0), _unit_vec(8, 1), _unit_vec(8, 2)
        a1 = e1
        b1 = _blend_vec(e1, e2, 0.90)
        b2 = _blend_vec(e1, e3, 0.85)
        # Make A2 have sim 0.80 with b1 and < 0.65 with b2 by aligning along e2 + small e1
        # Wait: dot(a2, b1) = 0.90 * a2[0] + sqrt(1-0.81)*a2[1]
        # Let a2 = 0.2 * e1 + 0.9798 * e2 -> dot(a2, b1) = 0.18 + 0.4359*0.9798 = 0.607 (too low).
        # Construct exact 2D subspace in (e1, e2, e3, e4) where b1=(1,0,0,0), b2=(0,1,0,0):
        #Wait: a1 has dot(a1,b1)=0.90, dot(a1,b2)=0.85? Since b1,b2 can share e1 component:
        b1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        b2 = np.array([0.55, float(np.sqrt(1 - 0.55**2)), 0.0, 0.0], dtype=np.float32)
        # Choose a1 = [0.90, s_y, 0, s_z] -> dot(a1, b1) = 0.90; solve 0.90*0.55 + s_y*sqrt(1-0.55^2) = 0.85
        s_y = (0.85 - 0.90 * 0.55) / float(np.sqrt(1 - 0.55**2))
        s_z = float(np.sqrt(max(0.0, 1.0 - 0.90**2 - s_y**2)))
        a1 = np.array([0.90, s_y, s_z, 0.0], dtype=np.float32)
        # Choose a2 = [0.80, -0.30, 0.0, rest] -> dot(a2, b1)=0.80, dot(a2, b2)=0.80*0.55 - 0.30*0.835 = 0.189 < 0.65
        a2_w = float(np.sqrt(max(0.0, 1.0 - 0.80**2 - 0.30**2)))
        a2 = np.array([0.80, -0.30, 0.0, a2_w], dtype=np.float32)

        trks = [
            _make_tracklet("cam_A", 1, 0.0, 2.0, a1),
            _make_tracklet("cam_A", 2, 0.0, 2.0, a2),
            _make_tracklet("cam_B", 1, 5.0, 7.0, b1),
            _make_tracklet("cam_B", 2, 5.0, 7.0, b2),
        ]

        assoc_hung = CrossCameraAssociator(self.topo, similarity_threshold=0.65, use_hungarian=True, assignment_mode="pre_gated_dummy")
        res_h = assoc_hung.associate(trks)
        pairs_h = {(lnk.src_key, lnk.dst_key) for lnk in res_h["links"]}
        self.assertEqual(pairs_h, {("cam_A:T1", "cam_B:T2"), ("cam_A:T2", "cam_B:T1")})

        assoc_greedy = CrossCameraAssociator(self.topo, similarity_threshold=0.65, use_hungarian=False, assignment_mode="pre_gated_dummy")
        res_g = assoc_greedy.associate(trks)
        pairs_g = {(lnk.src_key, lnk.dst_key) for lnk in res_g["links"]}
        self.assertEqual(pairs_g, {("cam_A:T1", "cam_B:T1")})

    def test_single_valid_edge_not_forced_full_assignment(self) -> None:
        # 2x2 where ONLY (A1, B1) is >= threshold (0.85), all other pairs <= 0.2
        e0, e1, e2, e3 = (_unit_vec(4, i) for i in range(4))
        trks = [
            _make_tracklet("cam_A", 1, 0.0, 2.0, e0),
            _make_tracklet("cam_A", 2, 0.0, 2.0, e2),
            _make_tracklet("cam_B", 1, 5.0, 7.0, _blend_vec(e0, e1, 0.85)),
            _make_tracklet("cam_B", 2, 5.0, 7.0, e3),
        ]
        assoc = CrossCameraAssociator(self.topo, similarity_threshold=0.65, assignment_mode="pre_gated_dummy")
        res = assoc.associate(trks)
        self.assertEqual(len(res["links"]), 1)
        self.assertEqual((res["links"][0].src_key, res["links"][0].dst_key), ("cam_A:T1", "cam_B:T1"))

    def test_all_below_threshold_returns_zero_links(self) -> None:
        trks = [
            _make_tracklet("cam_A", 1, 0.0, 2.0, _unit_vec(4, 0)),
            _make_tracklet("cam_A", 2, 0.0, 2.0, _unit_vec(4, 1)),
            _make_tracklet("cam_B", 1, 5.0, 7.0, _unit_vec(4, 2)),
            _make_tracklet("cam_B", 2, 5.0, 7.0, _unit_vec(4, 3)),
        ]
        assoc = CrossCameraAssociator(self.topo, similarity_threshold=0.65, assignment_mode="pre_gated_dummy")
        res = assoc.associate(trks)
        self.assertEqual(res["links"], [])
        self.assertEqual(len(res["rejected_candidates"]), 4)
        self.assertTrue(all(r["reason"] == "below_sim_threshold" for r in res["rejected_candidates"]))

    def test_non_square_2x4_and_4x2_strict_one_to_one(self) -> None:
        e0, e1, e2, e3 = (_unit_vec(6, i) for i in range(4))
        a_list = [
            _make_tracklet("cam_A", 1, 0.0, 2.0, e0),
            _make_tracklet("cam_A", 2, 0.0, 2.0, e1),
        ]
        b_list = [
            _make_tracklet("cam_B", 1, 5.0, 7.0, _blend_vec(e0, e2, 0.92)),
            _make_tracklet("cam_B", 2, 5.0, 7.0, _blend_vec(e1, e3, 0.88)),
            _make_tracklet("cam_B", 3, 5.0, 7.0, _blend_vec(e0, e3, 0.70)),
            _make_tracklet("cam_B", 4, 5.0, 7.0, _unit_vec(6, 4)),
        ]
        assoc = CrossCameraAssociator(self.topo, similarity_threshold=0.65, assignment_mode="pre_gated_dummy")

        # 2x4
        res_2x4 = assoc.associate(a_list + b_list)
        self.assertEqual(len(res_2x4["links"]), 2)
        self.assertEqual(len({l.src_key for l in res_2x4["links"]}), 2)
        self.assertEqual(len({l.dst_key for l in res_2x4["links"]}), 2)
        self.assertEqual({(l.src_key, l.dst_key) for l in res_2x4["links"]}, {("cam_A:T1", "cam_B:T1"), ("cam_A:T2", "cam_B:T2")})

        # 4x2 (swap camera roles)
        a4 = [_make_tracklet("cam_A", t.local_track_id, 0.0, 2.0, t.embedding) for t in b_list]
        b2 = [_make_tracklet("cam_B", t.local_track_id, 5.0, 7.0, t.embedding) for t in a_list]
        res_4x2 = assoc.associate(a4 + b2)
        self.assertEqual(len(res_4x2["links"]), 2)
        self.assertEqual(len({l.src_key for l in res_4x2["links"]}), 2)
        self.assertEqual(len({l.dst_key for l in res_4x2["links"]}), 2)
        self.assertEqual({(l.src_key, l.dst_key) for l in res_4x2["links"]}, {("cam_A:T1", "cam_B:T1"), ("cam_A:T2", "cam_B:T2")})

    def test_high_sim_not_displaced_by_low_sim_and_legacy_contrast(self) -> None:
        # Scenario proving legacy_forced bug vs pre_gated_dummy fix:
        # Suppose A1-B1 = 0.80, A1-B2 = 0.78, A2-B1 = 0.40 (below threshold 0.65!), A2-B2 = infeasible (dt < 0).
        # In legacy_forced: cost(A2, B1)=0.60, cost(A2, B2)=1e6 -> Hungarian matches A1-B2 (0.78) + A2-B1 (0.40, later dropped),
        # displacing the higher-sim A1-B1 (0.80) match because of the below-threshold A2-B1!
        # In pre_gated_dummy: A2-B1 is gated out BEFORE solver, so A1-B1 (0.80) is preserved!
        e0, e1, e2, e3 = (_unit_vec(4, i) for i in range(4))
        b1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        b2 = np.array([0.65, float(np.sqrt(1 - 0.65**2)), 0.0, 0.0], dtype=np.float32)
        sy = (0.78 - 0.80 * 0.65) / float(np.sqrt(1 - 0.65**2))
        sz = float(np.sqrt(max(0.0, 1.0 - 0.80**2 - sy**2)))
        a1 = np.array([0.80, sy, sz, 0.0], dtype=np.float32)
        a2 = np.array([0.40, 0.0, 0.0, float(np.sqrt(1 - 0.40**2))], dtype=np.float32)

        trks = [
            _make_tracklet("cam_A", 1, 0.0, 2.0, a1),
            _make_tracklet("cam_A", 2, 10.0, 12.0, a2),
            _make_tracklet("cam_B", 1, 15.0, 17.0, b1),  # dt from A2=3s (feasible), dt from A1=13s (feasible)
            _make_tracklet("cam_B", 2, 5.0, 7.0, b2),    # dt from A2=-7s (infeasible!), dt from A1=3s (feasible)
        ]

        res_legacy = CrossCameraAssociator(self.topo, similarity_threshold=0.65, assignment_mode="legacy_forced").associate(trks)
        res_fixed = CrossCameraAssociator(self.topo, similarity_threshold=0.65, assignment_mode="pre_gated_dummy").associate(trks)

        self.assertEqual([(l.src_key, l.dst_key) for l in res_legacy["links"]], [("cam_A:T1", "cam_B:T2")])
        self.assertEqual([(l.src_key, l.dst_key) for l in res_fixed["links"]], [("cam_A:T1", "cam_B:T1")])
        self.assertAlmostEqual(res_fixed["links"][0].cosine_sim, 0.80, places=4)


class TestTopologyOverlapSplitAndSoftPrior(unittest.TestCase):
    def test_overlap_true_rejects_5s_apart_tracks_and_non_overlap_directed(self) -> None:
        topo = CameraTopology(
            edges=[
                TopologyEdge(src_cam="cam_23", dst_cam="cam_24", overlap=True, t_min_sec=0.0, t_max_sec=5.0),
                TopologyEdge(src_cam="cam_12", dst_cam="cam_15", overlap=False, t_min_sec=2.0, t_max_sec=15.0),
            ],
            use_topology=True,
            min_overlap_sec=0.0,
            sync_tolerance_sec=0.5,
        )

        # Overlapping pair: actual overlap -> feasible
        t23_a = _make_tracklet("cam_23", 1, 10.0, 15.0, None)
        t24_ov = _make_tracklet("cam_24", 1, 12.0, 18.0, None)
        ok_ov, _, is_ov, _ = topo.evaluate_pair(t23_a, t24_ov)
        self.assertTrue(ok_ov)
        self.assertTrue(is_ov)

        # Overlapping edge: 5s apart -> MUST be rejected despite t_max_sec=5.0!
        t24_far = _make_tracklet("cam_24", 2, 20.0, 25.0, None)
        ok_far, gap_far, is_ov_far, _ = topo.evaluate_pair(t23_a, t24_far)
        self.assertFalse(ok_far)
        self.assertTrue(is_ov_far)
        self.assertAlmostEqual(gap_far, 5.0, places=4)

        # Non-overlapping edge: dt in [2.0, 15.0] -> feasible; dt=0.5 -> rejected
        t12 = _make_tracklet("cam_12", 1, 0.0, 5.0, None)
        t15_ok = _make_tracklet("cam_15", 1, 9.0, 14.0, None)
        t15_bad = _make_tracklet("cam_15", 2, 5.5, 9.0, None)
        self.assertTrue(topo.evaluate_pair(t12, t15_ok)[0])
        self.assertFalse(topo.evaluate_pair(t12, t15_bad)[0])

    def test_val_soft_temporal_prior_breaks_tie_via_joint_cost(self) -> None:
        topo = CameraTopology(
            edges=[TopologyEdge(src_cam="cam_A", dst_cam="cam_B", overlap=False, t_min_sec=0.0, t_max_sec=30.0)],
            use_topology=True,
        )
        priors = topo.fit_temporal_priors(
            {("cam_A", "cam_B"): [9.5, 10.0, 10.5, 10.0]},
            sigma_min=2.0,
            min_samples=3,
        )
        self.assertFalse(priors[("cam_A", "cam_B")]["prior_fallback"])
        self.assertAlmostEqual(priors[("cam_A", "cam_B")]["mu"], 10.0, places=4)
        self.assertAlmostEqual(priors[("cam_A", "cam_B")]["sigma"], 2.0, places=4)

        # A1 identical sim (0.85) to both B1 (dt=10.0s, prior=1.0) and B2 (dt=24.0s, prior<<1)
        e0 = _unit_vec(4, 0)
        e1 = _unit_vec(4, 1)
        e2 = _unit_vec(4, 2)
        a1 = _make_tracklet("cam_A", 1, 0.0, 5.0, e0)
        b1 = _make_tracklet("cam_B", 1, 15.0, 20.0, _blend_vec(e0, e1, 0.85))  # dt=10.0s
        b2 = _make_tracklet("cam_B", 2, 29.0, 34.0, _blend_vec(e0, e2, 0.85))  # dt=24.0s

        assoc = CrossCameraAssociator(
            topology=topo,
            similarity_threshold=0.65,
            assignment_mode="pre_gated_dummy",
            temporal_prior_weight=0.25,
        )
        res = assoc.associate([a1, b1, b2])
        self.assertEqual(len(res["links"]), 1)
        lnk = res["links"][0]
        self.assertEqual(lnk.dst_key, "cam_B:T1")
        self.assertAlmostEqual(lnk.temporal_prior, 1.0, places=5)
        self.assertAlmostEqual(lnk.joint_cost, 1.0 - lnk.cosine_sim, places=4)


class TestReadOnlyScoutEmbeddingsComparison(unittest.TestCase):
    def _run_readonly_scout_pair(self, out_subdir: str, cam_cfg_rel: str) -> None:
        out_dir = PROJECT_ROOT / "outputs" / out_subdir
        npz_path = out_dir / "phase2_association" / "tracklet_embeddings.npz"
        p1_dir = out_dir / "phase1_tracking"
        cfg_path = PROJECT_ROOT / cam_cfg_rel
        if not npz_path.is_file() or not p1_dir.is_dir() or not cfg_path.is_file():
            self.skipTest(f"Pre-audit read-only outputs missing for {out_subdir}")

        _, specs, edges = load_cameras_config(cfg_path)
        npz = np.load(npz_path)
        keys = [str(k) for k in npz["tracklet_keys"].tolist()]
        embs = npz["embeddings"]
        emb_map = {k: embs[i] for i, k in enumerate(keys)}

        tracklets: list[Tracklet] = []
        for spec in specs:
            tracks_json = p1_dir / f"tracks_{spec.camera_id}.json"
            payload = json.loads(tracks_json.read_text(encoding="utf-8"))
            for t in payload["tracklets"]:
                tkey = t["tracklet_key"]
                obs = [
                    TrackObservation(
                        frame_idx=int(o["frame_idx"]),
                        timestamp_sec=float(o["timestamp_sec"]),
                        bbox_xyxy=tuple(float(v) for v in o["bbox_xyxy"]),
                        conf=float(o["conf"]),
                    )
                    for o in t["observations"]
                ]
                tracklets.append(
                    Tracklet(
                        camera_id=spec.camera_id,
                        local_track_id=int(t["local_track_id"]),
                        observations=obs,
                        embedding=emb_map.get(tkey),
                        quality_score=float(t.get("quality_score", 0.0)),
                    )
                )

        topo = CameraTopology(edges=edges, use_topology=True)
        res_legacy = CrossCameraAssociator(topo, similarity_threshold=0.65, assignment_mode="legacy_forced").associate(tracklets)
        res_fixed = CrossCameraAssociator(topo, similarity_threshold=0.65, assignment_mode="pre_gated_dummy").associate(tracklets)

        self.assertGreaterEqual(len(res_fixed["links"]), len(res_legacy["links"]))
        trk_by_key = {t.tracklet_key: t for t in tracklets}
        for lnk in res_fixed["links"]:
            self.assertGreaterEqual(lnk.cosine_sim, 0.65)
            feasible, _, _, _ = topo.evaluate_pair(trk_by_key[lnk.src_key], trk_by_key[lnk.dst_key])
            self.assertTrue(feasible)

    def test_scout_corridor_readonly_comparison(self) -> None:
        self._run_readonly_scout_pair("scout_corridor_cam12_15", "configs/scout_corridor_cam12_15.yaml")

    def test_scout_plaza_readonly_comparison(self) -> None:
        self._run_readonly_scout_pair("scout_plaza_cam23_24", "configs/scout_plaza_cam23_24.yaml")


if __name__ == "__main__":
    unittest.main()
