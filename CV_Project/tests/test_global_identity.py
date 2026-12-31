"""Acceptance tests for M4 same-camera stitching and multi-camera transitive global identity consistency."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.association.cross_camera import CrossCameraAssociator, export_association_results
from src.association.stitching import (
    build_stitching_provenance,
    resolve_stitching_provenance,
    stitch_same_camera_tracklets,
    stitch_same_camera_tracklets_with_map,
)
from src.association.topology import CameraTopology, TopologyEdge
from src.data_manager.schemas import Tracklet, TrackObservation
from src.data_manager.video_loader import load_cameras_config
from src.pipeline import run_pipeline


def _unit_vec(dims: int, idx: int) -> np.ndarray:
    v = np.zeros(dims, dtype=np.float32)
    v[idx] = 1.0
    return v


def _make_obs_seq(
    start_f: int,
    end_f: int,
    fps: float = 10.0,
    x0: float = 100.0,
    y0: float = 100.0,
    w: float = 50.0,
    h: float = 120.0,
    dx_per_frame: float = 2.0,
    t_offset: float = 0.0,
) -> list[TrackObservation]:
    obs: list[TrackObservation] = []
    for i, f in enumerate(range(start_f, end_f + 1)):
        x1 = x0 + i * dx_per_frame
        obs.append(
            TrackObservation(
                frame_idx=f,
                timestamp_sec=t_offset + f / fps,
                bbox_xyxy=(x1, y0, x1 + w, y0 + h),
                conf=0.9,
            )
        )
    return obs


def _make_timed_tracklet(
    cam: str,
    tid: int,
    start_t: float,
    end_t: float,
    emb: np.ndarray,
    start_f: int = 0,
    end_f: int = 10,
) -> Tracklet:
    obs = [
        TrackObservation(frame_idx=start_f, timestamp_sec=float(start_t), bbox_xyxy=(100.0, 100.0, 150.0, 220.0), conf=0.9),
        TrackObservation(frame_idx=end_f, timestamp_sec=float(end_t), bbox_xyxy=(110.0, 100.0, 160.0, 220.0), conf=0.9),
    ]
    return Tracklet(camera_id=cam, local_track_id=tid, observations=obs, embedding=emb, quality_score=0.9)


class TestSameCameraStitching(unittest.TestCase):
    def test_overlapping_same_camera_tracklets_never_merge(self) -> None:
        emb = _unit_vec(8, 0)
        t1 = Tracklet(camera_id="cam_12", local_track_id=1, observations=_make_obs_seq(0, 20), embedding=emb.copy(), quality_score=0.9)
        t2 = Tracklet(camera_id="cam_12", local_track_id=2, observations=_make_obs_seq(15, 35, x0=200.0), embedding=emb.copy(), quality_score=0.9)

        stitched = stitch_same_camera_tracklets([t1, t2], max_gap_sec=5.0, min_sim=0.70)
        self.assertEqual(len(stitched), 2)
        self.assertEqual([t.local_track_id for t in stitched], [1, 2])

    def test_broken_non_overlapping_track_merges_and_repools_unit_norm(self) -> None:
        e0 = _unit_vec(8, 0)
        e1 = _unit_vec(8, 1)
        emb_a = (0.95 * e0 + 0.312 * e1).astype(np.float32)
        emb_b = (0.96 * e0 + 0.280 * e1).astype(np.float32)
        emb_imp = _unit_vec(8, 2)  # Different person

        t1 = Tracklet(
            camera_id="cam_12",
            local_track_id=3,
            observations=_make_obs_seq(0, 10, x0=100.0),  # ends frame 10 (t=1.0s) at x0=120
            embedding=emb_a,
            quality_score=0.8,
        )
        t2 = Tracklet(
            camera_id="cam_12",
            local_track_id=7,
            observations=_make_obs_seq(20, 30, x0=140.0),  # starts frame 20 (t=2.0s, gap=1.0s, dist=20px -> 20px/s)
            embedding=emb_b,
            quality_score=0.9,
        )
        t_other = Tracklet(
            camera_id="cam_12",
            local_track_id=9,
            observations=_make_obs_seq(20, 30, x0=145.0),
            embedding=emb_imp,
            quality_score=0.9,
        )

        stitched = stitch_same_camera_tracklets([t2, t_other, t1], max_gap_sec=5.0, min_sim=0.70, max_speed_px_per_sec=450.0)
        self.assertEqual(len(stitched), 2)
        merged = next(t for t in stitched if t.local_track_id == 3)
        self.assertEqual(merged.num_obs, 22)
        self.assertEqual([o.frame_idx for o in merged.observations], sorted(o.frame_idx for o in merged.observations))
        self.assertAlmostEqual(float(np.linalg.norm(merged.embedding)), 1.0, places=5)

    def test_multi_track_competition_one_to_one(self) -> None:
        e0, e1, e2 = _unit_vec(8, 0), _unit_vec(8, 1), _unit_vec(8, 2)
        # Two tracklets end at t=1.0s; two successors start at t=2.0s
        a1 = Tracklet("cam_12", 1, _make_obs_seq(0, 10, x0=100.0), embedding=e0, quality_score=0.9)
        a2 = Tracklet("cam_12", 2, _make_obs_seq(0, 10, x0=300.0), embedding=e1, quality_score=0.9)
        b1 = Tracklet("cam_12", 3, _make_obs_seq(20, 30, x0=130.0), embedding=(0.98 * e0 + 0.199 * e2).astype(np.float32), quality_score=0.9)
        b2 = Tracklet("cam_12", 4, _make_obs_seq(20, 30, x0=330.0), embedding=(0.98 * e1 + 0.199 * e2).astype(np.float32), quality_score=0.9)

        stitched = stitch_same_camera_tracklets([a1, a2, b1, b2], max_gap_sec=5.0, min_sim=0.70)
        self.assertEqual(len(stitched), 2)
        self.assertEqual({t.local_track_id for t in stitched}, {1, 2})


class TestGlobalTransitiveConsistency(unittest.TestCase):
    def test_2cam_synthetic_blocks_same_camera_transitive_collision(self) -> None:
        topo = CameraTopology(
            edges=[TopologyEdge(src_cam="cam_A", dst_cam="cam_B", overlap=False, t_min_sec=0.0, t_max_sec=30.0)],
            use_topology=True,
        )
        # Create cam_A:T1 [0,2], cam_A:T2 [1,3] (overlapping!), cam_B:T1 [5,7], cam_B:T2 [6,8]
        #Wait: cross-cam Hungarian allows 1-to-1 per pair, so how can cam_A:T1, cam_B:T1, cam_A:T2 connect?
        # Introduce a 3rd camera C or check _can_merge_components via 3 cameras A-B-C where A:T1 <-> B:T1 (0.95) and B:T1 <-> C:T1 (0.90) and C:T1 <-> A:T2 (0.85)!
        topo3 = CameraTopology(
            edges=[
                TopologyEdge("cam_A", "cam_B", overlap=False, t_min_sec=0.0, t_max_sec=30.0),
                TopologyEdge("cam_B", "cam_C", overlap=False, t_min_sec=0.0, t_max_sec=30.0),
                TopologyEdge("cam_A", "cam_C", overlap=False, t_min_sec=0.0, t_max_sec=30.0),
            ],
            use_topology=True,
        )
        e0 = _unit_vec(8, 0)
        ta1 = _make_timed_tracklet("cam_A", 1, 0.0, 4.0, e0)
        ta2 = _make_timed_tracklet("cam_A", 2, 1.0, 5.0, e0)  # overlaps ta1 on cam_A!
        tb1 = _make_timed_tracklet("cam_B", 1, 6.0, 8.0, e0)
        tc1 = _make_timed_tracklet("cam_C", 1, 10.0, 12.0, e0)

        assoc = CrossCameraAssociator(topo3, similarity_threshold=0.65, transitive_consistency_check=True)
        res = assoc.associate([ta1, ta2, tb1, tc1])

        # cam_A:T1 and cam_A:T2 MUST NEVER end up in the same GlobalIdentity!
        for gid in res["identities"]:
            cams = [k.split(":")[0] for k in gid.tracklet_keys]
            self.assertEqual(len(cams), len(set(cams)), msg=f"Same-camera collision in {gid.tracklet_keys}")

    def test_scout_3cam_19_23_24_transitive_merge_and_conflict(self) -> None:
        cfg_path = PROJECT_ROOT / "configs" / "scout_3cam_19_23_24.yaml"
        _, _, edges = load_cameras_config(cfg_path)
        topo = CameraTopology(edges=edges, use_topology=True, min_overlap_sec=0.0, sync_tolerance_sec=0.5)

        # Verify shortest-path bounds for cam_19 -> cam_23 = (4.5, 37.0)
        bounds_19_23 = topo.compute_shortest_path_bounds("cam_19", "cam_23")
        self.assertIsNotNone(bounds_19_23)
        self.assertAlmostEqual(bounds_19_23[0], 4.5, places=4)
        self.assertAlmostEqual(bounds_19_23[1], 37.0, places=4)

        e_valid = _unit_vec(8, 0)
        e_conflict = _unit_vec(8, 1)

        # Case 1: Valid A->B->C path (cam_19 -> cam_24 <-> cam_23) merges into one Anon-XXX
        # cam_19:T1 ends at 10s; cam_24:T1 [20, 26]s (dt_19_24=10 in [5,32]); cam_23:T1 [22, 28]s (overlaps 24, dt_19_23=12 in [4.5, 37.0])
        t19_ok = _make_timed_tracklet("cam_19", 1, 5.0, 10.0, e_valid)
        t24_ok = _make_timed_tracklet("cam_24", 1, 20.0, 26.0, e_valid)
        t23_ok = _make_timed_tracklet("cam_23", 1, 22.0, 28.0, e_valid)

        assoc = CrossCameraAssociator(topo, similarity_threshold=0.65, transitive_consistency_check=True)
        res_ok = assoc.associate([t19_ok, t24_ok, t23_ok])
        self.assertEqual(len(res_ok["identities"]), 1)
        self.assertEqual(res_ok["identities"][0].cameras, ["cam_19", "cam_23", "cam_24"])
        self.assertEqual(res_ok["identities"][0].match_status, "matched_cross_camera")

        # Case 2: Conflicting cam_19 vs cam_23 timing blocked with reason="global_conflict"
        # cam_19:T2 [5, 10]s -> cam_24:T2 [20, 62]s (dt=10 in [5, 32], feasible!)
        # cam_24:T2 [20, 62]s <-> cam_23:T2 [60, 66]s (overlap=2s, feasible!)
        # BUT cam_19:T2 vs cam_23:T2 has dt = 60 - 10 = 50s > 37.0s (violates shortest-path bounds (4.5, 37.0))!
        t19_bad = _make_timed_tracklet("cam_19", 2, 5.0, 10.0, e_conflict)
        t24_bad = _make_timed_tracklet("cam_24", 2, 20.0, 62.0, e_conflict)
        t23_bad = _make_timed_tracklet("cam_23", 2, 60.0, 66.0, e_conflict)

        res_bad = assoc.associate([t19_bad, t24_bad, t23_bad])
        conflicts = [r for r in res_bad["rejected_candidates"] if r["reason"] == "global_conflict"]
        self.assertGreaterEqual(len(conflicts), 1)
        for gid in res_bad["identities"]:
            self.assertFalse(
                {"cam_19:T2", "cam_23:T2"}.issubset(set(gid.tracklet_keys)),
                msg=f"Conflicting pair merged into {gid.tracklet_keys}",
            )


class TestPipelineStitchingAndTemporalPriorRegression(unittest.TestCase):
    def test_run_pipeline_stitching_temporal_prior_and_summary_sync(self) -> None:
        base_cfg = PROJECT_ROOT / "configs" / "base_config.yaml"
        demo_cfg = PROJECT_ROOT / "configs" / "demo_cameras.yaml"
        demo_v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        demo_v2 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_02.mp4"
        if not (base_cfg.is_file() and demo_cfg.is_file() and demo_v1.is_file() and demo_v2.is_file()):
            self.skipTest("Pipeline configs or synthetic_demo videos missing")

        priors = {
            ("cam_01", "cam_02"): {
                "mu": 4.0,
                "sigma": 2.0,
                "n": 5,
                "prior_fallback": False,
            }
        }
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            out_dir = Path(tmp_dir) / "pipeline_stitch_prior_reg"
            # 80 frames captures cam_01:T1 (frames 6..50) -> cam_02:T2 (frames 66..79) at dt=1.6s != mu=4.0s
            summary = run_pipeline(
                base_config_path=base_cfg,
                cameras_config_path=demo_cfg,
                out_dir=out_dir,
                save_video=False,
                max_frames=80,
                retain_raw_crops=False,
                enable_same_cam_stitching=True,
                temporal_prior_weight=0.10,
                temporal_priors=priors,
                run_analytics=True,
            )

            p2_dir = out_dir / "phase2_association"
            raw_npz_path = p2_dir / "raw_tracklet_embeddings.npz"
            stitched_npz_path = p2_dir / "tracklet_embeddings.npz"
            self.assertTrue(raw_npz_path.is_file())
            self.assertTrue(stitched_npz_path.is_file())

            for npz_p in (raw_npz_path, stitched_npz_path):
                with np.load(npz_p, allow_pickle=False) as npz:
                    keys = npz["tracklet_keys"].tolist()
                    embs = npz["embeddings"]
                    self.assertGreater(len(keys), 0, msg=str(npz_p))
                    self.assertEqual(embs.shape[0], len(keys), msg=str(npz_p))
                    norms = np.linalg.norm(embs, axis=1)
                    np.testing.assert_allclose(norms, np.ones(len(keys)), atol=1e-4)

            run_summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
            analytics_summary = json.loads((out_dir / "analytics" / "analytics_summary.json").read_text(encoding="utf-8"))
            gid_data = json.loads((p2_dir / "global_identities.json").read_text(encoding="utf-8"))

            self.assertGreater(run_summary["temporal_priors_count"], 0)
            self.assertEqual(summary["total_identities"], run_summary["total_identities"])

            # Zero post-hoc desync across run_summary, analytics_summary, and global_identities
            kpis = analytics_summary["kpis"]
            self.assertEqual(run_summary["total_identities"], gid_data["total_identities"])
            self.assertEqual(run_summary["total_identities"], kpis["total_identities"])
            self.assertEqual(run_summary["cross_camera_identities"], gid_data["cross_camera_identities"])
            self.assertEqual(run_summary["cross_camera_identities"], kpis["cross_camera_identities"])
            self.assertEqual(run_summary["total_links"], gid_data["total_links"])
            self.assertEqual(run_summary["total_links"], kpis["total_links"])

            # Verify links populated with temporal_prior < 1.0 (since dt != mu=4.0) & joint_cost
            links = gid_data["links"]
            self.assertGreaterEqual(len(links), 1)
            for lnk in links:
                self.assertIsNotNone(lnk["joint_cost"])
                self.assertLess(lnk["temporal_prior"], 1.0)
                self.assertGreater(lnk["temporal_prior"], 0.0)

            # Verify zero embedded tracklets degraded to no_embedding_unmatched
            with np.load(stitched_npz_path, allow_pickle=False) as npz:
                embedded_keys = set(str(k) for k in npz["tracklet_keys"].tolist())
            for gid in gid_data["identities"]:
                if any(k in embedded_keys for k in gid["tracklet_keys"]):
                    self.assertNotEqual(gid["match_status"], "no_embedding_unmatched")


class TestStitchingProvenanceExport(unittest.TestCase):
    def test_merge_chain_singleton_and_overlap_conflict_provenance(self) -> None:
        e0 = _unit_vec(8, 0)
        e1 = _unit_vec(8, 1)
        # 3-link non-overlapping chain: T1 -> T5 -> T9
        t1 = Tracklet("cam_23", 1, _make_obs_seq(0, 5, x0=100.0), embedding=e0, quality_score=0.9)
        t5 = Tracklet("cam_23", 5, _make_obs_seq(12, 17, x0=115.0), embedding=e0, quality_score=0.8)
        t9 = Tracklet("cam_23", 9, _make_obs_seq(24, 29, x0=130.0), embedding=e0, quality_score=0.7)
        # Overlapping same-camera conflict: T2 overlaps T1 -> MUST NOT merge
        t2_conflict = Tracklet("cam_23", 2, _make_obs_seq(2, 8, x0=250.0), embedding=e0, quality_score=0.9)
        # Singleton different person on cam_24
        t24 = Tracklet("cam_24", 10, _make_obs_seq(0, 5, x0=400.0), embedding=e1, quality_score=0.9)

        raw = [t9, t2_conflict, t1, t24, t5]
        stitched, r2s = stitch_same_camera_tracklets_with_map(raw, max_gap_sec=5.0, min_sim=0.70, max_speed_px_per_sec=450.0)

        # Expect 3 stitched tracklets: cam_23:T1 (T1+T5+T9), cam_23:T2 (conflict), cam_24:T10 (singleton)
        self.assertEqual(len(stitched), 3)
        r2s_out, mem_out = build_stitching_provenance(r2s, stitched)
        self.assertEqual(set(r2s_out.keys()), {t.tracklet_key for t in raw})
        self.assertEqual(mem_out["cam_23:T1"], ["cam_23:T1", "cam_23:T5", "cam_23:T9"])
        self.assertEqual(mem_out["cam_23:T2"], ["cam_23:T2"])
        self.assertEqual(mem_out["cam_24:T10"], ["cam_24:T10"])

        # No duplicates or omissions when flattening stitched_member_keys
        flat = [k for members in mem_out.values() for k in members]
        self.assertEqual(len(flat), len(raw))
        self.assertEqual(set(flat), {t.tracklet_key for t in raw})

        # Export & reload via resolve_stitching_provenance
        topo = CameraTopology(edges=[TopologyEdge("cam_23", "cam_24", overlap=True, t_min_sec=0.0, t_max_sec=5.0)])
        assoc_res = CrossCameraAssociator(topo, similarity_threshold=0.65).associate(stitched)
        for rk, sk in r2s.items():
            if rk not in assoc_res["tracklet_to_anon"] and sk in assoc_res["tracklet_to_anon"]:
                assoc_res["tracklet_to_anon"][rk] = assoc_res["tracklet_to_anon"][sk]
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            out_dir = Path(tmp_dir) / "prov"
            export_association_results(assoc_res, stitched, out_dir, raw_to_stitched=r2s)
            gid_payload = json.loads((out_dir / "global_identities.json").read_text(encoding="utf-8"))
            self.assertIn("raw_to_stitched", gid_payload)
            self.assertIn("stitched_member_keys", gid_payload)
            r2s_loaded, mem_loaded = resolve_stitching_provenance(gid_payload)
            self.assertEqual(r2s_loaded, r2s_out)
            self.assertEqual(mem_loaded, mem_out)

    def test_disabled_stitching_and_legacy_fallback(self) -> None:
        base_cfg = PROJECT_ROOT / "configs" / "base_config.yaml"
        demo_cfg = PROJECT_ROOT / "configs" / "demo_cameras.yaml"
        demo_v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        if not (base_cfg.is_file() and demo_cfg.is_file() and demo_v1.is_file()):
            self.skipTest("demo files missing")

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            out_dir = Path(tmp_dir) / "no_stitch"
            run_pipeline(
                base_config_path=base_cfg,
                cameras_config_path=demo_cfg,
                out_dir=out_dir,
                save_video=False,
                max_frames=15,
                retain_raw_crops=False,
                enable_same_cam_stitching=False,
                run_analytics=False,
            )
            p2_dir = out_dir / "phase2_association"
            gid_payload = json.loads((p2_dir / "global_identities.json").read_text(encoding="utf-8"))
            r2s, mem = resolve_stitching_provenance(gid_payload)
            for rk, sk in r2s.items():
                self.assertEqual(rk, sk)
                self.assertEqual(mem[sk], [rk])
            with np.load(p2_dir / "raw_tracklet_embeddings.npz", allow_pickle=False) as npz:
                self.assertIn("quality_scores", npz)
                self.assertEqual(len(npz["quality_scores"]), len(npz["tracklet_keys"]))

            # Legacy compatibility: payload without raw_to_stitched or stitched_member_keys
            legacy = {k: v for k, v in gid_payload.items() if k not in {"raw_to_stitched", "stitched_member_keys"}}
            lr2s, lmem = resolve_stitching_provenance(legacy)
            expected_keys = {k for ident in legacy["identities"] for k in ident["tracklet_keys"]}
            self.assertEqual(set(lr2s.keys()), expected_keys)
            for k in expected_keys:
                self.assertEqual(lr2s[k], k)
                self.assertEqual(lmem[k], [k])

    def test_negative_invalid_provenance_rejected(self) -> None:
        e0 = _unit_vec(8, 0)
        t1 = Tracklet("cam_23", 1, _make_obs_seq(0, 5), embedding=e0, quality_score=0.9)
        t2 = Tracklet("cam_23", 2, _make_obs_seq(10, 15), embedding=e0, quality_score=0.9)
        t3 = Tracklet("cam_23", 3, _make_obs_seq(20, 25), embedding=e0, quality_score=0.9)

        # 1) Non-existent representative keys
        with self.assertRaises(ValueError):
            build_stitching_provenance({"cam_23:T1": "cam_23:T1", "cam_23:T2": "cam_23:T999"}, [t1])
        with self.assertRaises(ValueError):
            resolve_stitching_provenance({"raw_to_stitched": {"cam_23:T1": "cam_23:T999"}})
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "identities": [{"tracklet_keys": ["cam_23:T1"]}],
                    "raw_to_stitched": {"cam_23:T1": "cam_23:T1", "cam_23:T999": "cam_23:T999"},
                }
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "identities": [{"tracklet_keys": ["cam_23:T1"]}],
                    "stitched_member_keys": {"cam_23:T1": ["cam_23:T1"], "cam_23:T999": ["cam_23:T999"]},
                }
            )
        with self.assertRaises(ValueError):
            build_stitching_provenance({"cam_23:T2": "cam_23:T1"}, [t1])

        # 2) Cross-camera members
        with self.assertRaises(ValueError):
            build_stitching_provenance({"cam_23:T1": "cam_23:T1", "cam_24:T2": "cam_23:T1"}, [t1])
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {"raw_to_stitched": {"cam_23:T1": "cam_23:T1", "cam_24:T2": "cam_23:T1"}}
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {"stitched_member_keys": {"cam_23:T1": ["cam_23:T1", "cam_24:T2"]}}
            )

        # 3) Duplicate representative & duplicate member
        with self.assertRaises(ValueError):
            stitch_same_camera_tracklets_with_map([t1, t1])
        with self.assertRaises(ValueError):
            build_stitching_provenance({"cam_23:T1": "cam_23:T1"}, [t1, t1])
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "identities": [
                        {"tracklet_keys": ["cam_23:T1"]},
                        {"tracklet_keys": ["cam_23:T1"]},
                    ]
                }
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {"stitched_member_keys": {"cam_23:T1": ["cam_23:T1", "cam_23:T2", "cam_23:T2"]}}
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "stitched_member_keys": {
                        "cam_23:T1": ["cam_23:T1", "cam_23:T3"],
                        "cam_23:T2": ["cam_23:T2", "cam_23:T3"],
                    }
                }
            )

        # 4) Cycles (2-cycle, 3-cycle), multi-hop chains, missing self-membership, and r2s/member mismatch
        with self.assertRaises(ValueError):
            build_stitching_provenance({"cam_23:T1": "cam_23:T2", "cam_23:T2": "cam_23:T1"}, [t1, t2])
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {"raw_to_stitched": {"cam_23:T1": "cam_23:T2", "cam_23:T2": "cam_23:T1"}}
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "raw_to_stitched": {
                        "cam_23:T1": "cam_23:T2",
                        "cam_23:T2": "cam_23:T3",
                        "cam_23:T3": "cam_23:T1",
                    }
                }
            )
        with self.assertRaises(ValueError):
            build_stitching_provenance(
                {"cam_23:T1": "cam_23:T2", "cam_23:T2": "cam_23:T3", "cam_23:T3": "cam_23:T3"},
                [t3],
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "raw_to_stitched": {
                        "cam_23:T1": "cam_23:T2",
                        "cam_23:T2": "cam_23:T3",
                        "cam_23:T3": "cam_23:T3",
                    }
                }
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "stitched_member_keys": {
                        "cam_23:T1": ["cam_23:T2"],
                        "cam_23:T2": ["cam_23:T1"],
                    }
                }
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "stitched_member_keys": {
                        "cam_23:T1": ["cam_23:T1", "cam_23:T2"],
                        "cam_23:T2": ["cam_23:T2", "cam_23:T1"],
                    }
                }
            )
        with self.assertRaises(ValueError):
            resolve_stitching_provenance(
                {
                    "identities": [{"tracklet_keys": ["cam_23:T1", "cam_23:T2"]}],
                    "raw_to_stitched": {"cam_23:T1": "cam_23:T1", "cam_23:T2": "cam_23:T2"},
                    "stitched_member_keys": {"cam_23:T1": ["cam_23:T1", "cam_23:T2"]},
                }
            )


if __name__ == "__main__":
    unittest.main()
