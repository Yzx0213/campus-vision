"""Acceptance tests for M4 unified anonymous IDs, zero local-ID leakage, and zero raw crop persistence."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.analytics.metrics_analytics import analyze_run
from src.association.cross_camera import (
    CrossCameraAssociator,
    render_global_annotated_videos,
    render_match_contact_sheet,
)
from src.association.topology import CameraTopology, TopologyEdge
from src.data_manager.schemas import CameraStreamSpec, CrossCameraLink, GlobalIdentity, Tracklet, TrackObservation
from src.pipeline import run_pipeline

_LOCAL_ID_LEAK_RE = re.compile(r"(?:^|:)T\d+\b")


def _make_tracklet(cam: str, tid: int, start_t: float, end_t: float, emb: np.ndarray | None) -> Tracklet:
    obs = [
        TrackObservation(frame_idx=0, timestamp_sec=start_t, bbox_xyxy=(100.0, 100.0, 160.0, 240.0), conf=0.88),
        TrackObservation(frame_idx=4, timestamp_sec=end_t, bbox_xyxy=(110.0, 100.0, 170.0, 240.0), conf=0.88),
    ]
    return Tracklet(camera_id=cam, local_track_id=tid, observations=obs, embedding=emb, quality_score=0.85)


class TestAnonymousIdAndLeakageGuards(unittest.TestCase):
    def test_no_embedding_tracklets_receive_anon_id_and_status(self) -> None:
        topo = CameraTopology(
            edges=[TopologyEdge("cam_01", "cam_02", overlap=False, t_min_sec=0.0, t_max_sec=30.0)],
            use_topology=True,
        )
        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        t1 = _make_tracklet("cam_01", 11, 0.0, 2.0, e0)
        t2 = _make_tracklet("cam_02", 22, 5.0, 7.0, e0)
        t_no_emb = _make_tracklet("cam_02", 33, 8.0, 9.0, None)

        assoc = CrossCameraAssociator(topo, similarity_threshold=0.65)
        res = assoc.associate([t1, t2, t_no_emb])

        t2a = res["tracklet_to_anon"]
        self.assertEqual(set(t2a.keys()), {"cam_01:T11", "cam_02:T22", "cam_02:T33"})
        for key, anon_id in t2a.items():
            self.assertTrue(anon_id.startswith("Anon-"), msg=f"{key} -> {anon_id}")
            self.assertIsNone(_LOCAL_ID_LEAK_RE.search(anon_id), msg=f"Leaked local ID in {anon_id}")

        no_emb_gid = next(g for g in res["identities"] if "cam_02:T33" in g.tracklet_keys)
        self.assertEqual(no_emb_gid.match_status, "no_embedding_unmatched")
        self.assertEqual(no_emb_gid.cameras, ["cam_02"])

    def test_missing_anon_mapping_raises_keyerror_in_video_and_analytics(self) -> None:
        demo_vid = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        if not demo_vid.is_file():
            self.skipTest(f"Demo video missing: {demo_vid}")

        trk = _make_tracklet("cam_01", 99, 0.0, 1.0, None)
        spec = CameraStreamSpec(camera_id="cam_01", label="Cam 01", source_path=str(demo_vid), fps=10.0, max_frames=3)

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tmp_path = Path(tmp_dir)
            with self.assertRaises(KeyError):
                render_global_annotated_videos(
                    specs=[spec],
                    tracklets=[trk],
                    tracklet_to_anon={},
                    out_dir=tmp_path / "videos",
                )

            # Construct minimal run dir missing cam_01:T99 in tracklet_to_anon -> analyze_run must raise KeyError
            run_dir = tmp_path / "bad_run"
            (run_dir / "phase1_tracking").mkdir(parents=True, exist_ok=True)
            (run_dir / "phase2_association").mkdir(parents=True, exist_ok=True)
            (run_dir / "run_summary.json").write_text(
                json.dumps({"cameras": [{"camera_id": "cam_01", "width": 640, "height": 480, "fps": 10.0, "processed_frames": 3}]}),
                encoding="utf-8",
            )
            (run_dir / "phase1_tracking" / "tracks_cam_01.json").write_text(
                json.dumps({"stats": {}, "tracklets": [trk.to_dict(include_observations=True)]}),
                encoding="utf-8",
            )
            (run_dir / "phase2_association" / "global_identities.json").write_text(
                json.dumps({"tracklet_to_anon": {}, "identities": [], "links": []}),
                encoding="utf-8",
            )
            with self.assertRaises(KeyError):
                analyze_run(run_dir)

    def test_contact_sheet_renders_placeholder_when_best_crop_path_none(self) -> None:
        t1 = _make_tracklet("cam_01", 1, 0.0, 2.0, None)
        t2 = _make_tracklet("cam_02", 2, 4.0, 6.0, None)
        lnk = CrossCameraLink(
            src_key="cam_01:T1",
            dst_key="cam_02:T2",
            src_cam="cam_01",
            dst_cam="cam_02",
            src_track_id=1,
            dst_track_id=2,
            cosine_sim=0.88,
            dt_sec=2.0,
            overlap=False,
            direction="cam_01->cam_02",
        )
        gid = GlobalIdentity(
            anon_id="Anon-001",
            tracklet_keys=["cam_01:T1", "cam_02:T2"],
            cameras=["cam_01", "cam_02"],
            links=[lnk],
            first_seen_sec=0.0,
            last_seen_sec=6.0,
            match_status="matched_cross_camera",
        )
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            sheet_path = Path(tmp_dir) / "contact_sheet.png"
            out = render_match_contact_sheet(
                identities=[gid],
                links=[lnk],
                tracklets_by_key={"cam_01:T1": t1, "cam_02:T2": t2},
                out_path=sheet_path,
            )
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)
            self.assertFalse((Path(tmp_dir) / "crops").exists())


class TestEndToEndPipelinePrivacy(unittest.TestCase):
    def test_run_pipeline_short_slice_zero_crops_and_no_local_id_leaks(self) -> None:
        base_cfg = PROJECT_ROOT / "configs" / "base_config.yaml"
        demo_cfg = PROJECT_ROOT / "configs" / "demo_cameras.yaml"
        demo_v1 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
        demo_v2 = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_02.mp4"
        if not (base_cfg.is_file() and demo_cfg.is_file() and demo_v1.is_file() and demo_v2.is_file()):
            self.skipTest("Pipeline configs or synthetic_demo videos missing")

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            out_dir = Path(tmp_dir) / "privacy_e2e"
            summary = run_pipeline(
                base_config_path=base_cfg,
                cameras_config_path=demo_cfg,
                out_dir=out_dir,
                blur_head=True,
                save_video=False,
                max_frames=15,
                retain_raw_crops=False,
                run_analytics=True,
            )
            self.assertFalse(summary["retain_raw_crops"])

            # 1) Zero raw crops persisted under phase2_association/crops
            crops_dir = out_dir / "phase2_association" / "crops"
            if crops_dir.exists():
                self.assertEqual(list(crops_dir.rglob("*")), [])

            # 2) global_identities.json has zero local-ID leaks in anon_id / tracklet_to_anon values
            gid_data = json.loads((out_dir / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
            for key, anon_val in gid_data["tracklet_to_anon"].items():
                self.assertTrue(anon_val.startswith("Anon-"), msg=f"{key} -> {anon_val}")
                self.assertIsNone(_LOCAL_ID_LEAK_RE.search(anon_val))
            for gid in gid_data["identities"]:
                self.assertTrue(gid["anon_id"].startswith("Anon-"))
                self.assertIsNone(_LOCAL_ID_LEAK_RE.search(gid["anon_id"]))

            # 3) cross_camera_matches.csv anon_id column has zero leaks
            with (out_dir / "phase2_association" / "cross_camera_matches.csv").open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    self.assertTrue(row["anon_id"].startswith("Anon-"))
                    self.assertIsNone(_LOCAL_ID_LEAK_RE.search(row["anon_id"]))

            # 4) analytics/trajectories.json & analytics_summary.json
            traj_data = json.loads((out_dir / "analytics" / "trajectories.json").read_text(encoding="utf-8"))
            for cam_id, cam_trajs in traj_data["trajectories"].items():
                for tr in cam_trajs:
                    self.assertTrue(tr["anon_id"].startswith("Anon-"), msg=f"{cam_id}: {tr['anon_id']}")
                    self.assertIsNone(_LOCAL_ID_LEAK_RE.search(tr["anon_id"]))

            analytics_summary = json.loads((out_dir / "analytics" / "analytics_summary.json").read_text(encoding="utf-8"))
            for cam_id, cam_meta in analytics_summary["cameras"].items():
                self.assertIn("frame_timestamps_sec", cam_meta, msg=cam_id)
                self.assertEqual(len(cam_meta["frame_timestamps_sec"]), cam_meta["processed_frames"], msg=cam_id)


if __name__ == "__main__":
    unittest.main()
