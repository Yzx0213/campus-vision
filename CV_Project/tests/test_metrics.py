"""Acceptance tests for M5 evaluation suite (det, MOT with empty frames & ignore, Re-ID, MTMCT)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.data_manager.schemas import CameraStreamSpec, Tracklet, TrackObservation
from src.evaluation.det_metrics import evaluate_detection_map
from src.evaluation.mot_metrics import evaluate_single_cam_mot
from src.evaluation.mtmct_metrics import evaluate_cross_camera
from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval, evaluate_reid_retrieval
from src.evaluation.scout_gt import load_scout_mot_gt_with_ignore
from src.reid.osnet_extractor import OSNetExtractor


def _pick_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _write_synthetic_person_frames(
    out_dir: Path,
    num_frames: int,
    person_specs: list[tuple[int, tuple[int, int, int, int], tuple[int, int, int]]],
    width: int = 320,
    height: int = 240,
) -> dict[int, list[dict]]:
    """Write synthetic JPEG frames and return gt_by_frame for (pid, xyxy, bgr_color)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_by_frame: dict[int, list[dict]] = {}
    for f_idx in range(num_frames):
        img = np.full((height, width, 3), (30, 30, 30), dtype=np.uint8)
        frame_gts = []
        for pid, (x1, y1, x2, y2), color in person_specs:
            # Draw textured pedestrian rectangle so OSNet & Laplacian sharpness work deterministically
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1 + 4, y1 + 4), (x2 - 4, (y1 + y2) // 2), (255, 255, 255), 2)
            cv2.line(img, (x1 + 6, y1 + 10), (x2 - 6, y2 - 10), (0, 0, 0), 2)
            frame_gts.append(
                {
                    "gt_id": pid,
                    "raw_frame": f_idx,
                    "bbox_xyxy": (float(x1), float(y1), float(x2), float(y2)),
                    "world_xyz": (0.0, 0.0, 0.0),
                }
            )
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            raise RuntimeError("Failed to encode synthetic JPEG")
        (out_dir / f"image_{f_idx}.jpg").write_bytes(buf.tobytes())
        gt_by_frame[f_idx] = frame_gts
    return gt_by_frame


class TestDetectionMetricsWithIgnore(unittest.TestCase):
    def test_ignore_zone_split_and_full_conf_ap(self) -> None:
        # Write synthetic SCOUT MOT GT file:
        # Frame 0: pid=1 regular (h=120 >= 50), pid=2 small ignore (h=30 < 50)
        # Frame 1: pid=1 regular (h=120 >= 50)
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            gt_path = Path(tmp_dir) / "gt.txt"
            gt_path.write_text(
                "\n".join(
                    [
                        "100,1,100,100,50,120,-1,0,0,0",
                        "100,2,300,100,20,30,-1,0,0,0",
                        "101,1,105,100,50,120,-1,0,0,0",
                    ]
                ),
                encoding="utf-8",
            )
            gt_by_frame, ignore_by_frame = load_scout_mot_gt_with_ignore(
                gt_path, start_frame=100, end_frame=101, ignore_below_h=50.0, img_wh=(1920, 1080)
            )

        self.assertEqual(len(gt_by_frame[0]), 1)
        self.assertEqual(gt_by_frame[0][0]["gt_id"], 1)
        self.assertEqual(len(ignore_by_frame[0]), 1)
        self.assertEqual(ignore_by_frame[0][0]["gt_id"], 2)
        self.assertTrue(ignore_by_frame[0][0]["is_ignore"])

        # Predictions:
        # Frame 0:
        #   - high-conf match to regular GT 1 (conf=0.90 -> TP)
        #   - match to ignore GT 2 (conf=0.70 -> SKIPPED, neither TP nor FP)
        #   - unmatched background box (conf=0.60 -> FP)
        # Frame 1:
        #   - low-conf match to regular GT 1 (conf=0.02 -> TP on full AP curve, missed at op_conf_thresh=0.35!)
        preds_by_frame = {
            0: [
                ((100.0, 100.0, 150.0, 220.0), 0.90),
                ((300.0, 100.0, 320.0, 130.0), 0.70),
                ((600.0, 400.0, 650.0, 500.0), 0.60),
            ],
            1: [
                ((105.0, 100.0, 155.0, 220.0), 0.02),
            ],
        }

        res_with_ign = evaluate_detection_map(
            preds_by_frame, gt_by_frame, op_conf_thresh=0.35, ignore_by_frame=ignore_by_frame
        )
        self.assertEqual(res_with_ign["total_gt_boxes"], 2)
        self.assertEqual(res_with_ign["total_ignore_boxes"], 1)
        self.assertEqual(res_with_ign["tp@0.5"], 1)
        self.assertEqual(res_with_ign["fp@0.5"], 1)
        self.assertEqual(res_with_ign["fn@0.5"], 1)
        self.assertEqual(res_with_ign["ignored_preds_op@0.5"], 1)
        self.assertEqual(res_with_ign["ignored_preds_curve@0.5"], 1)

        # Full-conf AP includes the conf=0.02 TP at recall=1.0 -> higher AP@0.5 than if truncated at 0.35!
        preds_truncated = {
            f: [item for item in items if item[1] >= 0.35] for f, items in preds_by_frame.items()
        }
        res_trunc = evaluate_detection_map(
            preds_truncated, gt_by_frame, op_conf_thresh=0.35, ignore_by_frame=ignore_by_frame
        )
        self.assertGreater(res_with_ign["ap_by_iou"]["0.50"], res_trunc["ap_by_iou"]["0.50"])

        # Without ignore_by_frame, the ignore-box prediction turns into an extra FP!
        res_no_ign = evaluate_detection_map(preds_by_frame, gt_by_frame, op_conf_thresh=0.35, ignore_by_frame=None)
        self.assertEqual(res_no_ign["fp@0.5"], 2)


class TestMotMetricsEmptyFramesAndIgnore(unittest.TestCase):
    def test_empty_frames_fm_idsw_and_ignore_filtering(self) -> None:
        # 10 frames (0..9):
        # Frames 0, 4, 8, 9 are completely empty (no GT, no pred) -> must still count num_frames == 10!
        # Regular GT id=1 present in frames 1, 2, 3, 5, 6, 7.
        # Small ignore GT id=2 (h=30) present in frames 1, 2.
        # Predicted track 10 matches GT 1 in frames 1, 2 (gap at 3 -> FM=1), switches to track 11 in frame 5, 6, 7 (IDSW=1).
        # Predicted track 20 matches ignore GT 2 in frames 1, 2 (must be filtered by ignore_by_frame!).
        reg_box = (100.0, 100.0, 150.0, 220.0)
        ign_box = (300.0, 100.0, 320.0, 130.0)

        gt_by_frame = {
            1: [{"gt_id": 1, "bbox_xyxy": reg_box}],
            2: [{"gt_id": 1, "bbox_xyxy": reg_box}],
            3: [{"gt_id": 1, "bbox_xyxy": reg_box}],
            5: [{"gt_id": 1, "bbox_xyxy": reg_box}],
            6: [{"gt_id": 1, "bbox_xyxy": reg_box}],
            7: [{"gt_id": 1, "bbox_xyxy": reg_box}],
        }
        ignore_by_frame = {
            1: [{"gt_id": 2, "bbox_xyxy": ign_box}],
            2: [{"gt_id": 2, "bbox_xyxy": ign_box}],
        }

        payload = {
            "stats": {"camera_id": "cam_test"},
            "tracklets": [
                {
                    "tracklet_key": "cam_test:T10",
                    "local_track_id": 10,
                    "observations": [
                        {"frame_idx": 1, "bbox_xyxy": list(reg_box), "conf": 0.9},
                        {"frame_idx": 2, "bbox_xyxy": list(reg_box), "conf": 0.9},
                    ],
                },
                {
                    "tracklet_key": "cam_test:T11",
                    "local_track_id": 11,
                    "observations": [
                        {"frame_idx": 5, "bbox_xyxy": list(reg_box), "conf": 0.9},
                        {"frame_idx": 6, "bbox_xyxy": list(reg_box), "conf": 0.9},
                        {"frame_idx": 7, "bbox_xyxy": list(reg_box), "conf": 0.9},
                    ],
                },
                {
                    "tracklet_key": "cam_test:T20",
                    "local_track_id": 20,
                    "observations": [
                        {"frame_idx": 1, "bbox_xyxy": list(ign_box), "conf": 0.8},
                        {"frame_idx": 2, "bbox_xyxy": list(ign_box), "conf": 0.8},
                    ],
                },
            ],
        }

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tracks_json = Path(tmp_dir) / "tracks_cam_test.json"
            tracks_json.write_text(json.dumps(payload), encoding="utf-8")

            res_ign = evaluate_single_cam_mot(
                tracks_json, gt_by_frame, num_frames=10, iou_thresh=0.50, ignore_by_frame=ignore_by_frame
            )
            res_no_ign = evaluate_single_cam_mot(
                tracks_json, gt_by_frame, num_frames=10, iou_thresh=0.50, ignore_by_frame=None
            )

        self.assertEqual(res_ign["num_frames"], 10)
        self.assertIn("FM", res_ign)
        self.assertGreaterEqual(res_ign["FM"], 1)
        self.assertGreaterEqual(res_ign["IDSW"], 1)
        self.assertEqual(res_ign["FN"], 1)
        self.assertEqual(res_ign["FP"], 0)
        self.assertEqual(res_ign["ignored_obs"], 2)
        self.assertEqual(res_no_ign["FP"], 2)


class TestBidirectionalOracleAndE2EReID(unittest.TestCase):
    REID_WEIGHTS = (
        PROJECT_ROOT
        / "weights"
        / "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
    )

    def test_oracle_and_e2e_reid_bidirectional_and_leakage_guard(self) -> None:
        if not self.REID_WEIGHTS.is_file():
            self.skipTest(f"OSNet weights missing: {self.REID_WEIGHTS}")

        extractor = OSNetExtractor(weights_path=self.REID_WEIGHTS, device=_pick_device())

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tmp_path = Path(tmp_dir)
            dir_a = tmp_path / "cam_A"
            dir_b = tmp_path / "cam_B"

            gt_a = _write_synthetic_person_frames(
                dir_a,
                num_frames=4,
                person_specs=[
                    (1, (30, 30, 86, 160), (20, 20, 220)),
                    (2, (160, 30, 216, 160), (220, 20, 20)),
                ],
            )
            gt_b = _write_synthetic_person_frames(
                dir_b,
                num_frames=4,
                person_specs=[
                    (1, (40, 30, 96, 160), (20, 20, 220)),
                    (2, (170, 30, 226, 160), (220, 20, 20)),
                    (3, (250, 30, 306, 160), (20, 220, 20)),  # Cam B only distractor
                ],
            )

            spec_a = CameraStreamSpec(camera_id="cam_A", label="A", source_path=str(dir_a), fps=10.0)
            spec_b = CameraStreamSpec(camera_id="cam_B", label="B", source_path=str(dir_b), fps=10.0)

            # Same-camera query/gallery guard
            with self.assertRaises(AssertionError):
                evaluate_reid_retrieval(spec_a, spec_a, gt_a, gt_a, extractor)

            for pooling in ("mean", "confidence_weighted", "quality_weighted"):
                oracle_res = evaluate_reid_retrieval(
                    spec_a,
                    spec_b,
                    gt_a,
                    gt_b,
                    extractor,
                    pooling=pooling,
                    flip_tta=(pooling == "quality_weighted"),
                    direction="both",
                    use_real_timestamps=False,
                )
                self.assertEqual(oracle_res["evaluation_type"], "oracle_gt_crops")
                self.assertIn("a_to_b", oracle_res)
                self.assertIn("b_to_a", oracle_res)
                self.assertIn("macro_avg", oracle_res)
                self.assertIn("weighted_avg", oracle_res)
                self.assertEqual(oracle_res["shared_eval_ids"], 2)
                self.assertGreaterEqual(oracle_res["macro_avg"]["tracklet_pooled"]["Rank-1"], 0.0)
                self.assertLessEqual(oracle_res["macro_avg"]["tracklet_pooled"]["mAP"], 1.0)

            # End-to-End Re-ID evaluation with unmapped distractor tracklets (gt_id=None)
            e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            e_noise = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

            trks_a = [
                Tracklet(
                    "cam_A",
                    1,
                    [TrackObservation(f, f / 10.0, (30.0, 30.0, 86.0, 160.0), 0.9) for f in range(4)],
                    embedding=e1,
                ),
                Tracklet(
                    "cam_A",
                    2,
                    [TrackObservation(f, f / 10.0, (160.0, 30.0, 216.0, 160.0), 0.9) for f in range(4)],
                    embedding=e2,
                ),
                # Unmapped background false-positive tracklet in A (distractor when B->A)
                Tracklet(
                    "cam_A",
                    9,
                    [TrackObservation(f, f / 10.0, (0.0, 0.0, 20.0, 40.0), 0.4) for f in range(4)],
                    embedding=e_noise,
                ),
            ]
            trks_b = [
                Tracklet(
                    "cam_B",
                    1,
                    [TrackObservation(f, f / 10.0, (40.0, 30.0, 96.0, 160.0), 0.9) for f in range(4)],
                    embedding=e1,
                ),
                Tracklet(
                    "cam_B",
                    2,
                    [TrackObservation(f, f / 10.0, (170.0, 30.0, 226.0, 160.0), 0.9) for f in range(4)],
                    embedding=e2,
                ),
                # Unmapped distractor in B (gt_id=None)
                Tracklet(
                    "cam_B",
                    8,
                    [TrackObservation(f, f / 10.0, (0.0, 0.0, 20.0, 40.0), 0.4) for f in range(4)],
                    embedding=e_noise,
                ),
            ]

            with self.assertRaises(AssertionError):
                evaluate_e2e_reid_retrieval({"cam_A": trks_a}, {"cam_A": gt_a}, cam_a="cam_A", cam_b="cam_A")

            e2e_res = evaluate_e2e_reid_retrieval(
                tracklets_by_cam={"cam_A": trks_a, "cam_B": trks_b},
                gt_by_cam={"cam_A": gt_a, "cam_B": gt_b},
                cam_a="cam_A",
                cam_b="cam_B",
                direction="both",
            )
            self.assertEqual(e2e_res["evaluation_type"], "end_to_end_tracker_tracklets")
            self.assertIn("a_to_b", e2e_res)
            self.assertIn("b_to_a", e2e_res)
            self.assertGreater(e2e_res["a_to_b"]["num_unmapped_distractors"], 0)
            self.assertGreater(e2e_res["b_to_a"]["num_unmapped_distractors"], 0)
            self.assertAlmostEqual(e2e_res["Rank-1"], 1.0, places=4)
            self.assertAlmostEqual(e2e_res["mAP"], 1.0, places=4)


class TestMTMCTEdgeMetricsAndGate(unittest.TestCase):
    def test_edge_level_recall_all_shared_dedup_error_breakdown_and_gate(self) -> None:
        # 4 true shared GT IDs (1, 2, 3, 4) across cam_A and cam_B:
        #   - ID 1: tracked in both (fragmented in cam_B into T11 & T12, both linked to cam_A:T1 -> duplicate TP link!)
        #   - ID 2: tracked in both (correctly linked once)
        #   - ID 3: NOT detected/tracked in cam_B -> untracked shared ID!
        #   - ID 4: NOT detected/tracked in either camera -> untracked shared ID!
        # Plus cam_A:T99 (unmatched noise) wrongly linked to cam_B:T99 (1 FP link),
        # and identity conflict where Anon-001 contains two cam_B tracks (same_cam_conflicts >= 1).
        box1 = (20.0, 20.0, 70.0, 140.0)
        box2 = (100.0, 20.0, 150.0, 140.0)
        box3 = (180.0, 20.0, 230.0, 140.0)
        box4 = (260.0, 20.0, 310.0, 140.0)
        noise_box = (400.0, 20.0, 450.0, 140.0)

        gt_a = {
            0: [
                {"gt_id": 1, "bbox_xyxy": box1},
                {"gt_id": 2, "bbox_xyxy": box2},
                {"gt_id": 3, "bbox_xyxy": box3},
                {"gt_id": 4, "bbox_xyxy": box4},
            ],
            1: [
                {"gt_id": 1, "bbox_xyxy": box1},
                {"gt_id": 2, "bbox_xyxy": box2},
                {"gt_id": 3, "bbox_xyxy": box3},
                {"gt_id": 4, "bbox_xyxy": box4},
            ],
        }
        gt_b = {
            0: [
                {"gt_id": 1, "bbox_xyxy": box1},
                {"gt_id": 2, "bbox_xyxy": box2},
                {"gt_id": 3, "bbox_xyxy": box3},
                {"gt_id": 4, "bbox_xyxy": box4},
            ],
            1: [
                {"gt_id": 1, "bbox_xyxy": box1},
                {"gt_id": 2, "bbox_xyxy": box2},
                {"gt_id": 3, "bbox_xyxy": box3},
                {"gt_id": 4, "bbox_xyxy": box4},
            ],
        }

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            run_dir = Path(tmp_dir) / "mtmct_run"
            p1 = run_dir / "phase1_tracking"
            p2 = run_dir / "phase2_association"
            p1.mkdir(parents=True, exist_ok=True)
            p2.mkdir(parents=True, exist_ok=True)

            (p1 / "tracks_cam_A.json").write_text(
                json.dumps(
                    {
                        "stats": {"camera_id": "cam_A", "processed_frames": 2},
                        "tracklets": [
                            {
                                "tracklet_key": "cam_A:T1",
                                "local_track_id": 1,
                                "observations": [
                                    {"frame_idx": 0, "bbox_xyxy": list(box1), "conf": 0.9},
                                    {"frame_idx": 1, "bbox_xyxy": list(box1), "conf": 0.9},
                                ],
                            },
                            {
                                "tracklet_key": "cam_A:T2",
                                "local_track_id": 2,
                                "observations": [
                                    {"frame_idx": 0, "bbox_xyxy": list(box2), "conf": 0.9},
                                    {"frame_idx": 1, "bbox_xyxy": list(box2), "conf": 0.9},
                                ],
                            },
                            {
                                "tracklet_key": "cam_A:T99",
                                "local_track_id": 99,
                                "observations": [{"frame_idx": 0, "bbox_xyxy": list(noise_box), "conf": 0.5}],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (p1 / "tracks_cam_B.json").write_text(
                json.dumps(
                    {
                        "stats": {"camera_id": "cam_B", "processed_frames": 2},
                        "tracklets": [
                            {
                                "tracklet_key": "cam_B:T11",
                                "local_track_id": 11,
                                "observations": [{"frame_idx": 0, "bbox_xyxy": list(box1), "conf": 0.9}],
                            },
                            {
                                "tracklet_key": "cam_B:T12",
                                "local_track_id": 12,
                                "observations": [{"frame_idx": 1, "bbox_xyxy": list(box1), "conf": 0.9}],
                            },
                            {
                                "tracklet_key": "cam_B:T2",
                                "local_track_id": 2,
                                "observations": [
                                    {"frame_idx": 0, "bbox_xyxy": list(box2), "conf": 0.9},
                                    {"frame_idx": 1, "bbox_xyxy": list(box2), "conf": 0.9},
                                ],
                            },
                            {
                                "tracklet_key": "cam_B:T99",
                                "local_track_id": 99,
                                "observations": [{"frame_idx": 0, "bbox_xyxy": list(noise_box), "conf": 0.5}],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            gid_payload = {
                "tracklet_to_anon": {
                    "cam_A:T1": "Anon-001",
                    "cam_B:T11": "Anon-001",
                    "cam_B:T12": "Anon-001",
                    "cam_A:T2": "Anon-002",
                    "cam_B:T2": "Anon-002",
                    "cam_A:T99": "Anon-003",
                    "cam_B:T99": "Anon-003",
                },
                "identities": [
                    {
                        "anon_id": "Anon-001",
                        "tracklet_keys": ["cam_A:T1", "cam_B:T11", "cam_B:T12"],
                        "cameras": ["cam_A", "cam_B"],
                    },
                    {
                        "anon_id": "Anon-002",
                        "tracklet_keys": ["cam_A:T2", "cam_B:T2"],
                        "cameras": ["cam_A", "cam_B"],
                    },
                    {
                        "anon_id": "Anon-003",
                        "tracklet_keys": ["cam_A:T99", "cam_B:T99"],
                        "cameras": ["cam_A", "cam_B"],
                    },
                ],
                "links": [
                    {"src_key": "cam_A:T1", "dst_key": "cam_B:T11", "cosine_sim": 0.9, "dt_sec": 0.0, "overlap": True},
                    {"src_key": "cam_A:T1", "dst_key": "cam_B:T12", "cosine_sim": 0.88, "dt_sec": 0.1, "overlap": True},
                    {"src_key": "cam_A:T2", "dst_key": "cam_B:T2", "cosine_sim": 0.92, "dt_sec": 0.0, "overlap": True},
                    {"src_key": "cam_A:T99", "dst_key": "cam_B:T99", "cosine_sim": 0.70, "dt_sec": 0.0, "overlap": True},
                ],
            }
            (p2 / "global_identities.json").write_text(json.dumps(gid_payload), encoding="utf-8")

            res_proxy = evaluate_cross_camera(
                run_dir=run_dir,
                gt_by_cam={"cam_A": gt_a, "cam_B": gt_b},
                gt_cross_cam_id_reliable=False,
            )
            res_auth = evaluate_cross_camera(
                run_dir=run_dir,
                gt_by_cam={"cam_A": gt_a, "cam_B": gt_b},
                gt_cross_cam_id_reliable=True,
            )

        # No pseudo concatenated Global MOTA / Global IDSW
        self.assertNotIn("global_MOTA", res_proxy)
        self.assertNotIn("global_IDSW", res_proxy)

        # R3 gate
        self.assertEqual(res_proxy["metric_tier"], "proxy_diagnostic")
        self.assertFalse(res_proxy["gt_cross_cam_id_reliable"])
        self.assertEqual(res_auth["metric_tier"], "authoritative")
        self.assertTrue(res_auth["gt_cross_cam_id_reliable"])

        # Deduplicated TP and all-shared-IDs denominator
        self.assertEqual(res_proxy["total_true_shared_ids"], 4)
        self.assertEqual(res_proxy["trackable_shared_ids"], 2)
        self.assertEqual(res_proxy["gt_link_edges"], 4)
        self.assertEqual(res_proxy["TP"], 2)
        self.assertEqual(res_proxy["duplicate_tp_links"], 1)
        self.assertAlmostEqual(res_proxy["identity_coverage"], 0.5, places=4)
        self.assertAlmostEqual(res_proxy["link_recall"], 0.5, places=4)
        self.assertAlmostEqual(res_proxy["trackable_link_recall"], 1.0, places=4)

        # Error breakdown & Global IDF1
        eb = res_proxy["error_breakdown"]
        self.assertEqual(eb["cross_cam_fp_links"], 1)
        self.assertEqual(eb["cross_cam_fn_links"], 2)
        self.assertEqual(eb["duplicate_tp_links"], 1)
        self.assertGreaterEqual(eb["same_cam_conflicts"], 1)
        self.assertIn("global_IDF1", res_proxy)
        self.assertGreater(res_proxy["global_IDF1"], 0.0)
        self.assertLessEqual(res_proxy["global_IDF1"], 1.0)


if __name__ == "__main__":
    unittest.main()
