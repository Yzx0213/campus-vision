"""Independent synthetic unit tests for scripts/b7_review.py (CPU-only, no SCOUT data needed)."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import b7_review  # noqa: E402


def _make_checkerboard_frame(
    height: int = 360,
    width: int = 640,
    boxes: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Create a synthetic frame with high-contrast checkerboards inside each box's top head region."""
    frame = np.full((height, width, 3), 128, dtype=np.uint8)
    for idx, (x1, y1, x2, y2) in enumerate(boxes or ()):
        color_body = (40 + idx * 50, 90, 170)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_body, -1)
        head_h = max(8, int(round((y2 - y1) * 0.25)))
        for yy in range(y1, min(y2, y1 + head_h)):
            for xx in range(x1, x2):
                val = 255 if (((xx - x1) // 2 + (yy - y1) // 2) % 2 == 0) else 0
                frame[yy, xx] = (val, val, val)
    return frame


def _write_frames_dir(folder: Path, frame_indices: list[int], box_per_frame: dict[int, list[tuple[int, int, int, int]]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for fidx in frame_indices:
        img = _make_checkerboard_frame(boxes=box_per_frame.get(fidx, []))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        assert ok
        (folder / f"image_{fidx}.jpg").write_bytes(buf.tobytes())


def _write_synthetic_video(path: Path, frame_count: int, boxes: list[tuple[int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    assert writer.isOpened()
    try:
        for _ in range(frame_count):
            writer.write(_make_checkerboard_frame(boxes=boxes))
    finally:
        writer.release()


def _build_synthetic_run(
    base_dir: Path,
    run_name: str,
    cam_a: str,
    cam_b: str,
    *,
    overlap: bool,
    blur_head: bool = True,
    create_frames: bool = True,
    create_tracked_mp4: bool = False,
    create_global_mp4: bool = False,
    links_spec: list[dict] | None = None,
) -> Path:
    run_dir = base_dir / run_name
    phase1 = run_dir / "phase1_tracking"
    phase2 = run_dir / "phase2_association"
    phase1.mkdir(parents=True, exist_ok=True)
    phase2.mkdir(parents=True, exist_ok=True)

    frames_a_dir = base_dir / "frames" / run_name / cam_a
    frames_b_dir = base_dir / "frames" / run_name / cam_b

    target_box_a = (180, 60, 260, 260)  # 80x200 => head_h = 50 (tests close-up 2nd blur pass too)
    bystander_a = (320, 70, 390, 250)
    target_box_b = (260, 80, 330, 260)

    if create_frames:
        _write_frames_dir(frames_a_dir, list(range(100, 112)), {i: [target_box_a, bystander_a] for i in range(100, 112)})
        _write_frames_dir(frames_b_dir, list(range(100, 112)), {i: [target_box_b] for i in range(100, 112)})

    if create_tracked_mp4:
        _write_synthetic_video(phase1 / f"tracked_{cam_a}.mp4", 12, [target_box_a, bystander_a])
        _write_synthetic_video(phase1 / f"tracked_{cam_b}.mp4", 12, [target_box_b])
    if create_global_mp4:
        _write_synthetic_video(phase2 / f"global_{cam_a}.mp4", 12, [target_box_a])
        _write_synthetic_video(phase2 / f"global_{cam_b}.mp4", 12, [target_box_b])

    # Include stitched multi-member tracklet on cam_a (T1 + T3 stitched as T1)
    def _obs(frame_idx: int, src_frame: int, t_sec: float, box: tuple[int, int, int, int]) -> dict:
        return {
            "frame_idx": frame_idx,
            "source_frame": src_frame,
            "timestamp_sec": t_sec,
            "bbox_xyxy": list(box),
            "conf": 0.91234,
            "timestamp_valid": True,
        }

    t_offset_b = 0.0 if overlap else 12.0
    tracks_a = {
        "tracklets": [
            {
                "tracklet_key": f"{cam_a}:T1",
                "camera_id": cam_a,
                "local_track_id": 1,
                "observations": [_obs(i, 100 + i, i * 0.1, target_box_a) for i in range(0, 6)],
            },
            {
                "tracklet_key": f"{cam_a}:T3",
                "camera_id": cam_a,
                "local_track_id": 3,
                "observations": [_obs(i, 100 + i, i * 0.1, target_box_a) for i in range(6, 12)],
            },
            {
                "tracklet_key": f"{cam_a}:T2",
                "camera_id": cam_a,
                "local_track_id": 2,
                "observations": [_obs(i, 100 + i, i * 0.1, bystander_a) for i in range(0, 12)],
            },
        ]
    }
    tracks_b = {
        "tracklets": [
            {
                "tracklet_key": f"{cam_b}:T5",
                "camera_id": cam_b,
                "local_track_id": 5,
                "observations": [_obs(i, 100 + i, t_offset_b + i * 0.1, target_box_b) for i in range(0, 12)],
            },
            {
                "tracklet_key": f"{cam_b}:T6",
                "camera_id": cam_b,
                "local_track_id": 6,
                "observations": [_obs(i, 100 + i, t_offset_b + i * 0.1, (420, 90, 480, 250)) for i in range(0, 12)],
            },
        ]
    }
    (phase1 / f"tracks_{cam_a}.json").write_text(json.dumps(tracks_a), encoding="utf-8")
    (phase1 / f"tracks_{cam_b}.json").write_text(json.dumps(tracks_b), encoding="utf-8")

    links = links_spec or [
        {
            "src_key": f"{cam_a}:T1",
            "dst_key": f"{cam_b}:T5",
            "src_cam": cam_a,
            "dst_cam": cam_b,
            "src_track_id": 1,
            "dst_track_id": 5,
            "cosine_sim": 0.91234,
            "dt_sec": 0.0 if overlap else 12.0,
            "overlap": overlap,
            "temporal_prior": 0.98765,
            "joint_cost": 0.08766,
            "gt_id": "FAKE_GT_99",
            "label": "CASE_OLD_SUP_1",
        },
        {
            "src_key": f"{cam_a}:T2",
            "dst_key": f"{cam_b}:T6",
            "src_cam": cam_a,
            "dst_cam": cam_b,
            "src_track_id": 2,
            "dst_track_id": 6,
            "cosine_sim": 0.77777,
            "dt_sec": 0.0 if overlap else 14.5,
            "overlap": overlap,
            "temporal_prior": 0.88888,
            "joint_cost": 0.22223,
            "gt_id": "FAKE_GT_42",
            "label": "CASE_OLD_SUP_2",
        },
    ]

    gi = {
        "total_tracklets": 4,
        "tracklet_to_anon": {f"{cam_a}:T1": "Anon-001", f"{cam_b}:T5": "Anon-001", f"{cam_a}:T2": "Anon-002", f"{cam_b}:T6": "Anon-002"},
        "raw_to_stitched": {f"{cam_a}:T1": f"{cam_a}:T1", f"{cam_a}:T3": f"{cam_a}:T1", f"{cam_a}:T2": f"{cam_a}:T2"},
        "stitched_member_keys": {f"{cam_a}:T1": [f"{cam_a}:T1", f"{cam_a}:T3"]},
        "links": links,
    }
    (phase2 / "global_identities.json").write_text(json.dumps(gi), encoding="utf-8")

    summary = {
        "dataset": {"name": f"synthetic_{run_name}", "sequence": "synthetic_seq_absent"},
        "blur_head": blur_head,
        "retain_raw_crops": False,
        "cameras": [
            {"camera_id": cam_a, "source_path": str(frames_a_dir), "width": 640, "height": 360, "fps": 10.0},
            {"camera_id": cam_b, "source_path": str(frames_b_dir), "width": 640, "height": 360, "fps": 10.0},
        ],
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


def _extract_embedded_payload(html_text: str) -> dict:
    m = re.search(r'<script id="review-data" type="application/json">(.*?)</script>', html_text, re.DOTALL)
    assert m, "review-data script tag missing"
    return json.loads(m.group(1).replace("<\\/", "</"))


def _decode_data_uri(uri: str) -> np.ndarray:
    b64 = uri.split(",", 1)[1]
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _assert_no_recall_or_f1(obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            assert "recall" not in kl and "f1" not in kl, f"Forbidden key found: {k}"
            _assert_no_recall_or_f1(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_recall_or_f1(item)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestB7ReviewTool(unittest.TestCase):
    def test_end_to_end_generation_blur_privacy_and_antilakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            r_cor = _build_synthetic_run(troot, "scout_corridor_b7", "cam_12", "cam_15", overlap=False)
            r_plz = _build_synthetic_run(troot, "scout_plaza_b7", "cam_23", "cam_24", overlap=True)
            out_dir = troot / "review_out"

            summary = b7_review.build_review_package([r_cor, r_plz], out_dir, project_root=troot, frames_per_side=3, seed=7)
            self.assertEqual(summary["total_cases"], 4)
            self.assertEqual(summary["scene_counts"], {"corridor": 2, "plaza": 2})

            # Zero standalone image files on disk inside out_dir.
            disk_images = [p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in b7_review.IMAGE_EXTS]
            self.assertEqual(disk_images, [])

            html_text = (out_dir / "review.html").read_text(encoding="utf-8")
            csv_text = (out_dir / "b7_review_sheet.csv").read_text(encoding="utf-8-sig")
            readme_text = (out_dir / "README_REVIEWER.md").read_text(encoding="utf-8")
            stripped_html = b7_review.BASE64_DATA_URI_RE.sub("", html_text)

            for forbidden in (
                "Anon-", "0.91234", "0.77777", "0.98765", "0.08766",
                "cosine_sim", "joint_cost", "temporal_prior", "gt_id", "FAKE_GT_99",
                "CASE_OLD_SUP_1", "cam_12:T1", "cam_15:T5", "cam_23:T1", "cam_24:T5",
                "src_key", "dst_key", "review_mapping.json",
            ):
                self.assertNotIn(forbidden, stripped_html)
                self.assertNotIn(forbidden, csv_text)
                self.assertNotIn(forbidden, readme_text)

            payload = _extract_embedded_payload(html_text)
            self.assertEqual(len(payload["cases"]), 4)
            # Verify plaza uses paired_sync and corridor uses non_overlap
            sync_by_scene = {c["scene"]: c["sync_mode"] for c in payload["cases"]}
            self.assertEqual(sync_by_scene["corridor"], "non_overlap")
            self.assertEqual(sync_by_scene["plaza"], "paired_sync")

            # Verify quantitative head blur on embedded tight crop compared to original checkerboard head.
            orig_frame = _make_checkerboard_frame(boxes=[(180, 60, 260, 260)])
            orig_head_std = float(np.std(orig_frame[60:110, 180:260]))
            sample_case = payload["cases"][0]
            tight_img = _decode_data_uri(sample_case["frames_a"][0]["tight_img"])
            th = max(6, int(round(tight_img.shape[0] * 0.20)))
            blurred_head_std = float(np.std(tight_img[int(tight_img.shape[0] * 0.08) : int(tight_img.shape[0] * 0.08) + th, :]))
            self.assertLess(blurred_head_std, orig_head_std * 0.35, "Head region must be strongly blurred in memory")

            # Check stitched tracklet reconstruction covered both T1 and T3 in private mapping.
            mapping = json.loads((out_dir / "PRIVATE_KEY_DO_NOT_OPEN" / "review_mapping.json").read_text(encoding="utf-8"))
            member_lists = [m["src_member_keys"] for m in mapping["cases"].values() if m["src_key"].endswith(":T1")]
            self.assertTrue(any(len(ml) == 2 for ml in member_lists))

    def test_limit_balanced_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            r_cor = _build_synthetic_run(troot, "scout_corridor_b7", "cam_12", "cam_15", overlap=False)
            r_plz = _build_synthetic_run(troot, "scout_plaza_b7", "cam_23", "cam_24", overlap=True)
            out_dir = troot / "review_lim"
            summary = b7_review.build_review_package([r_cor, r_plz], out_dir, project_root=troot, limit=2, seed=42)
            self.assertEqual(summary["total_cases"], 2)
            self.assertEqual(summary["scene_counts"], {"corridor": 1, "plaza": 1})

    def test_overwrite_and_input_overlap_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            r_cor = _build_synthetic_run(troot, "scout_corridor_b7", "cam_12", "cam_15", overlap=False)
            existing = troot / "already_there"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                b7_review.build_review_package([r_cor], existing, project_root=troot)
            with self.assertRaises(ValueError):
                b7_review.build_review_package([r_cor], r_cor / "nested_out", project_root=troot)

    def test_unsafe_video_fallback_rejected_and_safe_tracked_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # Case A: blur_head=False with tracked_*.mp4 -> reject
            r_unblur = _build_synthetic_run(
                troot, "run_unblur", "cam_12", "cam_15", overlap=False,
                blur_head=False, create_frames=False, create_tracked_mp4=True,
            )
            with self.assertRaises(ValueError):
                b7_review.build_review_package([r_unblur], troot / "out_a", project_root=troot)

            # Case B: blur_head=True but ONLY global_*.mp4 -> reject
            r_global_only = _build_synthetic_run(
                troot, "run_global", "cam_12", "cam_15", overlap=False,
                blur_head=True, create_frames=False, create_tracked_mp4=False, create_global_mp4=True,
            )
            with self.assertRaises(ValueError):
                b7_review.build_review_package([r_global_only], troot / "out_b", project_root=troot)

            # Case C: blur_head=True and tracked_*.mp4 exists -> allowed
            r_safe_fb = _build_synthetic_run(
                troot, "run_safe", "cam_12", "cam_15", overlap=False,
                blur_head=True, create_frames=False, create_tracked_mp4=True, create_global_mp4=True,
            )
            summary = b7_review.build_review_package([r_safe_fb], troot / "out_c", project_root=troot, limit=1)
            self.assertEqual(summary["total_cases"], 1)
            self.assertTrue(all("video_tracked_blurred:" in v for v in summary["source_modes_used"].values()))

    def test_csv_readback_scoring_validation_and_no_recall_f1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            r_cor = _build_synthetic_run(troot, "scout_corridor_b7", "cam_12", "cam_15", overlap=False)
            r_plz = _build_synthetic_run(troot, "scout_plaza_b7", "cam_23", "cam_24", overlap=True)
            out_dir = troot / "review_score"
            b7_review.build_review_package([r_cor, r_plz], out_dir, project_root=troot)
            blank_csv = out_dir / "b7_review_sheet.csv"
            mapping_json = out_dir / "PRIVATE_KEY_DO_NOT_OPEN" / "review_mapping.json"

            # Blank CSV
            res_blank = b7_review.score_review_csv(blank_csv, mapping_json)
            self.assertEqual(res_blank["overall"]["reviewed_coverage"], 0.0)
            self.assertIsNone(res_blank["overall"]["predicted_edge_precision"])
            self.assertFalse(res_blank["overall"]["review_complete"])
            _assert_no_recall_or_f1(res_blank)

            # Read rows for partial & full tests
            with blank_csv.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))

            # Partial CSV (2/4 reviewed: 1 same, 1 diff)
            partial_csv = troot / "partial.csv"
            partial_rows = [dict(r) for r in rows]
            partial_rows[0]["judgment"] = "same_person"
            partial_rows[1]["judgment"] = "diff_person"
            with partial_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=b7_review.PUBLIC_CSV_COLUMNS)
                w.writeheader()
                w.writerows(partial_rows)
            h_before = _sha256_file(partial_csv)
            res_part = b7_review.score_review_csv(partial_csv, mapping_json)
            self.assertEqual(_sha256_file(partial_csv), h_before)
            self.assertEqual(res_part["overall"]["reviewed_coverage"], 0.5)
            self.assertEqual(res_part["overall"]["predicted_edge_precision"], 0.5)
            self.assertFalse(res_part["overall"]["review_complete"])
            _assert_no_recall_or_f1(res_part)

            # Complete CSV mixing English canonical and Chinese labels
            full_csv = troot / "full.csv"
            full_rows = [dict(r) for r in rows]
            cor_rows = [r for r in full_rows if r["scene"] == "corridor"]
            plz_rows = [r for r in full_rows if r["scene"] == "plaza"]
            cor_rows[0]["judgment"] = "相同"
            cor_rows[1]["judgment"] = "不同"
            plz_rows[0]["judgment"] = "same_person"
            plz_rows[1]["judgment"] = "无法判断"
            with full_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=b7_review.PUBLIC_CSV_COLUMNS)
                w.writeheader()
                w.writerows(full_rows)
            res_full = b7_review.score_review_csv(full_csv, mapping_json)
            self.assertEqual(res_full["overall"]["reviewed_coverage"], 1.0)
            self.assertTrue(res_full["overall"]["review_complete"])
            self.assertEqual(res_full["overall"]["same_person_count"], 2)
            self.assertEqual(res_full["overall"]["diff_person_count"], 1)
            self.assertEqual(res_full["overall"]["uncertain_count"], 1)
            self.assertEqual(res_full["overall"]["predicted_edge_precision"], round(2 / 3, 6))
            self.assertEqual(res_full["by_scene"]["corridor"]["predicted_edge_precision"], 0.5)
            self.assertEqual(res_full["by_scene"]["plaza"]["predicted_edge_precision"], 1.0)
            _assert_no_recall_or_f1(res_full)

            # Invalid cases: duplicate, unknown, missing, bad judgment, camera mismatch
            for tag, mutate in (
                ("dup", lambda rs: rs + [dict(rs[0])]),
                ("unk", lambda rs: [dict(rs[0], case_id="EDGE_999")] + rs[1:]),
                ("miss", lambda rs: rs[1:]),
                ("bad_j", lambda rs: [dict(rs[0], judgment="maybe")] + rs[1:]),
                ("bad_cam", lambda rs: [dict(rs[0], cam_a="cam_99")] + rs[1:]),
            ):
                bad_path = troot / f"bad_{tag}.csv"
                with bad_path.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=b7_review.PUBLIC_CSV_COLUMNS)
                    w.writeheader()
                    w.writerows(mutate([dict(r) for r in rows]))
                with self.assertRaises(ValueError, msg=f"Expected ValueError for case {tag}"):
                    b7_review.score_review_csv(bad_path, mapping_json)

    def test_cli_subprocess_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            r_cor = _build_synthetic_run(troot, "scout_corridor_b7", "cam_12", "cam_15", overlap=False)
            r_plz = _build_synthetic_run(troot, "scout_plaza_b7", "cam_23", "cam_24", overlap=True)
            out_dir = troot / "cli_out"
            score_json = troot / "score.json"

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["CAMPUS_MTMCT_ROOT"] = str(PROJECT_ROOT)

            p1 = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / "b7_review.py"), "--runs", str(r_cor), str(r_plz), "--out", str(out_dir), "--limit", "2"],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            gen_info = json.loads(p1.stdout)
            self.assertEqual(gen_info["total_cases"], 2)

            p2 = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "b7_review.py"),
                    "--score",
                    str(out_dir / "b7_review_sheet.csv"),
                    "--mapping",
                    str(out_dir / "PRIVATE_KEY_DO_NOT_OPEN" / "review_mapping.json"),
                    "--score-out",
                    str(score_json),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            scored = json.loads(score_json.read_text(encoding="utf-8"))
            self.assertEqual(scored["overall"]["total_predicted_edges"], 2)
            self.assertEqual(scored["overall"]["reviewed_coverage"], 0.0)
            _assert_no_recall_or_f1(scored)


if __name__ == "__main__":
    unittest.main()
