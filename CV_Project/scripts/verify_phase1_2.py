"""End-to-end verification for Phase 1 (YOLO + ByteTrack) and Phase 2 (OSNet + Cross-Cam Assoc)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.association.cross_camera import render_global_annotated_videos  # noqa: E402
from src.data_manager.video_loader import DataSourceError, FrameSource  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.privacy.anonymizer import blur_pedestrian_heads  # noqa: E402


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))
    return ok


def match_tracklet_to_gt(trk: dict, gt_cam_events: list[dict]) -> int | None:
    s0, e0 = trk["start_frame"], trk["end_frame"]
    best_id = None
    best_ov = 0
    for ev in gt_cam_events:
        ov = max(0, min(e0, ev["end_frame"]) - max(s0, ev["start_frame"]) + 1)
        if ov > best_ov:
            best_ov = ov
            best_id = ev["gt_id"]
    return best_id if best_ov >= 5 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 1 + Phase 2 end-to-end pipeline.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase1_2_demo_verify",
        help="Verification output directory (defaults to outputs/phase1_2_demo_verify).",
    )
    args = parser.parse_args()

    all_ok = True
    print("=== Phase 1 & Phase 2 End-to-End Verification ===")
    # 1. Error handling tests on FrameSource
    missing_ok = False
    try:
        FrameSource(PROJECT_ROOT / "data" / "does_not_exist_12345.mp4")
    except DataSourceError:
        missing_ok = True
    all_ok &= check("Error handling: missing video raises DataSourceError", missing_ok)

    corrupt_ok = False
    empty_dir_ok = False
    tmp_root = PROJECT_ROOT / ".cache" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        bad_mp4 = Path(td) / "corrupt.mp4"
        bad_mp4.write_bytes(b"not a valid video file")
        try:
            FrameSource(bad_mp4)
        except DataSourceError:
            corrupt_ok = True

        empty_dir = Path(td) / "empty_frames"
        empty_dir.mkdir()
        try:
            FrameSource(empty_dir)
        except DataSourceError:
            empty_dir_ok = True

    all_ok &= check("Error handling: corrupt video raises DataSourceError", corrupt_ok)
    all_ok &= check("Error handling: empty frames dir raises DataSourceError", empty_dir_ok)

    # 2. Frame-directory mode test (SCOUT-compatible)
    frames_dir = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01_frames"
    vid_path = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"
    dir_count = 0
    same_shape = False
    with FrameSource(frames_dir, fallback_fps=10.0) as fs_dir, FrameSource(vid_path, fallback_fps=10.0) as fs_vid:
        dir_frames = list(fs_dir.iter_frames())
        vid_frames = list(fs_vid.iter_frames(max_frames=len(dir_frames)))
        dir_count = len(dir_frames)
        same_shape = (
            fs_dir.mode == "frames_dir"
            and fs_vid.mode == "video"
            and dir_count == 20
            and len(vid_frames) == 20
            and dir_frames[0][2].shape == vid_frames[0][2].shape
        )
    all_ok &= check("Frame-directory mode matches video shape/count", same_shape, f"frames={dir_count}")

    # 3. Privacy head-blur unit check
    dummy = np.zeros((200, 120, 3), dtype=np.uint8)
    dummy[20:60, 40:80] = 255
    blurred = blur_pedestrian_heads(dummy, [(30.0, 10.0, 90.0, 180.0)], head_ratio=0.25, kernel_size=15)
    diff_head = float(np.abs(blurred[10:55, 30:90].astype(np.float32) - dummy[10:55, 30:90].astype(np.float32)).mean())
    diff_body = float(np.abs(blurred[100:170, 30:90].astype(np.float32) - dummy[100:170, 30:90].astype(np.float32)).mean())
    all_ok &= check("Privacy head blur modifies head only", diff_head > 5.0 and diff_body == 0.0, f"head_diff={diff_head:.2f}, body_diff={diff_body:.2f}")

    # 4. Run full Phase 1 + Phase 2 pipeline on demo_cameras.yaml
    out_dir = Path(args.out).resolve()
    # Only start in a newly allocated directory. Never erase a previous result.
    if out_dir.exists():
        print("Output already exists. Choose a new --out directory.")
        return 2
    out_dir.mkdir(parents=True, exist_ok=False)
    summary = run_pipeline(
        base_config_path=PROJECT_ROOT / "configs" / "base_config.yaml",
        cameras_config_path=PROJECT_ROOT / "configs" / "demo_cameras.yaml",
        out_dir=out_dir,
        blur_head=True,
        save_video=True,
        pooling="mean",
    )

    gt = json.loads((PROJECT_ROOT / "data" / "synthetic_demo" / "ground_truth.json").read_text(encoding="utf-8"))
    p1_dir = out_dir / "phase1_tracking"
    p2_dir = out_dir / "phase2_association"

    t_cam1 = json.loads((p1_dir / "tracks_cam_01.json").read_text(encoding="utf-8"))["tracklets"]
    t_cam2 = json.loads((p1_dir / "tracks_cam_02.json").read_text(encoding="utf-8"))["tracklets"]
    all_ok &= check(
        "Phase 1 tracklet counts (cam_01=3, cam_02=3)",
        len(t_cam1) == 3 and len(t_cam2) == 3,
        f"cam_01={len(t_cam1)}, cam_02={len(t_cam2)}",
    )

    # Map tracklet keys to GT IDs
    key_to_gt: dict[str, int | None] = {}
    for trk in t_cam1:
        key_to_gt[trk["tracklet_key"]] = match_tracklet_to_gt(trk, gt["cameras"]["cam_01"])
    for trk in t_cam2:
        key_to_gt[trk["tracklet_key"]] = match_tracklet_to_gt(trk, gt["cameras"]["cam_02"])
    print(f"[INFO] Tracklet->GT mapping: {key_to_gt}")

    # 5. OSNet embeddings & cosine similarity separation
    npz = np.load(p2_dir / "tracklet_embeddings.npz", allow_pickle=False)
    keys = [str(k) for k in npz["tracklet_keys"].tolist()]
    embs = npz["embeddings"]
    sim_mat = npz["similarity_matrix"]
    norms = np.linalg.norm(embs, axis=1)
    emb_ok = embs.ndim == 2 and embs.shape[1] == 512 and len(keys) == 6 and bool(np.allclose(norms, 1.0, atol=1e-4))
    all_ok &= check("OSNet tracklet embeddings shape (6x512) & unit norm", emb_ok, f"shape={embs.shape}, min_norm={norms.min():.5f}, max_norm={norms.max():.5f}")

    same_sims: list[float] = []
    diff_sims: list[float] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            gi, gj = key_to_gt.get(keys[i]), key_to_gt.get(keys[j])
            ci, cj = keys[i].split(":")[0], keys[j].split(":")[0]
            if ci == cj or gi is None or gj is None:
                continue
            if gi == gj:
                same_sims.append(float(sim_mat[i, j]))
            else:
                diff_sims.append(float(sim_mat[i, j]))
    mean_same = float(np.mean(same_sims)) if same_sims else 0.0
    mean_diff = float(np.mean(diff_sims)) if diff_sims else 0.0
    print(f"[INFO] Cross-cam cosine sim: same_id={[round(s, 4) for s in same_sims]} (mean={mean_same:.4f}), diff_id={[round(s, 4) for s in diff_sims]} (mean={mean_diff:.4f})")
    all_ok &= check("OSNet same-ID > diff-ID similarity margin", mean_same > mean_diff + 0.15, f"margin={mean_same - mean_diff:.4f}")

    # 6. Cross-camera association precision & recall
    gid_payload = json.loads((p2_dir / "global_identities.json").read_text(encoding="utf-8"))
    links = gid_payload["links"]
    tp = 0
    fp = 0
    matched_gt_ids: set[int] = set()
    for lnk in links:
        sg = key_to_gt.get(lnk["src_key"])
        dg = key_to_gt.get(lnk["dst_key"])
        if sg is not None and dg is not None and sg == dg and sg in gt["true_cross_camera_ids"]:
            tp += 1
            matched_gt_ids.add(sg)
        else:
            fp += 1
    expected_total = len(gt["true_cross_camera_ids"])
    precision = tp / max(1, tp + fp)
    recall = len(matched_gt_ids) / max(1, expected_total)
    total_ids = gid_payload["total_identities"]
    assoc_ok = (tp == expected_total and fp == 0 and total_ids == gt["expected_global_identities"])
    all_ok &= check(
        "Cross-camera association exact match (P=1.0, R=1.0, 4 global IDs)",
        assoc_ok,
        f"tp={tp}, fp={fp}, P={precision:.2f}, R={recall:.2f}, global_ids={total_ids}",
    )

    # 7. Check all required artifacts exist & non-empty
    required_files = [
        p1_dir / "tracks_cam_01.json",
        p1_dir / "tracks_cam_01.csv",
        p1_dir / "tracked_cam_01.mp4",
        p1_dir / "tracks_cam_02.json",
        p1_dir / "tracks_cam_02.csv",
        p1_dir / "tracked_cam_02.mp4",
        p2_dir / "global_identities.json",
        p2_dir / "cross_camera_matches.csv",
        p2_dir / "tracklet_embeddings.npz",
        p2_dir / "cross_camera_matches.png",
        p2_dir / "global_cam_01.mp4",
        p2_dir / "global_cam_02.mp4",
        out_dir / "run_summary.json",
    ]
    missing_artifacts = [str(p) for p in required_files if not p.exists() or p.stat().st_size == 0]
    all_ok &= check(
        f"All {len(required_files)} pipeline artifacts exist & non-empty",
        len(missing_artifacts) == 0,
        "all OK" if not missing_artifacts else f"missing={missing_artifacts}",
    )

    # 8. Privacy blur rendering smoke test on full videos
    blur_out = out_dir / "phase2_blur_check"
    blur_summary = run_pipeline(
        base_config_path=PROJECT_ROOT / "configs" / "base_config.yaml",
        cameras_config_path=PROJECT_ROOT / "configs" / "demo_cameras.yaml",
        out_dir=blur_out,
        blur_head=True,
        save_video=True,
        max_frames=30,
    )
    blur_vids_ok = all(
        Path(p).exists() and Path(p).stat().st_size > 1000 for p in blur_summary["global_videos"].values()
    )
    all_ok &= check("Privacy --blur-head video rendering smoke test", blur_vids_ok, f"videos={len(blur_summary['global_videos'])}")

    print("=== SUMMARY:", "ALL PASS" if all_ok else "SOME CHECKS FAILED", "===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
