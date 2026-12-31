"""CPU-only reproducible builder for Plaza A3 cross-camera replay (`outputs/scout_plaza_a3`).

Reuses ONLY single-camera raw tracks, raw embeddings/quality scores, and real timestamps
from `outputs/scout_plaza_replay`, plus the SHA256-verified frozen Stage 1 `qa_r2` YAML
parameters. Runs the real same-camera stitcher, slanted-plane + skew-ray geometry cost
evaluator (`soft_full`), and augmented Hungarian cross-camera associator from scratch on CPU.

NEVER uses existing `qa_r2` run outputs as solver input (optional `--verify-ref-a3` is read
STRICTLY after solving for edge-by-edge audit only). NEVER copies pre-rendered videos with
old burned-in IDs. Renders brand-new head-blurred global & local videos directly from SCOUT
source frames with zero raw-crop retention.
"""

from __future__ import annotations

import os

# Use CPU for the standalone builder without hiding GPUs from importing processes.
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.analytics.metrics_analytics import analyze_run  # noqa: E402
from src.association.cross_camera import (  # noqa: E402
    CrossCameraAssociator,
    _color_for_anon_id,
    export_association_results,
)
from src.association.geometry_cost import (  # noqa: E402
    GeometryCostConfig,
    GeometryCostEvaluator,
)
from src.association.stitching import stitch_same_camera_tracklets_with_map  # noqa: E402
from src.association.topology import CameraTopology  # noqa: E402
from src.data_manager.schemas import CameraStreamSpec, Tracklet, TrackObservation  # noqa: E402
from src.data_manager.video_loader import FrameSource, compute_shared_t0, load_cameras_config  # noqa: E402
from src.geometry.calibration import SlantedPlane, load_calibration  # noqa: E402
from src.privacy.anonymizer import AnonymousIdManager  # noqa: E402
from src.tracking.annotations import FrameAnnotator  # noqa: E402

DEFAULT_SOURCE_REPLAY = Path("outputs/scout_plaza_replay")
DEFAULT_OUT_DIR = Path("outputs/scout_plaza_a3")
DEFAULT_CAMERAS_CONFIG = Path("configs/scout_plaza_cam23_24.yaml")
DEFAULT_FROZEN_YAML = Path("experiments/geo_stage1/configs/frozen_stage1_params.yaml")
DEFAULT_FROZEN_SHA = Path("experiments/geo_stage1/configs/frozen_stage1_params.sha256")
DEFAULT_VERIFY_REF_A3 = Path(
    "experiments/geo_stage1/runs/test/qa_r2/a3/phase2_association/global_identities.json"
)
DEFAULT_BLUR_KERNEL_SIZE = 25


def _resolve_under_root(path_arg: str | Path, root: Path = PROJECT_ROOT) -> Path:
    p = Path(path_arg)
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def _norm_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _color_for_local_id(track_id: int | str) -> tuple[int, int, int]:
    """Deterministic BGR palette for single-camera local track IDs."""
    palette = [
        (59, 130, 246),
        (16, 185, 129),
        (245, 158, 11),
        (239, 68, 68),
        (168, 85, 247),
        (6, 182, 212),
        (249, 115, 22),
        (132, 204, 22),
        (99, 102, 241),
        (236, 72, 153),
    ]
    idx = int(track_id) if isinstance(track_id, int) else sum(ord(ch) for ch in str(track_id))
    r, g, b = palette[idx % len(palette)]
    return (b, g, r)


def _load_verified_frozen_yaml(frozen_yaml: Path, frozen_sha: Path) -> tuple[dict[str, Any], str]:
    """Read frozen YAML bytes once, verify SHA256 on those exact bytes, and parse YAML from them."""
    if not frozen_yaml.is_file() or not frozen_sha.is_file():
        raise FileNotFoundError(
            f"Frozen Stage 1 config or SHA256 file missing: {frozen_yaml}, {frozen_sha}"
        )
    expected = frozen_sha.read_text(encoding="utf-8").strip().split()[0].lower()
    raw_bytes = frozen_yaml.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest().lower()
    if actual != expected:
        raise ValueError(
            f"Frozen Stage 1 YAML SHA256 mismatch: expected={expected}, actual={actual} ({frozen_yaml})"
        )
    payload = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Frozen YAML did not parse to a mapping: {frozen_yaml}")
    for key in ("cameras", "calibration_paths", "plane", "association", "geometry_base_params", "methods"):
        if key not in payload:
            raise ValueError(f"Frozen YAML missing required key '{key}': {frozen_yaml}")
    a3_mode = str(payload["methods"].get("a3", "")).strip()
    if a3_mode != "soft_full":
        raise ValueError(f"Expected frozen methods.a3 == 'soft_full', got {a3_mode!r}")
    return payload, actual


def _load_source_raw_tracklets(
    source_dir: Path,
    cameras: list[str],
    max_frames: int | None = None,
) -> tuple[dict[str, Any], list[Tracklet], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Load raw single-camera tracks, real timestamps, embeddings, and quality scores from replay."""
    summary_path = source_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Source replay run_summary.json missing: {summary_path}")
    src_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not bool(src_summary.get("use_real_timestamps", False)):
        raise ValueError("Source replay must have use_real_timestamps=True")
    if not bool(src_summary.get("blur_head", False)):
        raise ValueError("Source replay must have blur_head=True")
    if bool(src_summary.get("retain_raw_crops", False)):
        raise ValueError("Source replay must have retain_raw_crops=False")

    raw_npz_path = source_dir / "phase2_association" / "raw_tracklet_embeddings.npz"
    if not raw_npz_path.is_file():
        raise FileNotFoundError(f"Source raw embeddings NPZ missing: {raw_npz_path}")
    with np.load(raw_npz_path, allow_pickle=False) as npz:
        raw_keys = [str(k) for k in npz["tracklet_keys"].tolist()]
        raw_emb_mat = npz["embeddings"].astype(np.float32)
        if "quality_scores" not in npz.files:
            raise ValueError(f"Source raw_tracklet_embeddings.npz lacks quality_scores: {raw_npz_path}")
        raw_q_arr = npz["quality_scores"].astype(np.float32)
        raw_sim_mat = (
            npz["similarity_matrix"].astype(np.float32)
            if "similarity_matrix" in npz.files
            else np.clip(raw_emb_mat @ raw_emb_mat.T, -1.0, 1.0).astype(np.float32)
        )

    emb_map = {k: raw_emb_mat[i] for i, k in enumerate(raw_keys)}
    q_map = {k: float(raw_q_arr[i]) for i, k in enumerate(raw_keys)}

    raw_tracklets: list[Tracklet] = []
    track_payloads: dict[str, dict[str, Any]] = {}
    for cam in cameras:
        t_path = source_dir / "phase1_tracking" / f"tracks_{cam}.json"
        if not t_path.is_file():
            raise FileNotFoundError(f"Source single-camera tracks missing: {t_path}")
        payload = json.loads(t_path.read_text(encoding="utf-8"))
        track_payloads[cam] = payload
        for td in payload.get("tracklets") or []:
            obs_items = []
            for o in td.get("observations") or []:
                fi = int(o["frame_idx"])
                if max_frames is not None and fi >= int(max_frames):
                    continue
                obs_items.append(
                    TrackObservation(
                        frame_idx=fi,
                        timestamp_sec=float(o["timestamp_sec"]),
                        bbox_xyxy=tuple(float(x) for x in o["bbox_xyxy"]),
                        conf=float(o["conf"]),
                        source_frame=int(o.get("source_frame", -1)),
                        timestamp_valid=bool(o.get("timestamp_valid", True)),
                    )
                )
            if not obs_items:
                continue
            tk = str(td["tracklet_key"])
            raw_tracklets.append(
                Tracklet(
                    camera_id=str(td["camera_id"]),
                    local_track_id=int(td["local_track_id"]),
                    observations=obs_items,
                    embedding=emb_map.get(tk),
                    best_crop_path=None,  # Strictly never retain/persist raw crops
                    quality_score=q_map.get(tk, 0.0),
                )
            )

    raw_npz_arrays = {
        "tracklet_keys": np.asarray(raw_keys),
        "embeddings": raw_emb_mat,
        "similarity_matrix": raw_sim_mat,
        "quality_scores": raw_q_arr,
    }
    return src_summary, raw_tracklets, track_payloads, raw_npz_arrays


def _rewrite_obj_paths(obj: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(obj, str):
        out = obj
        for old, new in replacements:
            if old in out:
                out = out.replace(old, new)
        return out
    if isinstance(obj, list):
        return [_rewrite_obj_paths(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_obj_paths(v, replacements) for k, v in obj.items()}
    return obj


def _rewrite_staging_paths(staging_dir: Path, target_dir: Path) -> None:
    pairs = [
        (str(staging_dir), str(target_dir)),
        (staging_dir.as_posix(), target_dir.as_posix()),
    ]
    uniq: list[tuple[str, str]] = []
    seen: set[str] = set()
    for old, new in sorted(pairs, key=lambda x: len(x[0]), reverse=True):
        if old and old != new and old not in seen:
            seen.add(old)
            uniq.append((old, new))

    json_files = [
        staging_dir / "run_summary.json",
        staging_dir / "analytics" / "analytics_summary.json",
        staging_dir / "phase2_association" / "a3_verification.json",
    ]
    p1_dir = staging_dir / "phase1_tracking"
    if p1_dir.is_dir():
        json_files.extend(sorted(p1_dir.glob("tracks_*.json")))

    for jf in json_files:
        if not jf.is_file():
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        jf.write_text(json.dumps(_rewrite_obj_paths(data, uniq), indent=2, ensure_ascii=False), encoding="utf-8")


def _render_fresh_blurred_videos(
    specs: list[CameraStreamSpec],
    raw_tracklets: list[Tracklet],
    stitched_tracklets: list[Tracklet],
    tracklet_to_anon: dict[str, str],
    p1_dir: Path,
    p2_dir: Path,
    blur_kernel_size: int,
    t0_sec: float | None,
) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """Render fresh head-blurred local & global MP4s in a single pass from original source frames."""
    global_by_cam_frame: dict[str, dict[int, list[tuple[str, tuple[float, float, float, float], float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    local_by_cam_frame: dict[str, dict[int, list[tuple[int, tuple[float, float, float, float], float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for trk in stitched_tracklets:
        if trk.tracklet_key not in tracklet_to_anon:
            raise KeyError(
                f"Stitched tracklet '{trk.tracklet_key}' missing from tracklet_to_anon; refusing to leak local ID"
            )
        anon_id = tracklet_to_anon[trk.tracklet_key]
        for obs in trk.observations:
            global_by_cam_frame[trk.camera_id][obs.frame_idx].append((anon_id, obs.bbox_xyxy, obs.conf))

    for trk in raw_tracklets:
        for obs in trk.observations:
            local_by_cam_frame[trk.camera_id][obs.frame_idx].append((trk.local_track_id, obs.bbox_xyxy, obs.conf))

    global_videos: dict[str, str] = {}
    local_videos: dict[str, str] = {}
    frame_counts: dict[str, int] = {}

    for spec in specs:
        g_out = p2_dir / f"global_{spec.camera_id}.mp4"
        l_out = p1_dir / f"tracked_{spec.camera_id}.mp4"
        g_painter = FrameAnnotator(
            spec.camera_id,
            _color_for_anon_id,
            global_ids=True,
            blur_head=True,
            blur_kernel_size=blur_kernel_size,
        )
        l_painter = FrameAnnotator(
            spec.camera_id,
            _color_for_local_id,
            global_ids=False,
            blur_head=True,
            blur_kernel_size=blur_kernel_size,
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        written = 0
        with FrameSource.from_spec(spec, use_real_timestamps=True, t0_sec=t0_sec) as src:
            g_writer = cv2.VideoWriter(str(g_out), fourcc, src.fps, (src.width, src.height))
            l_writer = cv2.VideoWriter(str(l_out), fourcc, src.fps, (src.width, src.height))
            if not g_writer.isOpened() or not l_writer.isOpened():
                g_writer.release()
                l_writer.release()
                raise RuntimeError(f"Failed to open VideoWriter for {spec.camera_id}: {g_out}, {l_out}")
            try:
                g_map = global_by_cam_frame.get(spec.camera_id, {})
                l_map = local_by_cam_frame.get(spec.camera_id, {})
                for frame_idx, ts_sec, frame in src.iter_frames(max_frames=spec.max_frames):
                    g_writer.write(g_painter.render(frame, frame_idx, ts_sec, g_map.get(frame_idx, [])))
                    l_writer.write(l_painter.render(frame, frame_idx, ts_sec, l_map.get(frame_idx, [])))
                    written += 1
            finally:
                g_writer.release()
                l_writer.release()
        global_videos[spec.camera_id] = str(g_out)
        local_videos[spec.camera_id] = str(l_out)
        frame_counts[spec.camera_id] = written
        print(f"[build_a3_replay] Rendered fresh blurred videos for {spec.camera_id}: {written} frames")
    return global_videos, local_videos, frame_counts


def _verify_against_frozen_a3(
    links: list[Any],
    raw_to_stitched: dict[str, str],
    tracklet_to_anon: dict[str, str],
    ref_path: Path,
) -> dict[str, Any]:
    """Post-hoc verification ONLY: compare freshly solved A3 edges against frozen qa_r2 A3."""
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference frozen A3 file missing for verification: {ref_path}")
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    new_edges = {_norm_pair(lk.src_key, lk.dst_key): lk for lk in links}
    ref_edges = {_norm_pair(lk["src_key"], lk["dst_key"]): lk for lk in ref_data.get("links") or []}

    only_new = sorted(f"{a}<->{b}" for a, b in (set(new_edges) - set(ref_edges)))
    only_ref = sorted(f"{a}<->{b}" for a, b in (set(ref_edges) - set(new_edges)))
    common = set(new_edges) & set(ref_edges)

    max_delta_cos = (
        max(abs(float(new_edges[p].cosine_sim) - float(ref_edges[p]["cosine_sim"])) for p in common)
        if common
        else 0.0
    )
    max_delta_joint = (
        max(
            abs(float(new_edges[p].joint_cost) - float(ref_edges[p]["joint_cost"]))
            for p in common
            if new_edges[p].joint_cost is not None and ref_edges[p].get("joint_cost") is not None
        )
        if common
        else 0.0
    )
    exact_edges = (len(new_edges) == len(ref_edges) == 22) and not only_new and not only_ref
    same_r2s = raw_to_stitched == (ref_data.get("raw_to_stitched") or {})
    same_anon = tracklet_to_anon == (ref_data.get("tracklet_to_anon") or {})

    report = {
        "ref_path": str(ref_path),
        "new_links_count": len(new_edges),
        "ref_links_count": len(ref_edges),
        "exact_22_edges_match": exact_edges,
        "only_in_new": only_new,
        "only_in_ref": only_ref,
        "same_raw_to_stitched": same_r2s,
        "same_tracklet_to_anon": same_anon,
        "max_abs_delta_cos_sim": round(max_delta_cos, 8),
        "max_abs_delta_joint_cost": round(max_delta_joint, 8),
        "edge_pairs": sorted(f"{a}<->{b}" for a, b in new_edges),
    }
    if not exact_edges:
        raise RuntimeError(
            f"A3 edge verification FAILED against frozen qa_r2 A3: "
            f"new={len(new_edges)}, ref={len(ref_edges)}, only_new={only_new}, only_ref={only_ref}"
        )
    return report


def build_a3_replay(
    source_replay: str | Path = DEFAULT_SOURCE_REPLAY,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    cameras_config: str | Path = DEFAULT_CAMERAS_CONFIG,
    frozen_yaml: str | Path = DEFAULT_FROZEN_YAML,
    frozen_sha: str | Path = DEFAULT_FROZEN_SHA,
    verify_ref_a3: str | Path | None = DEFAULT_VERIFY_REF_A3,
    skip_video: bool = False,
    max_frames: int | None = None,
    blur_kernel_size: int = DEFAULT_BLUR_KERNEL_SIZE,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run CPU-only A3 stitching, geometry evaluation, association, video rendering & analytics."""
    t_start = time.perf_counter()
    root = resolve_project_root(project_root)
    src_dir = _resolve_under_root(source_replay, root)
    target_dir = _resolve_under_root(out_dir, root)
    cam_cfg_path = _resolve_under_root(cameras_config, root)
    f_yaml_path = _resolve_under_root(frozen_yaml, root)
    f_sha_path = _resolve_under_root(frozen_sha, root)
    ref_path = _resolve_under_root(verify_ref_a3, root) if verify_ref_a3 else None

    if target_dir == src_dir:
        raise ValueError(f"Output directory must not equal source replay directory: {target_dir}")
    if target_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {target_dir}")
    if max_frames is not None and int(max_frames) <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")

    # 1) Verify & load frozen Stage 1 qa_r2 YAML bytes once
    frozen_payload, frozen_sha_val = _load_verified_frozen_yaml(f_yaml_path, f_sha_path)
    cameras = [str(c) for c in frozen_payload["cameras"]]
    assoc_p = frozen_payload["association"]
    geom_mode = str(frozen_payload["methods"]["a3"])

    # 2) Load ONLY single-camera raw tracks, real timestamps & embeddings from source replay
    src_summary, raw_tracklets, track_payloads, raw_npz_arrays = _load_source_raw_tracklets(
        src_dir, cameras=cameras, max_frames=max_frames
    )
    dataset_meta, specs, edges = load_cameras_config(cam_cfg_path)
    if max_frames is not None:
        for spec in specs:
            spec.max_frames = int(max_frames)
    shared_t0 = (src_summary.get("dataset") or {}).get("shared_t0_sec")
    if shared_t0 is None:
        shared_t0 = compute_shared_t0(specs, use_real_timestamps=True)
    else:
        shared_t0 = float(shared_t0)
        dataset_meta["shared_t0_sec"] = shared_t0

    # 3) Real same-camera stitching, topology, 3D geometry evaluator & Hungarian association (CPU)
    stitched_tracklets, raw_to_stitched = stitch_same_camera_tracklets_with_map(
        raw_tracklets,
        max_gap_sec=float(assoc_p["stitch_max_gap_sec"]),
        min_sim=float(assoc_p["stitch_min_sim"]),
        max_speed_px_per_sec=float(assoc_p["stitch_max_speed_px_per_sec"]),
    )
    default_tw = assoc_p.get("default_time_window_sec") or [0.0, 60.0]
    topology = CameraTopology(
        edges=edges,
        default_time_window_sec=(float(default_tw[0]), float(default_tw[1])),
        use_topology=True,
        min_overlap_sec=float(assoc_p.get("overlap_min_sec", 0.0)),
        sync_tolerance_sec=float(assoc_p.get("overlap_sync_tolerance_sec", 0.5)),
        temporal_priors=assoc_p.get("temporal_priors"),
    )
    calibs = {
        cid: load_calibration(resolve_path_token(frozen_payload["calibration_paths"][cid], project_root=root), cid)
        for cid in cameras
    }
    plane = SlantedPlane.from_dict(frozen_payload["plane"])
    gcfg = GeometryCostConfig.from_dict({"mode": geom_mode, **frozen_payload["geometry_base_params"]})
    geo_eval = GeometryCostEvaluator(calibrations=calibs, plane=plane, config=gcfg)

    associator = CrossCameraAssociator(
        topology=topology,
        similarity_threshold=float(assoc_p["similarity_threshold"]),
        use_hungarian=True,
        assignment_mode=str(assoc_p["assignment_mode"]),
        temporal_prior_weight=float(assoc_p["temporal_prior_weight"]),
        transitive_consistency_check=bool(assoc_p["transitive_consistency_check"]),
        geometry_evaluator=geo_eval,
    )
    assoc_result = associator.associate(stitched_tracklets, id_manager=AnonymousIdManager(prefix="Anon-"))
    for rk, sk in raw_to_stitched.items():
        if rk not in assoc_result["tracklet_to_anon"] and sk in assoc_result["tracklet_to_anon"]:
            assoc_result["tracklet_to_anon"][rk] = assoc_result["tracklet_to_anon"][sk]
    assoc_result["raw_to_stitched"] = dict(raw_to_stitched)

    # 4) Post-hoc edge verification strictly AFTER solving
    verification: dict[str, Any]
    if ref_path is not None and max_frames is None:
        verification = _verify_against_frozen_a3(
            assoc_result["links"],
            raw_to_stitched,
            assoc_result["tracklet_to_anon"],
            ref_path,
        )
        print(
            f"[build_a3_replay] Post-hoc frozen A3 check PASS: "
            f"{verification['new_links_count']}/{verification['ref_links_count']} exact edges, "
            f"max|d_cos|={verification['max_abs_delta_cos_sim']}, "
            f"max|d_joint|={verification['max_abs_delta_joint_cost']}"
        )
    else:
        verification = {"skipped": True, "reason": "max_frames set or verify_ref_a3 disabled"}

    # 5) Write everything into an atomic staging directory
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = target_dir.parent / f".staging_{target_dir.name}_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    try:
        p1_dir = staging_dir / "phase1_tracking"
        p2_dir = staging_dir / "phase2_association"
        p1_dir.mkdir(parents=True, exist_ok=True)
        p2_dir.mkdir(parents=True, exist_ok=True)

        # Phase 1 tracks (updated local v1.1.8 paths; copy CSVs only for full range)
        spec_by_cam = {s.camera_id: s for s in specs}
        cam_stats_out: list[dict[str, Any]] = []
        for cam in cameras:
            spec = spec_by_cam[cam]
            src_payload = track_payloads[cam]
            stats_copy = dict(src_payload["stats"])
            stats_copy["source_path"] = str(Path(spec.source_path))
            stats_copy["video_path"] = str(p1_dir / f"tracked_{cam}.mp4") if not skip_video else None
            stats_copy["json_path"] = str(p1_dir / f"tracks_{cam}.json")
            stats_copy["csv_path"] = str(p1_dir / f"tracks_{cam}.csv")
            stats_copy["blur_head"] = True
            stats_copy["retain_raw_crops"] = False

            filtered_trks = []
            for td in src_payload.get("tracklets") or []:
                obs_list = td.get("observations") or []
                if max_frames is not None:
                    obs_list = [o for o in obs_list if int(o["frame_idx"]) < int(max_frames)]
                if not obs_list:
                    continue
                td_copy = dict(td)
                td_copy["observations"] = obs_list
                td_copy["best_crop_path"] = None
                td_copy["start_frame"] = int(obs_list[0]["frame_idx"])
                td_copy["end_frame"] = int(obs_list[-1]["frame_idx"])
                td_copy["start_time_sec"] = float(obs_list[0]["timestamp_sec"])
                td_copy["end_time_sec"] = float(obs_list[-1]["timestamp_sec"])
                td_copy["duration_sec"] = round(td_copy["end_time_sec"] - td_copy["start_time_sec"], 4)
                td_copy["num_obs"] = len(obs_list)
                filtered_trks.append(td_copy)

            if max_frames is not None:
                stats_copy["processed_frames"] = min(int(stats_copy.get("processed_frames", 0)), int(max_frames))
                stats_copy["tracklets_count"] = len(filtered_trks)
                if stats_copy.get("frame_timestamps_sec"):
                    stats_copy["frame_timestamps_sec"] = list(stats_copy["frame_timestamps_sec"])[: int(max_frames)]
                if stats_copy.get("source_frame_ids"):
                    stats_copy["source_frame_ids"] = list(stats_copy["source_frame_ids"])[: int(max_frames)]
                if stats_copy.get("frame_timestamp_valid"):
                    stats_copy["frame_timestamp_valid"] = list(stats_copy["frame_timestamp_valid"])[: int(max_frames)]

            (p1_dir / f"tracks_{cam}.json").write_text(
                json.dumps({"stats": stats_copy, "tracklets": filtered_trks}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            src_csv = src_dir / "phase1_tracking" / f"tracks_{cam}.csv"
            if src_csv.is_file() and max_frames is None:
                shutil.copy2(src_csv, p1_dir / f"tracks_{cam}.csv")
            cam_stats_out.append(stats_copy)

        # Phase 2 embeddings, association tables, privacy-safe match gallery & audit files
        raw_npz_out = p2_dir / "raw_tracklet_embeddings.npz"
        np.savez_compressed(raw_npz_out, **raw_npz_arrays)
        exported_files = export_association_results(
            assoc_result,
            stitched_tracklets,
            p2_dir,
            raw_to_stitched=raw_to_stitched,
        )
        exported_files["raw_tracklet_embeddings_npz"] = str(raw_npz_out)

        (p2_dir / "candidate_audit.json").write_text(
            json.dumps(
                {
                    "method": "a3",
                    "geometry_mode": geom_mode,
                    "frozen_stage1_sha256": frozen_sha_val,
                    "candidate_count": len(assoc_result["candidate_audit"]),
                    "candidates": assoc_result["candidate_audit"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (p2_dir / "assignment_audit.json").write_text(
            json.dumps(
                {
                    "method": "a3",
                    "geometry_mode": geom_mode,
                    "frozen_stage1_sha256": frozen_sha_val,
                    "camera_pairs": assoc_result["assignment_audit"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (p2_dir / "a3_verification.json").write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "source_replay": str(src_dir),
                    "frozen_yaml": str(f_yaml_path),
                    "frozen_stage1_sha256": frozen_sha_val,
                    "solver_inputs": "source replay single-camera tracks + raw_tracklet_embeddings.npz + real timestamps + frozen Stage 1 qa_r2 YAML",
                    "post_hoc_verification": verification,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Render brand-new head-blurred global & local videos directly from SCOUT source frames
        global_videos: dict[str, str] = {}
        local_videos: dict[str, str] = {}
        rendered_counts: dict[str, int] = {}
        if not skip_video:
            global_videos, local_videos, rendered_counts = _render_fresh_blurred_videos(
                specs=specs,
                raw_tracklets=raw_tracklets,
                stitched_tracklets=stitched_tracklets,
                tracklet_to_anon=assoc_result["tracklet_to_anon"],
                p1_dir=p1_dir,
                p2_dir=p2_dir,
                blur_kernel_size=blur_kernel_size,
                t0_sec=shared_t0,
            )

        if (p2_dir / "crops").exists():
            raise RuntimeError("Privacy violation: raw crops directory unexpectedly created")

        elapsed_sec = round(time.perf_counter() - t_start, 4)
        summary: dict[str, Any] = {
            "dataset": dataset_meta,
            "runtime_devices": {
                "detector": "reused_from_scout_plaza_replay",
                "reid": "reused_from_scout_plaza_replay",
                "association_geometry": "cpu",
            },
            "detector_sizes": src_summary.get("detector_sizes", [640]),
            "base_config": str(f_yaml_path),
            "cameras_config": str(cam_cfg_path),
            "output_dir": str(target_dir),
            "source_replay_run_id": src_dir.name,
            "association_scheme": "a3",
            "frozen_stage1_sha256": frozen_sha_val,
            "use_real_timestamps": True,
            "blur_head": True,
            "blur_kernel_size": int(blur_kernel_size),
            "retain_raw_crops": False,
            "pooling": src_summary.get("pooling", "quality_weighted"),
            "flip_tta": bool(src_summary.get("flip_tta", False)),
            "similarity_threshold": float(assoc_p["similarity_threshold"]),
            "assignment_mode": str(assoc_p["assignment_mode"]),
            "temporal_prior_weight": float(assoc_p["temporal_prior_weight"]),
            "temporal_priors_count": len(topology.temporal_priors),
            "enable_same_cam_stitching": True,
            "transitive_consistency_check": bool(assoc_p["transitive_consistency_check"]),
            "geometry_enabled": True,
            "geometry_mode": geom_mode,
            "total_elapsed_sec": elapsed_sec,
            "peak_vram_mb": None,
            "cameras": cam_stats_out,
            "raw_tracklets_count": len(raw_tracklets),
            "total_tracklets": len(stitched_tracklets),
            "total_identities": len(assoc_result["identities"]),
            "cross_camera_identities": sum(1 for gid in assoc_result["identities"] if len(gid.cameras) > 1),
            "total_links": len(assoc_result["links"]),
            "exported_files": exported_files,
            "global_videos": global_videos,
            "local_videos": local_videos,
            "rendered_frame_counts": rendered_counts,
            "a3_frozen_verification": verification,
            "review_score_scope_note": (
                "人工评测页中的 A3 52 对人工复核分数仅适用于冻结的 Stage 1 实验候选池，"
                "不直接等同于当前完整回放视频或新建任务的通用准确率。"
            ),
        }
        summary_path = staging_dir / "run_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # Analytics computed strictly from new A3 global_identities.json
        analytics_res = analyze_run(staging_dir)
        summary["analytics_summary_path"] = str(staging_dir / "analytics" / "analytics_summary.json")
        summary["analytics_files"] = {
            **analytics_res.get("data_files", {}),
            "charts": analytics_res.get("charts", {}),
        }
        summary["total_elapsed_sec"] = round(time.perf_counter() - t_start, 4)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # Normalize staging paths to target_dir and atomically commit
        _rewrite_staging_paths(staging_dir, target_dir)
        staging_dir.rename(target_dir)

        final_summary = json.loads((target_dir / "run_summary.json").read_text(encoding="utf-8"))
        print(
            f"[build_a3_replay] DONE in {final_summary['total_elapsed_sec']}s -> {target_dir} | "
            f"identities={final_summary['total_identities']} (cross_cam={final_summary['cross_camera_identities']}), "
            f"links={final_summary['total_links']}"
        )
        return final_summary
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CPU-only Plaza A3 replay from scout_plaza_replay")
    parser.add_argument("--source-replay", default=str(DEFAULT_SOURCE_REPLAY))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--cameras-config", default=str(DEFAULT_CAMERAS_CONFIG))
    parser.add_argument("--frozen-yaml", default=str(DEFAULT_FROZEN_YAML))
    parser.add_argument("--frozen-sha", default=str(DEFAULT_FROZEN_SHA))
    parser.add_argument("--verify-ref-a3", default=str(DEFAULT_VERIFY_REF_A3))
    parser.add_argument("--no-verify", action="store_true", help="Skip post-hoc check against frozen qa_r2 A3")
    parser.add_argument("--skip-video", action="store_true", help="Skip MP4 rendering (for fast tests)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for testing")
    parser.add_argument("--blur-kernel-size", type=int, default=DEFAULT_BLUR_KERNEL_SIZE)
    args = parser.parse_args()

    build_a3_replay(
        source_replay=args.source_replay,
        out_dir=args.out_dir,
        cameras_config=args.cameras_config,
        frozen_yaml=args.frozen_yaml,
        frozen_sha=args.frozen_sha,
        verify_ref_a3=None if args.no_verify else args.verify_ref_a3,
        skip_video=bool(args.skip_video),
        max_frames=args.max_frames,
        blur_kernel_size=int(args.blur_kernel_size),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
