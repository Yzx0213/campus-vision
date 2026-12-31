"""Reproducible runner for Stage 0 Plaza 3D geometry preparation.

Steps:
  --step val    : Run persistent Plaza Val (3000..4199, 1200 frames/cam) + fit Val slanted plane.
  --step a0     : Recompute A0 stitching + cross-camera association from frozen B5 raw inputs.
  --step audit  : Audit all 24 B5 links using full stitched member observations + Val plane + skew rays.
  --step blind  : Build local offline head-blurred blind human review package.
  --step all    : Execute val -> a0 -> audit -> blind sequentially.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.association.cross_camera import (  # noqa: E402
    CrossCameraAssociator,
    export_association_results,
)
from src.association.stitching import (  # noqa: E402
    resolve_stitching_provenance,
    stitch_same_camera_tracklets_with_map,
)
from src.association.topology import CameraTopology  # noqa: E402
from src.data_manager.schemas import Tracklet, TrackObservation  # noqa: E402
from src.data_manager.video_loader import load_cameras_config  # noqa: E402
from src.evaluation.mtmct_metrics import map_tracklets_to_gt  # noqa: E402
from src.evaluation.scout_gt import load_scout_mot_gt  # noqa: E402
from src.geometry.calibration import (  # noqa: E402
    UNDISTORT_CRITERIA,
    CameraCalibration,
    load_calibration,
)
from src.pipeline import run_pipeline  # noqa: E402
from src.privacy.anonymizer import AnonymousIdManager, blur_pedestrian_heads  # noqa: E402
from src.reid.osnet_extractor import (  # noqa: E402
    _sample_observation_indices,
    compute_crop_quality,
)

STAGE0_DIR = PROJECT_ROOT / "experiments" / "geo_stage0"
CFG_VAL_BASE = STAGE0_DIR / "configs" / "base_plaza_val_b5.yaml"
CFG_VAL_CAMS = STAGE0_DIR / "configs" / "scout_plaza_val_cam23_24.yaml"
CFG_TEST_BASE = PROJECT_ROOT / "configs" / "base_config.yaml"
CFG_TEST_CAMS = PROJECT_ROOT / "configs" / "scout_plaza_cam23_24.yaml"
VAL_CALIB_YAML = PROJECT_ROOT / "experiments" / "revised_metrics" / "val_calibrated_params.yaml"

SCOUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"
CAL_DIR = SCOUT_ROOT / "calibrations"
MOT_DIR = SCOUT_ROOT / "annotations" / "mot_format" / "sequence_2"
IMG_DIR = SCOUT_ROOT / "images" / "sequence_2"

HIST_B5_DIR = PROJECT_ROOT / "outputs" / "scout_plaza_b5"
PRIOR_DIAG_JSON = PROJECT_ROOT / "experiments" / "geometry_feasibility" / "plaza_cam23_24_diagnostics.json"

VAL_OUT_DIR = STAGE0_DIR / "val_plaza"
A0_OUT_DIR = STAGE0_DIR / "a0_repro"
AUDIT_OUT_DIR = STAGE0_DIR / "link_diagnostics"
BLIND_OUT_DIR = STAGE0_DIR / "blind_review"
LOGS_DIR = STAGE0_DIR / "logs"

VAL_RANGE = (3000, 4199)
TEST_RANGE = (8400, 9599)
IMG_WH = (1920, 1080)
SYNC_MAX_DT_SEC = 0.15
BOTTOM_TRUNC_Y = IMG_WH[1] - 5.0  # y2 >= 1075
SIDE_TRUNC_PAD = 5.0              # x1 <= 5 or x2 >= 1915

FOUR_PREV_ZERO_SYNC = [
    ("cam_23:T51", "cam_24:T59"),
    ("cam_23:T22", "cam_24:T23"),
    ("cam_23:T25", "cam_24:T35"),
    ("cam_23:T35", "cam_24:T48"),
]


class _TeeStream:
    def __init__(self, orig: Any, log_fh: Any) -> None:
        self._orig = orig
        self._fh = log_fh

    def write(self, data: str) -> int:
        self._orig.write(data)
        self._orig.flush()
        self._fh.write(data)
        self._fh.flush()
        return len(data)

    def flush(self) -> None:
        self._orig.flush()
        self._fh.flush()


def _stats_dict(arr: np.ndarray | list[float], ndigits: int = 4) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": int(a.size),
        "min": round(float(a.min()), ndigits),
        "median": round(float(np.median(a)), ndigits),
        "mean": round(float(a.mean()), ndigits),
        "p75": round(float(np.percentile(a, 75)), ndigits),
        "p90": round(float(np.percentile(a, 90)), ndigits),
        "p95": round(float(np.percentile(a, 95)), ndigits),
        "p99": round(float(np.percentile(a, 99)), ndigits),
        "max": round(float(a.max()), ndigits),
    }


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _norm_undirected(a: str, b: str) -> tuple[str, str]:
    if a.startswith("cam_24:") and b.startswith("cam_23:"):
        return (b, a)
    if a.startswith("cam_23:") and b.startswith("cam_24:"):
        return (a, b)
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _load_plaza_priors() -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(VAL_CALIB_YAML.read_text(encoding="utf-8")) or {}
    return dict(data["scenarios"]["plaza"]["directed_temporal_priors"])


def _load_raw_tracklets_and_embs(
    tracks_dir: Path,
    raw_npz_path: Path,
) -> tuple[list[Tracklet], dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    npz = np.load(raw_npz_path, allow_pickle=False)
    emb_keys = [str(k) for k in npz["tracklet_keys"].tolist()]
    emb_mat = npz["embeddings"]
    emb_map = {k: emb_mat[i].astype(np.float32) for i, k in enumerate(emb_keys)}
    q_map: dict[str, float] = {}
    if "quality_scores" in npz:
        q_arr = npz["quality_scores"]
        q_map = {k: float(q_arr[i]) for i, k in enumerate(emb_keys)}

    raw_tracklets: list[Tracklet] = []
    raw_dict_map: dict[str, dict[str, Any]] = {}
    stats_by_cam: dict[str, Any] = {}
    for cam in ("cam_23", "cam_24"):
        payload = json.loads((tracks_dir / f"tracks_{cam}.json").read_text(encoding="utf-8"))
        stats_by_cam[cam] = payload["stats"]
        for td in payload["tracklets"]:
            k = str(td["tracklet_key"])
            raw_dict_map[k] = td
            obs = [
                TrackObservation(
                    frame_idx=int(o["frame_idx"]),
                    timestamp_sec=float(o["timestamp_sec"]),
                    bbox_xyxy=tuple(float(x) for x in o["bbox_xyxy"]),
                    conf=float(o["conf"]),
                    source_frame=int(o.get("source_frame", -1)),
                    timestamp_valid=bool(o.get("timestamp_valid", True)),
                )
                for o in td["observations"]
            ]
            q_val = q_map.get(k, float(td.get("quality_score", 0.0)))
            raw_tracklets.append(
                Tracklet(
                    camera_id=str(td["camera_id"]),
                    local_track_id=int(td["local_track_id"]),
                    observations=obs,
                    embedding=emb_map.get(k),
                    best_crop_path=td.get("best_crop_path"),
                    quality_score=q_val,
                )
            )
    return raw_tracklets, raw_dict_map, emb_map, stats_by_cam


def _fit_slanted_plane_ransac(
    pts_xyz: np.ndarray,
    seed: int = 42,
    n_iter: int = 400,
    inlier_thresh: float = 0.15,
) -> dict[str, Any]:
    """Fit ``Z = a*X + b*Y + c`` strictly on Val GT world points using RANSAC + OLS refit."""
    rng = np.random.default_rng(seed)
    X = pts_xyz[:, 0]
    Y = pts_xyz[:, 1]
    Z = pts_xyz[:, 2]
    A = np.column_stack([X, Y, np.ones(len(pts_xyz))])

    best_inliers = None
    best_cnt = -1
    for _ in range(n_iter):
        idx = rng.choice(len(pts_xyz), size=3, replace=False)
        sub_A = A[idx]
        if abs(np.linalg.det(sub_A)) < 1e-6:
            continue
        coef = np.linalg.solve(sub_A, Z[idx])
        resid = np.abs(Z - A @ coef)
        inl = resid <= inlier_thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl

    if best_inliers is None or best_cnt < 10:
        coef, *_ = np.linalg.lstsq(A, Z, rcond=None)
        best_inliers = np.ones(len(pts_xyz), dtype=bool)
    else:
        coef, *_ = np.linalg.lstsq(A[best_inliers], Z[best_inliers], rcond=None)

    a, b, c = (float(coef[0]), float(coef[1]), float(coef[2]))
    n = np.array([a, b, -1.0], dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 / n_norm))))
    resid_all = np.abs(Z - (a * X + b * Y + c))
    return {
        "a": round(a, 6),
        "b": round(b, 6),
        "c": round(c, 6),
        "a_exact": a,
        "b_exact": b,
        "c_exact": c,
        "normal": (n / n_norm).tolist(),
        "d": float(c / n_norm),
        "slope_deg": round(slope_deg, 4),
        "inlier_ratio": round(float(best_inliers.mean()), 4),
        "inlier_count": int(best_inliers.sum()),
        "total_points": int(len(pts_xyz)),
        "z_residual_abs_m": _stats_dict(resid_all),
    }


def _undistort_unit_rays_world(
    pts_uv: np.ndarray,
    calib: CameraCalibration,
    use_distortion: bool = True,
) -> np.ndarray:
    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    dist_coeffs = calib.dist if use_distortion else None
    undist = cv2.undistortPoints(
        pts.reshape(-1, 1, 2),
        calib.K,
        dist_coeffs,
        None,
        None,
        None,
        UNDISTORT_CRITERIA,
    ).reshape(-1, 2)
    rays_cam = np.column_stack([undist[:, 0], undist[:, 1], np.ones(len(undist), dtype=np.float64)])
    d_w = (calib.R.T @ rays_cam.T).T
    return d_w


def _backproject_to_plane(
    pts_uv: np.ndarray,
    calib: CameraCalibration,
    plane_normal: np.ndarray,
    plane_d: float,
    max_range_m: float = 500.0,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect undistorted rays (50-iter, 1e-9 EPS) with plane ``n^T X + d = 0``."""
    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    n = np.asarray(plane_normal, dtype=np.float64).reshape(3)
    world = np.full((pts.shape[0], 3), np.nan, dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)
    if pts.shape[0] == 0:
        return world, valid

    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return world, valid

    d_w = _undistort_unit_rays_world(pts[finite], calib, use_distortion=use_distortion)
    denom = d_w @ n
    numer = -(float(np.dot(n, calib.camera_center)) + float(plane_d))
    non_par = np.abs(denom) > 1e-6
    lam = np.full(len(d_w), np.nan, dtype=np.float64)
    lam[non_par] = numer / denom[non_par]
    fwd = non_par & np.isfinite(lam) & (lam > 0.0)

    cand = np.full((len(d_w), 3), np.nan, dtype=np.float64)
    cand[fwd] = calib.camera_center[None, :] + lam[fwd, None] * d_w[fwd]
    rng = np.full(len(d_w), np.inf, dtype=np.float64)
    rng[fwd] = np.linalg.norm(cand[fwd] - calib.camera_center[None, :], axis=1)
    ok = fwd & np.isfinite(cand).all(axis=1) & (rng <= max_range_m)

    world[finite] = cand
    valid[finite] = ok
    return world, valid


def _skew_ray_closest_distance(
    c1: np.ndarray,
    d1: np.ndarray,
    c2: np.ndarray,
    d2: np.ndarray,
) -> tuple[float, float, float]:
    """Closest-point distance between two 3D unit rays ``c1 + s*d1`` and ``c2 + t*d2``."""
    w0 = c1 - c2
    a = float(np.dot(d1, d1))
    b = float(np.dot(d1, d2))
    c = float(np.dot(d2, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-9:
        return float("inf"), -1.0, -1.0
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    p1 = c1 + s * d1
    p2 = c2 + t * d2
    return float(np.linalg.norm(p1 - p2)), float(s), float(t)


def _merge_member_observations(
    member_keys: list[str],
    raw_dict_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for mk in member_keys:
        td = raw_dict_map[mk]
        for o in td["observations"]:
            rec = dict(o)
            rec["_origin_key"] = mk
            merged.append(rec)
    merged.sort(key=lambda o: (float(o["timestamp_sec"]), int(o.get("source_frame", -1)), int(o["frame_idx"])))
    return merged


def _obs_hygiene(obs_list: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(obs_list)
    missing_ts = sum(1 for o in obs_list if not bool(o.get("timestamp_valid", True)))
    valid_ts_vals = [round(float(o["timestamp_sec"]), 6) for o in obs_list if bool(o.get("timestamp_valid", True))]
    cnt = Counter(valid_ts_vals)
    dup_ts_obs = sum(v - 1 for v in cnt.values() if v > 1)
    unique_valid_ts = len(cnt)
    return {
        "obs_total": total,
        "valid_ts_obs": len(valid_ts_vals),
        "missing_ts_obs": missing_ts,
        "dup_ts_extra_obs": dup_ts_obs,
        "unique_valid_ts": unique_valid_ts,
    }


def _evaluate_stitched_pair_geometry(
    obs23: list[dict[str, Any]],
    obs24: list[dict[str, Any]],
    c23: CameraCalibration,
    c24: CameraCalibration,
    p_norm: np.ndarray,
    p_d: float,
    max_dt_sec: float = SYNC_MAX_DT_SEC,
) -> dict[str, Any]:
    h23 = _obs_hygiene(obs23)
    h24 = _obs_hygiene(obs24)

    v23 = [o for o in obs23 if bool(o.get("timestamp_valid", True))]
    v24 = [o for o in obs24 if bool(o.get("timestamp_valid", True))]

    base: dict[str, Any] = {
        "obs_total_23": h23["obs_total"],
        "obs_total_24": h24["obs_total"],
        "valid_ts_obs_23": h23["valid_ts_obs"],
        "valid_ts_obs_24": h24["valid_ts_obs"],
        "missing_ts_obs_23": h23["missing_ts_obs"],
        "missing_ts_obs_24": h24["missing_ts_obs"],
        "dup_ts_extra_obs_23": h23["dup_ts_extra_obs"],
        "dup_ts_extra_obs_24": h24["dup_ts_extra_obs"],
        "n_sync": 0,
        "unique_cam24_targets_matched": 0,
        "reused_cam24_targets_count": 0,
        "dt_abs_med_sec": None,
        "dt_abs_max_sec": None,
        "valid_slp_pairs": 0,
        "valid_ray_pairs": 0,
        "untrunc_pairs": 0,
        "bottom_trunc_pairs": 0,
        "side_trunc_pairs": 0,
        "trunc_ratio": None,
        "d_slp_med_m": None,
        "d_slp_p90_m": None,
        "d_slp_untrunc_med_m": None,
        "d_ray_med_m": None,
        "d_ray_p90_m": None,
        "matched_pairs_meta": [],
    }
    if not v23 or not v24:
        return base

    ts23 = np.array([float(o["timestamp_sec"]) for o in v23], dtype=np.float64)
    ts24 = np.array([float(o["timestamp_sec"]) for o in v24], dtype=np.float64)
    idx_arr = np.searchsorted(ts24, ts23)

    matched_pairs: list[tuple[dict[str, Any], dict[str, Any], float, int]] = []
    for i, tval in enumerate(ts23):
        best_j, best_dt = None, float("inf")
        for cand_j in (int(idx_arr[i]) - 1, int(idx_arr[i])):
            if 0 <= cand_j < len(ts24):
                dt = abs(float(tval) - float(ts24[cand_j]))
                if dt < best_dt:
                    best_dt = dt
                    best_j = cand_j
        if best_j is not None and best_dt <= max_dt_sec:
            matched_pairs.append((v23[i], v24[best_j], best_dt, best_j))

    if not matched_pairs:
        return base

    target_counts = Counter(j for _, _, _, j in matched_pairs)
    unique_t = len(target_counts)
    reused_t = int(sum(c - 1 for c in target_counts.values() if c > 1))
    dts = np.array([dt for _, _, dt, _ in matched_pairs], dtype=np.float64)

    u23 = np.array(
        [[0.5 * (o1["bbox_xyxy"][0] + o1["bbox_xyxy"][2]), o1["bbox_xyxy"][3]] for o1, _, _, _ in matched_pairs],
        dtype=np.float64,
    )
    u24 = np.array(
        [[0.5 * (o2["bbox_xyxy"][0] + o2["bbox_xyxy"][2]), o2["bbox_xyxy"][3]] for _, o2, _, _ in matched_pairs],
        dtype=np.float64,
    )

    bottom_trunc = np.zeros(len(matched_pairs), dtype=bool)
    side_trunc = np.zeros(len(matched_pairs), dtype=bool)
    for k, (o1, o2, _, _) in enumerate(matched_pairs):
        b1, b2 = o1["bbox_xyxy"], o2["bbox_xyxy"]
        if b1[3] >= BOTTOM_TRUNC_Y or b2[3] >= BOTTOM_TRUNC_Y:
            bottom_trunc[k] = True
        if b1[0] <= SIDE_TRUNC_PAD or b1[2] >= IMG_WH[0] - SIDE_TRUNC_PAD or b2[0] <= SIDE_TRUNC_PAD or b2[2] >= IMG_WH[0] - SIDE_TRUNC_PAD:
            side_trunc[k] = True
    any_trunc = bottom_trunc | side_trunc
    untrunc = ~any_trunc

    g23, ok23 = _backproject_to_plane(u23, c23, p_norm, p_d, max_range_m=500.0, use_distortion=True)
    g24, ok24 = _backproject_to_plane(u24, c24, p_norm, p_d, max_range_m=500.0, use_distortion=True)
    ms = ok23 & ok24
    d_slp = np.linalg.norm(g23[ms, :2] - g24[ms, :2], axis=1)
    ms_ut = ms & untrunc
    d_slp_ut = np.linalg.norm(g23[ms_ut, :2] - g24[ms_ut, :2], axis=1)

    r23 = _undistort_unit_rays_world(u23, c23, use_distortion=True)
    r24 = _undistort_unit_rays_world(u24, c24, use_distortion=True)
    r23 = r23 / np.clip(np.linalg.norm(r23, axis=1, keepdims=True), 1e-12, None)
    r24 = r24 / np.clip(np.linalg.norm(r24, axis=1, keepdims=True), 1e-12, None)
    d_ray_vals = []
    for k in range(len(matched_pairs)):
        dr, s_val, t_val = _skew_ray_closest_distance(c23.camera_center, r23[k], c24.camera_center, r24[k])
        if math.isfinite(dr) and s_val > 0.0 and t_val > 0.0:
            d_ray_vals.append(dr)
    d_ray = np.asarray(d_ray_vals, dtype=np.float64)

    base.update(
        {
            "n_sync": int(len(matched_pairs)),
            "unique_cam24_targets_matched": int(unique_t),
            "reused_cam24_targets_count": int(reused_t),
            "dt_abs_med_sec": round(float(np.median(dts)), 4),
            "dt_abs_max_sec": round(float(np.max(dts)), 4),
            "valid_slp_pairs": int(ms.sum()),
            "valid_ray_pairs": int(d_ray.size),
            "untrunc_pairs": int(untrunc.sum()),
            "bottom_trunc_pairs": int(bottom_trunc.sum()),
            "side_trunc_pairs": int(side_trunc.sum()),
            "trunc_ratio": round(float(any_trunc.mean()), 4),
            "d_slp_med_m": round(float(np.median(d_slp)), 4) if d_slp.size else None,
            "d_slp_p90_m": round(float(np.percentile(d_slp, 90)), 4) if d_slp.size else None,
            "d_slp_untrunc_med_m": round(float(np.median(d_slp_ut)), 4) if d_slp_ut.size else None,
            "d_ray_med_m": round(float(np.median(d_ray)), 4) if d_ray.size else None,
            "d_ray_p90_m": round(float(np.percentile(d_ray, 90)), 4) if d_ray.size else None,
            "matched_pairs_meta": [
                {
                    "src_frame_23": int(o1.get("source_frame", -1)),
                    "src_frame_24": int(o2.get("source_frame", -1)),
                    "frame_idx_23": int(o1["frame_idx"]),
                    "frame_idx_24": int(o2["frame_idx"]),
                    "ts_23": float(o1["timestamp_sec"]),
                    "ts_24": float(o2["timestamp_sec"]),
                    "dt_abs": float(dt),
                    "bbox_23": list(o1["bbox_xyxy"]),
                    "bbox_24": list(o2["bbox_xyxy"]),
                    "origin_23": str(o1.get("_origin_key", "")),
                    "origin_24": str(o2.get("_origin_key", "")),
                }
                for o1, o2, dt, _ in matched_pairs
            ],
        }
    )
    return base


# ---------------------------------------------------------------------------
# Step 1: Plaza Val persistent run + Val-only slanted plane fit
# ---------------------------------------------------------------------------
def step_val() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "run_val_plaza.log"
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage0:val] Started at {_now_iso()}")
            plaza_priors = _load_plaza_priors()
            summary = run_pipeline(
                base_config_path=CFG_VAL_BASE,
                cameras_config_path=CFG_VAL_CAMS,
                out_dir=VAL_OUT_DIR,
                blur_head=False,
                save_video=False,
                pooling="quality_weighted",
                similarity_threshold=0.65,
                run_analytics=False,
                flip_tta=False,
                retain_raw_crops=False,
                use_real_timestamps=True,
                assignment_mode="pre_gated_dummy",
                temporal_prior_weight=0.10,
                temporal_priors=plaza_priors,
                enable_same_cam_stitching=True,
                transitive_consistency_check=True,
            )

            # Verify Val output hygiene
            p1 = VAL_OUT_DIR / "phase1_tracking"
            p2 = VAL_OUT_DIR / "phase2_association"
            crops_dir = p2 / "crops"
            crop_files = list(crops_dir.rglob("*")) if crops_dir.exists() else []
            mp4_files = list(VAL_OUT_DIR.rglob("*.mp4"))
            assert len(crop_files) == 0, f"Unexpected raw crops saved: {crop_files}"
            assert len(mp4_files) == 0, f"Unexpected MP4 videos saved: {mp4_files}"

            cam_checks = {}
            for cam in ("cam_23", "cam_24"):
                tp = p1 / f"tracks_{cam}.json"
                assert tp.is_file(), f"Missing {tp}"
                td = json.loads(tp.read_text(encoding="utf-8"))
                st = td["stats"]
                sids = st["source_frame_ids"]
                assert int(st["processed_frames"]) == 1200, f"{cam} processed_frames != 1200"
                assert sids[0] == VAL_RANGE[0] and sids[-1] == VAL_RANGE[1] and len(sids) == 1200, f"{cam} range mismatch"
                cam_checks[cam] = {
                    "processed_frames": int(st["processed_frames"]),
                    "source_frame_start": int(sids[0]),
                    "source_frame_end": int(sids[-1]),
                    "tracklets_count": int(st["tracklets_count"]),
                    "processing_fps": st.get("processing_fps"),
                    "peak_vram_mb": st.get("peak_vram_mb"),
                    "timestamp_stats": st.get("timestamp_stats"),
                }

            raw_npz_path = p2 / "raw_tracklet_embeddings.npz"
            assert raw_npz_path.is_file(), f"Missing {raw_npz_path}"
            with np.load(raw_npz_path, allow_pickle=False) as npz:
                assert "quality_scores" in npz, "raw_tracklet_embeddings.npz missing quality_scores"
                assert len(npz["quality_scores"]) == len(npz["tracklet_keys"])
                raw_npz_info = {
                    "keys": list(npz.keys()),
                    "count": int(len(npz["tracklet_keys"])),
                    "nonzero_quality_scores": int(np.sum(npz["quality_scores"] > 0.0)),
                }

            gid_data = json.loads((p2 / "global_identities.json").read_text(encoding="utf-8"))
            assert "raw_to_stitched" in gid_data and "stitched_member_keys" in gid_data

            # Fit slanted plane strictly from Val (3000..4199) SCOUT GT world coordinates
            pts_list = []
            z_med_per_cam: dict[str, float] = {}
            gt_counts: dict[str, int] = {}
            for cam in ("cam_23", "cam_24"):
                arr = np.loadtxt(MOT_DIR / f"{cam}.txt", delimiter=",", dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                mask = (arr[:, 0] >= VAL_RANGE[0]) & (arr[:, 0] <= VAL_RANGE[1])
                xyz = arr[mask, 7:10]
                xyz = xyz[np.isfinite(xyz).all(axis=1)]
                pts_list.append(xyz)
                gt_counts[cam] = int(len(xyz))
                z_med_per_cam[cam] = round(float(np.median(xyz[:, 2])), 4)

            all_val_xyz = np.vstack(pts_list)
            slanted_plane = _fit_slanted_plane_ransac(all_val_xyz, seed=42, n_iter=400, inlier_thresh=0.15)
            z_med_shared = round(float(np.median(all_val_xyz[:, 2])), 4)

            # Cross-check against existing diagnostics Val plane parameters
            prior_plane = None
            if PRIOR_DIAG_JSON.is_file():
                pd = json.loads(PRIOR_DIAG_JSON.read_text(encoding="utf-8"))
                prior_plane = pd.get("gt_backprojection_and_rays", {}).get("val_fitted_models", {}).get("slanted_plane_val")

            geom_params = {
                "generated_at": _now_iso(),
                "split": "val_only",
                "sequence": "sequence_2",
                "frame_range": [VAL_RANGE[0], VAL_RANGE[1]],
                "gt_points_per_cam": gt_counts,
                "z_med_shared_m": z_med_shared,
                "z_med_per_cam_m": z_med_per_cam,
                "slanted_plane_val": slanted_plane,
                "prior_diagnostics_slanted_plane_match": (
                    {
                        "a_diff": abs(slanted_plane["a"] - float(prior_plane["a"])),
                        "b_diff": abs(slanted_plane["b"] - float(prior_plane["b"])),
                        "c_diff": abs(slanted_plane["c"] - float(prior_plane["c"])),
                    }
                    if prior_plane
                    else None
                ),
                "hygiene_checks": {
                    "raw_crop_files": len(crop_files),
                    "video_mp4_files": len(mp4_files),
                    "cameras": cam_checks,
                    "raw_npz": raw_npz_info,
                    "raw_tracklets_count": summary["raw_tracklets_count"],
                    "stitched_tracklets_count": summary["total_tracklets"],
                    "total_identities": summary["total_identities"],
                    "total_links": summary["total_links"],
                    "has_stitching_provenance": True,
                },
            }
            gp_path = VAL_OUT_DIR / "val_geometry_params.json"
            gp_path.write_text(json.dumps(geom_params, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[stage0:val] Saved Val geometry params -> {gp_path}")
            print(
                f"[stage0:val] Plane Z = {slanted_plane['a']}*X + {slanted_plane['b']}*Y + {slanted_plane['c']} "
                f"(slope={slanted_plane['slope_deg']}deg, inliers={slanted_plane['inlier_ratio']}, "
                f"z_resid_med={slanted_plane['z_residual_abs_m']['median']}m)"
            )
            print(f"[stage0:val] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Step 2: Independent A0 Re-computation from frozen B5 raw inputs
# ---------------------------------------------------------------------------
def _recompute_quality_scores_from_sampled_frames(
    raw_tracklets: list[Tracklet],
    img_dir: Path = IMG_DIR,
    max_crops_per_tracklet: int = 16,
    min_box_w: int = 16,
    min_box_h: int = 32,
) -> dict[str, dict[str, Any]]:
    """Forward-recompute raw tracklet quality scores directly from sampled source frames.

    Strictly matches ``src.reid.osnet_extractor.extract_tracklet_features`` sampling,
    rounding, clipping, minimum box guards, and float32 mean aggregation. Does NOT read
    or invert historical stitched embeddings.
    """
    audit: dict[str, dict[str, Any]] = {}
    by_cam: dict[str, list[Tracklet]] = defaultdict(list)
    for trk in raw_tracklets:
        by_cam[trk.camera_id].append(trk)

    for cam in sorted(by_cam):
        frame_cache: dict[int, np.ndarray] = {}
        try:
            for trk in by_cam[cam]:
                sample_idxs = _sample_observation_indices(len(trk.observations), max_crops_per_tracklet)
                quals: list[float] = []
                sampled_frames: list[int] = []
                missing_frames = 0
                skipped_tiny = 0
                for oi in sample_idxs:
                    obs = trk.observations[oi]
                    sf = int(obs.source_frame)
                    if sf < 0:
                        missing_frames += 1
                        continue
                    sampled_frames.append(sf)
                    if sf not in frame_cache:
                        im_path = img_dir / cam / f"image_{sf}.jpg"
                        im = cv2.imread(str(im_path))
                        if im is None:
                            missing_frames += 1
                            continue
                        frame_cache[sf] = im
                    frame = frame_cache[sf]
                    fh, fw = frame.shape[:2]
                    x1, y1, x2, y2 = obs.bbox_xyxy
                    bx1 = max(0, min(fw - 1, int(round(x1))))
                    by1 = max(0, min(fh - 1, int(round(y1))))
                    bx2 = max(bx1 + 1, min(fw, int(round(x2))))
                    by2 = max(by1 + 1, min(fh, int(round(y2))))
                    bw = bx2 - bx1
                    bh = by2 - by1
                    if bw < min_box_w or bh < min_box_h:
                        skipped_tiny += 1
                        continue
                    crop = frame[by1:by2, bx1:bx2]
                    if crop.size == 0:
                        skipped_tiny += 1
                        continue
                    q = compute_crop_quality(
                        crop_bgr=crop,
                        bbox_xyxy=(bx1, by1, bx2, by2),
                        frame_wh=(fw, fh),
                        det_conf=float(obs.conf),
                    )
                    quals.append(float(q))

                q_arr = np.asarray(quals, dtype=np.float32)
                q_score = float(q_arr.mean()) if q_arr.size > 0 else 0.0
                trk.quality_score = q_score
                audit[trk.tracklet_key] = {
                    "camera_id": cam,
                    "num_obs": int(len(trk.observations)),
                    "sampled_frame_count": int(len(sample_idxs)),
                    "valid_crop_count": int(len(quals)),
                    "skipped_tiny_count": int(skipped_tiny),
                    "missing_frame_count": int(missing_frames),
                    "quality_score": round(q_score, 8),
                    "sampled_source_frames": sampled_frames,
                }
        finally:
            frame_cache.clear()
    return audit


def step_a0() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    A0_OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "run_a0_repro.log"
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage0:a0] Started at {_now_iso()}")
            p1_hist = HIST_B5_DIR / "phase1_tracking"
            p2_hist = HIST_B5_DIR / "phase2_association"
            raw_npz_path = p2_hist / "raw_tracklet_embeddings.npz"
            hist_npz_path = p2_hist / "tracklet_embeddings.npz"
            hist_gid_path = p2_hist / "global_identities.json"

            raw_trks, raw_dict_map, _, _ = _load_raw_tracklets_and_embs(p1_hist, raw_npz_path)

            # Strictly forward quality-score recomputation from sampled SCOUT source frames
            reid_cfg = (yaml.safe_load(CFG_TEST_BASE.read_text(encoding="utf-8")) or {}).get("reid") or {}
            max_crops = int(reid_cfg.get("max_crops_per_tracklet", 16))
            q_audit = _recompute_quality_scores_from_sampled_frames(
                raw_trks,
                img_dir=IMG_DIR,
                max_crops_per_tracklet=max_crops,
                min_box_w=16,
                min_box_h=32,
            )
            q_out_path = A0_OUT_DIR / "recomputed_raw_quality_scores.json"
            q_vals = [v["quality_score"] for v in q_audit.values()]
            q_out_path.write_text(
                json.dumps(
                    {
                        "generated_at": _now_iso(),
                        "method": "forward_sampled_frame_compute_crop_quality",
                        "uses_historical_stitched_embeddings": False,
                        "img_dir": str(IMG_DIR),
                        "max_crops_per_tracklet": max_crops,
                        "min_box_w": 16,
                        "min_box_h": 32,
                        "total_tracklets": len(q_audit),
                        "nonzero_quality_count": int(sum(1 for v in q_vals if v > 0.0)),
                        "missing_frames_total": int(sum(v["missing_frame_count"] for v in q_audit.values())),
                        "quality_score_stats": _stats_dict(q_vals, ndigits=6),
                        "tracklets": q_audit,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            base_cfg = yaml.safe_load(CFG_TEST_BASE.read_text(encoding="utf-8")) or {}
            assoc_cfg = base_cfg.get("association") or {}
            _, _, edges = load_cameras_config(CFG_TEST_CAMS)
            plaza_priors = _load_plaza_priors()
            stitch_gap = float(assoc_cfg.get("stitch_max_gap_sec", 5.0))
            stitch_sim = float(assoc_cfg.get("stitch_min_sim", 0.70))
            stitch_spd = float(assoc_cfg.get("stitch_max_speed_px_per_sec", 450.0))

            # Forward stitching + association with recomputed quality_scores
            stitched_trks, raw_to_stitched = stitch_same_camera_tracklets_with_map(
                raw_trks,
                max_gap_sec=stitch_gap,
                min_sim=stitch_sim,
                max_speed_px_per_sec=stitch_spd,
            )

            default_tw = tuple(assoc_cfg.get("default_time_window_sec", [0.0, 60.0]))
            topo = CameraTopology(
                edges=edges,
                default_time_window_sec=(float(default_tw[0]), float(default_tw[1])),
                use_topology=True,
                min_overlap_sec=float(assoc_cfg.get("overlap_min_sec", 0.0)),
                sync_tolerance_sec=float(assoc_cfg.get("overlap_sync_tolerance_sec", 0.5)),
                temporal_priors=plaza_priors,
            )
            associator = CrossCameraAssociator(
                topology=topo,
                similarity_threshold=0.65,
                use_hungarian=True,
                assignment_mode="pre_gated_dummy",
                temporal_prior_weight=0.10,
                transitive_consistency_check=True,
            )
            id_manager = AnonymousIdManager(prefix="Anon-")
            assoc_res = associator.associate(stitched_trks, id_manager=id_manager)
            for rk, sk in raw_to_stitched.items():
                if rk not in assoc_res["tracklet_to_anon"] and sk in assoc_res["tracklet_to_anon"]:
                    assoc_res["tracklet_to_anon"][rk] = assoc_res["tracklet_to_anon"][sk]
            assoc_res["raw_to_stitched"] = dict(raw_to_stitched)

            p2_out = A0_OUT_DIR / "phase2_association"
            export_association_results(assoc_res, stitched_trks, p2_out, raw_to_stitched=raw_to_stitched)

            # Read-only reference comparison against historical B5 (NO inverse-fitting!)
            hist_gid = json.loads(hist_gid_path.read_text(encoding="utf-8"))
            with np.load(hist_npz_path, allow_pickle=False) as hnpz:
                hist_emb_map = {
                    str(k): hnpz["embeddings"][i].astype(np.float64)
                    for i, k in enumerate(hnpz["tracklet_keys"].tolist())
                }
            repro_gid = json.loads((p2_out / "global_identities.json").read_text(encoding="utf-8"))
            r2s, stitched_members = resolve_stitching_provenance(repro_gid)

            repro_emb_map = {
                t.tracklet_key: t.embedding.astype(np.float64)
                for t in stitched_trks
                if t.embedding is not None
            }

            emb_err_all_linf: list[float] = []
            emb_err_all_l2: list[float] = []
            emb_err_single_linf: list[float] = []
            emb_err_single_l2: list[float] = []
            emb_err_chain_linf: list[float] = []
            emb_err_chain_l2: list[float] = []
            chain_err_details: list[dict[str, Any]] = []

            for sk in sorted(stitched_members.keys()):
                if sk not in hist_emb_map or sk not in repro_emb_map:
                    continue
                diff = repro_emb_map[sk] - hist_emb_map[sk]
                linf = float(np.max(np.abs(diff)))
                l2 = float(np.linalg.norm(diff))
                cos_align = float(
                    np.dot(
                        repro_emb_map[sk] / max(1e-12, float(np.linalg.norm(repro_emb_map[sk]))),
                        hist_emb_map[sk] / max(1e-12, float(np.linalg.norm(hist_emb_map[sk]))),
                    )
                )
                emb_err_all_linf.append(linf)
                emb_err_all_l2.append(l2)
                members = stitched_members[sk]
                if len(members) == 1:
                    emb_err_single_linf.append(linf)
                    emb_err_single_l2.append(l2)
                else:
                    emb_err_chain_linf.append(linf)
                    emb_err_chain_l2.append(l2)
                    chain_err_details.append(
                        {
                            "stitched_key": sk,
                            "members": members,
                            "member_obs": [len(raw_dict_map[mk]["observations"]) for mk in members],
                            "member_recomputed_quality_scores": [
                                round(float(q_audit[mk]["quality_score"]), 6) for mk in members
                            ],
                            "emb_linf_err": round(linf, 8),
                            "emb_l2_err": round(l2, 8),
                            "emb_cosine_similarity": round(cos_align, 8),
                        }
                    )

            # Secondary reference: unweighted fallback (quality_score=0.0 from stale Phase-1 JSON)
            raw_q0 = [
                Tracklet(
                    camera_id=t.camera_id,
                    local_track_id=t.local_track_id,
                    observations=t.observations,
                    embedding=t.embedding,
                    best_crop_path=t.best_crop_path,
                    quality_score=0.0,
                )
                for t in raw_trks
            ]
            st_q0, _ = stitch_same_camera_tracklets_with_map(
                raw_q0, max_gap_sec=stitch_gap, min_sim=stitch_sim, max_speed_px_per_sec=stitch_spd
            )
            res_q0 = associator.associate(st_q0, id_manager=AnonymousIdManager(prefix="Anon-"))
            q0_emb_map = {t.tracklet_key: t.embedding.astype(np.float64) for t in st_q0 if t.embedding is not None}
            q0_max_emb_linf = max(
                float(np.max(np.abs(q0_emb_map[k] - hist_emb_map[k])))
                for k in set(q0_emb_map) & set(hist_emb_map)
            )
            q0_links = {_norm_undirected(lk.src_key, lk.dst_key): lk.to_dict() for lk in res_q0["links"]}

            hist_links = {_norm_undirected(lk["src_key"], lk["dst_key"]): lk for lk in hist_gid["links"]}
            repro_links = {_norm_undirected(lk["src_key"], lk["dst_key"]): lk for lk in repro_gid["links"]}

            same_stitched_keys = set(stitched_members.keys()) == set(hist_emb_map.keys())
            same_undirected_edges = set(hist_links.keys()) == set(repro_links.keys())

            q0_max_dcos = max(
                abs(float(q0_links[p]["cosine_sim"]) - float(hist_links[p]["cosine_sim"]))
                for p in set(hist_links) & set(q0_links)
            )

            edge_rows = []
            for pair in sorted(set(hist_links.keys()) | set(repro_links.keys())):
                k23, k24 = pair
                hl = hist_links.get(pair)
                rl = repro_links.get(pair)
                q0l = q0_links.get(pair)
                m23 = stitched_members.get(k23, [k23])
                m24 = stitched_members.get(k24, [k24])
                d_cos = (float(rl["cosine_sim"]) - float(hl["cosine_sim"])) if (hl and rl) else None
                d_cost = (float(rl["joint_cost"]) - float(hl["joint_cost"])) if (hl and rl and hl["joint_cost"] is not None and rl["joint_cost"] is not None) else None
                d_dt = (float(rl["dt_sec"]) - float(hl["dt_sec"])) if (hl and rl) else None
                d_cos_q0 = (float(q0l["cosine_sim"]) - float(hl["cosine_sim"])) if (hl and q0l) else None
                edge_rows.append(
                    {
                        "cam23_key": k23,
                        "cam24_key": k24,
                        "cam23_members": ";".join(m23),
                        "cam24_members": ";".join(m24),
                        "involves_stitched_chain": bool(len(m23) > 1 or len(m24) > 1),
                        "in_hist": hl is not None,
                        "in_repro": rl is not None,
                        "hist_cos_sim": hl["cosine_sim"] if hl else None,
                        "repro_cos_sim": rl["cosine_sim"] if rl else None,
                        "delta_cos_sim": round(d_cos, 6) if d_cos is not None else None,
                        "q0_fallback_delta_cos_sim": round(d_cos_q0, 6) if d_cos_q0 is not None else None,
                        "hist_joint_cost": hl["joint_cost"] if hl else None,
                        "repro_joint_cost": rl["joint_cost"] if rl else None,
                        "delta_joint_cost": round(d_cost, 6) if d_cost is not None else None,
                        "hist_dt_sec": hl["dt_sec"] if hl else None,
                        "repro_dt_sec": rl["dt_sec"] if rl else None,
                        "delta_dt_sec": round(d_dt, 5) if d_dt is not None else None,
                        "hist_direction": hl["direction"] if hl else None,
                        "repro_direction": rl["direction"] if rl else None,
                        "exact_match_within_1e5": bool(d_cos is not None and abs(d_cos) <= 1e-5 and d_cost is not None and abs(d_cost) <= 1e-5),
                        "match_within_5e5": bool(d_cos is not None and abs(d_cos) <= 5e-5 and d_cost is not None and abs(d_cost) <= 5e-5),
                    }
                )

            comp_summary = {
                "generated_at": _now_iso(),
                "quality_recomputation_method": "forward_sampled_frame_compute_crop_quality",
                "uses_historical_stitched_embeddings_for_weights": False,
                "inputs": {
                    "hist_tracks_dir": str(p1_hist),
                    "raw_embeddings_npz": str(raw_npz_path),
                    "recomputed_quality_scores_json": str(q_out_path),
                    "hist_global_identities": str(hist_gid_path),
                    "hist_stitched_npz": str(hist_npz_path),
                    "val_calibrated_params": str(VAL_CALIB_YAML),
                    "cameras_config": str(CFG_TEST_CAMS),
                },
                "parameters": {
                    "similarity_threshold": 0.65,
                    "assignment_mode": "pre_gated_dummy",
                    "temporal_prior_weight": 0.10,
                    "temporal_priors": plaza_priors,
                    "enable_same_cam_stitching": True,
                    "stitch_max_gap_sec": stitch_gap,
                    "stitch_min_sim": stitch_sim,
                    "stitch_max_speed_px_per_sec": stitch_spd,
                    "transitive_consistency_check": True,
                    "max_crops_per_tracklet": max_crops,
                },
                "counts": {
                    "raw_tracklets": len(raw_trks),
                    "stitched_tracklets_repro": len(stitched_trks),
                    "stitched_tracklets_hist": len(hist_emb_map),
                    "singleton_stitched_count": len(emb_err_single_linf),
                    "multi_member_chain_count": len(emb_err_chain_linf),
                    "total_identities_repro": int(repro_gid["total_identities"]),
                    "total_identities_hist": int(hist_gid["total_identities"]),
                    "cross_camera_identities_repro": int(repro_gid["cross_camera_identities"]),
                    "cross_camera_identities_hist": int(hist_gid["cross_camera_identities"]),
                    "total_links_repro": int(repro_gid["total_links"]),
                    "total_links_hist": int(hist_gid["total_links"]),
                },
                "assertions": {
                    "raw_count_eq_88": len(raw_trks) == 88,
                    "stitched_count_eq_67": len(stitched_trks) == 67,
                    "identities_eq_43": int(repro_gid["total_identities"]) == 43,
                    "cross_cam_identities_eq_24": int(repro_gid["cross_camera_identities"]) == 24,
                    "links_eq_24": int(repro_gid["total_links"]) == 24,
                    "same_stitched_keys_set": same_stitched_keys,
                    "same_undirected_edges": same_undirected_edges,
                    "provenance_covers_all_raw": len(r2s) == len(raw_trks),
                },
                "numeric_diff_summary": {
                    "max_abs_delta_cos_sim": round(max(abs(r["delta_cos_sim"]) for r in edge_rows if r["delta_cos_sim"] is not None), 8),
                    "max_abs_delta_joint_cost": round(max(abs(r["delta_joint_cost"]) for r in edge_rows if r["delta_joint_cost"] is not None), 8),
                    "edges_exact_0": int(sum(1 for r in edge_rows if r["delta_cos_sim"] == 0.0 and r["delta_joint_cost"] == 0.0)),
                    "edges_within_1e5": int(sum(1 for r in edge_rows if r["exact_match_within_1e5"])),
                    "edges_within_5e5": int(sum(1 for r in edge_rows if r["match_within_5e5"])),
                    "singleton_edges_count": int(sum(1 for r in edge_rows if not r["involves_stitched_chain"])),
                    "singleton_exact_within_1e5": int(sum(1 for r in edge_rows if not r["involves_stitched_chain"] and r["exact_match_within_1e5"])),
                    "stitched_chain_edges_count": int(sum(1 for r in edge_rows if r["involves_stitched_chain"])),
                    "stitched_chain_within_5e5": int(sum(1 for r in edge_rows if r["involves_stitched_chain"] and r["match_within_5e5"])),
                    "emb_err_all_linf": _stats_dict(emb_err_all_linf, ndigits=8),
                    "emb_err_all_l2": _stats_dict(emb_err_all_l2, ndigits=8),
                    "emb_err_singleton_linf": _stats_dict(emb_err_single_linf, ndigits=8),
                    "emb_err_singleton_l2": _stats_dict(emb_err_single_l2, ndigits=8),
                    "emb_err_chain_linf": _stats_dict(emb_err_chain_linf, ndigits=8),
                    "emb_err_chain_l2": _stats_dict(emb_err_chain_l2, ndigits=8),
                    "q0_fallback_comparison": {
                        "q0_max_emb_linf": round(q0_max_emb_linf, 8),
                        "q0_max_abs_delta_cos_sim": round(q0_max_dcos, 8),
                    },
                    "residual_error_explanation": (
                        "Quality scores were forward-recomputed strictly from sampled SCOUT source frames via "
                        "src.reid.osnet_extractor.{_sample_observation_indices, compute_crop_quality} without touching "
                        "historical stitched embeddings. Compared to leaving stale Phase-1 quality_score=0.0 "
                        "(max|d_cos|=0.00543, max_emb_linf=0.01619402), forward recomputation reduces error by >180x "
                        "to max_emb_linf~2.3e-5 and max|d_cos|~3e-5. Residual ~1e-5 differences stem from Phase-1 JSON "
                        "rounding bbox_xyxy to 2 decimals and conf to 4 decimals in TrackObservation.to_dict(), which "
                        "occasionally shifts rounded crop boundaries or conf weights by 1 unit in the last place."
                    ),
                },
                "stitched_chains_forward_error": chain_err_details,
                "edges": edge_rows,
            }

            (A0_OUT_DIR / "a0_repro_comparison.json").write_text(
                json.dumps(comp_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            with (A0_OUT_DIR / "a0_repro_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(edge_rows[0].keys()))
                writer.writeheader()
                writer.writerows(edge_rows)

            nd = comp_summary["numeric_diff_summary"]
            print(
                f"[stage0:a0] Raw={len(raw_trks)}, Stitched={len(stitched_trks)}, IDs={repro_gid['total_identities']}, "
                f"Links={repro_gid['total_links']}, same_edges={same_undirected_edges}, "
                f"max_emb_linf={nd['emb_err_all_linf']['max']}, max|d_cos|={nd['max_abs_delta_cos_sim']} "
                f"(vs q0_fallback max|d_cos|={nd['q0_fallback_comparison']['q0_max_abs_delta_cos_sim']})"
            )
            assert all(comp_summary["assertions"].values()), f"A0 assertions failed: {comp_summary['assertions']}"
            print(f"[stage0:a0] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Step 3: Complete Stitched-Member 24-Edge Geometry Audit
# ---------------------------------------------------------------------------
def step_audit() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "run_link_audit.log"
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage0:audit] Started at {_now_iso()}")
            gp_path = VAL_OUT_DIR / "val_geometry_params.json"
            assert gp_path.is_file(), f"Missing Val geometry params: {gp_path} (run --step val first)"
            gp = json.loads(gp_path.read_text(encoding="utf-8"))
            slp = gp["slanted_plane_val"]
            p_norm = np.asarray(slp["normal"], dtype=np.float64)
            p_d = float(slp["d"])

            c23 = load_calibration(CAL_DIR / "cam_23.json", "cam_23")
            c24 = load_calibration(CAL_DIR / "cam_24.json", "cam_24")

            p1_hist = HIST_B5_DIR / "phase1_tracking"
            raw_npz_path = HIST_B5_DIR / "phase2_association" / "raw_tracklet_embeddings.npz"
            _, raw_dict_map, _, stats_by_cam = _load_raw_tracklets_and_embs(p1_hist, raw_npz_path)
            raw_trks_by_cam = {
                cam: [raw_dict_map[k] for k in sorted(raw_dict_map) if k.startswith(f"{cam}:")]
                for cam in ("cam_23", "cam_24")
            }

            gt_by_cam = {
                cam: load_scout_mot_gt(
                    MOT_DIR / f"{cam}.txt",
                    TEST_RANGE[0],
                    TEST_RANGE[1],
                    source_frame_ids=stats_by_cam[cam].get("source_frame_ids"),
                )
                for cam in ("cam_23", "cam_24")
            }
            raw_k2gt = map_tracklets_to_gt(raw_trks_by_cam, gt_by_cam, iou_thresh=0.50, min_match_ratio=0.30)

            a0_gid = json.loads((A0_OUT_DIR / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
            hist_gid = json.loads((HIST_B5_DIR / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
            _, stitched_members = resolve_stitching_provenance(a0_gid)

            # Stitched-level GT mapping (proxy_diagnostic only)
            stitched_trks_by_cam: dict[str, list[dict[str, Any]]] = {"cam_23": [], "cam_24": []}
            for sk, mlist in stitched_members.items():
                cam = sk.split(":", 1)[0]
                m_obs = _merge_member_observations(mlist, raw_dict_map)
                stitched_trks_by_cam[cam].append({"tracklet_key": sk, "observations": m_obs})
            stitched_k2gt = map_tracklets_to_gt(stitched_trks_by_cam, gt_by_cam, iou_thresh=0.50, min_match_ratio=0.30)

            # Load prior diagnostics for old_n_sync / old_d_slp / old_d_ray comparison
            old_audit_map: dict[tuple[str, str], dict[str, Any]] = {}
            if PRIOR_DIAG_JSON.is_file():
                pd = json.loads(PRIOR_DIAG_JSON.read_text(encoding="utf-8"))
                for row in pd["b5_detector_and_link_audit"]["b5_accepted_links_geometry_audit"]["links_detail"]:
                    old_audit_map[(row["cam23_key"], row["cam24_key"])] = row

            rows = []
            for lnk in hist_gid["links"]:
                k23, k24 = _norm_undirected(lnk["src_key"], lnk["dst_key"])
                m23 = stitched_members[k23]
                m24 = stitched_members[k24]
                obs23 = _merge_member_observations(m23, raw_dict_map)
                obs24 = _merge_member_observations(m24, raw_dict_map)
                geom = _evaluate_stitched_pair_geometry(obs23, obs24, c23, c24, p_norm, p_d, max_dt_sec=SYNC_MAX_DT_SEC)
                geom.pop("matched_pairs_meta", None)

                old_row = old_audit_map.get((k23, k24), {})
                raw_gt23 = raw_k2gt.get(k23)
                raw_gt24 = raw_k2gt.get(k24)
                st_gt23 = stitched_k2gt.get(k23)
                st_gt24 = stitched_k2gt.get(k24)
                member_gts_23 = {k: raw_k2gt.get(k) for k in m23}
                member_gts_24 = {k: raw_k2gt.get(k) for k in m24}

                def _cls(g1: int | None, g2: int | None) -> str:
                    if g1 is not None and g2 is not None:
                        return "proxy_TP" if g1 == g2 else "proxy_FP_diff_GT"
                    return "unmatched_GT_None"

                anomalies: list[str] = []
                if geom["n_sync"] == 0:
                    anomalies.append("no_sync_pairs_le_0p15s")
                if geom["d_slp_med_m"] is not None and geom["d_slp_med_m"] > 3.0:
                    anomalies.append("far_slp_gt_3m")
                if geom["d_slp_med_m"] is not None and geom["d_slp_med_m"] < 1.0 and st_gt23 is not None and st_gt24 is not None and st_gt23 != st_gt24:
                    anomalies.append("possible_gt_split_suspect")
                if geom["d_slp_med_m"] is not None and geom["d_slp_med_m"] >= 1.5 and st_gt23 is not None and st_gt24 is not None and st_gt23 == st_gt24:
                    anomalies.append("high_dist_proxy_tp")
                if geom["trunc_ratio"] is not None and geom["trunc_ratio"] >= 0.5:
                    anomalies.append("high_trunc_ge_0p5")
                if geom["reused_cam24_targets_count"] > 0:
                    anomalies.append("cam24_target_reused")
                if geom["dup_ts_extra_obs_23"] > 0 or geom["dup_ts_extra_obs_24"] > 0:
                    anomalies.append("duplicate_ts_present")
                if geom["missing_ts_obs_23"] > 0 or geom["missing_ts_obs_24"] > 0:
                    anomalies.append("missing_ts_present")
                # Check if stitched member GTs disagree within one camera
                non_null_23 = {v for v in member_gts_23.values() if v is not None}
                non_null_24 = {v for v in member_gts_24.values() if v is not None}
                if len(non_null_23) > 1 or len(non_null_24) > 1:
                    anomalies.append("stitched_member_gt_mismatch")

                rows.append(
                    {
                        "cam23_key": k23,
                        "cam24_key": k24,
                        "cam23_members": m23,
                        "cam24_members": m24,
                        "hist_cos_sim": round(float(lnk["cosine_sim"]), 5),
                        "hist_dt_sec": round(float(lnk["dt_sec"]), 4),
                        "raw_gt23_proxy": raw_gt23,
                        "raw_gt24_proxy": raw_gt24,
                        "raw_class_proxy_diagnostic": _cls(raw_gt23, raw_gt24),
                        "stitched_gt23_proxy": st_gt23,
                        "stitched_gt24_proxy": st_gt24,
                        "stitched_class_proxy_diagnostic": _cls(st_gt23, st_gt24),
                        "member_gts_23_proxy": member_gts_23,
                        "member_gts_24_proxy": member_gts_24,
                        "old_n_sync": old_row.get("n_sync"),
                        "new_n_sync": geom["n_sync"],
                        "delta_n_sync": (geom["n_sync"] - int(old_row["n_sync"])) if old_row.get("n_sync") is not None else None,
                        "old_d_slp_med_m": old_row.get("d_slp_med"),
                        "new_d_slp_med_m": geom["d_slp_med_m"],
                        "old_d_ray_med_m": old_row.get("d_ray_med"),
                        "new_d_ray_med_m": geom["d_ray_med_m"],
                        **geom,
                        "anomalies": anomalies,
                    }
                )

            # Dedicated summary for the 4 previously n_sync=0 links
            four_recovery = []
            for p23, p24 in FOUR_PREV_ZERO_SYNC:
                r = next(x for x in rows if x["cam23_key"] == p23 and x["cam24_key"] == p24)
                four_recovery.append(
                    {
                        "cam23_key": p23,
                        "cam24_key": p24,
                        "cam23_members": r["cam23_members"],
                        "cam24_members": r["cam24_members"],
                        "member_gts_23_proxy": r["member_gts_23_proxy"],
                        "member_gts_24_proxy": r["member_gts_24_proxy"],
                        "old_n_sync": r["old_n_sync"],
                        "new_n_sync": r["new_n_sync"],
                        "recovered": bool(r["new_n_sync"] > 0),
                        "new_d_slp_med_m": r["new_d_slp_med_m"],
                        "new_d_ray_med_m": r["new_d_ray_med_m"],
                        "trunc_ratio": r["trunc_ratio"],
                        "reused_cam24_targets_count": r["reused_cam24_targets_count"],
                        "explanation": (
                            f"Recovered via stitched_member_keys expansion "
                            f"(cam_23={r['cam23_members']}, cam_24={r['cam24_members']}); "
                            f"old audit only read representative raw tracklets."
                            if r["new_n_sync"] > 0
                            else "Still zero synchronized pairs within 0.15s even after stitched_member_keys expansion."
                        ),
                    }
                )

            def _class_stats(cls_name: str, field: str = "new_d_slp_med_m") -> dict[str, Any]:
                vals = [x[field] for x in rows if x["stitched_class_proxy_diagnostic"] == cls_name and x[field] is not None]
                return _stats_dict(vals, ndigits=4)

            audit_payload = {
                "generated_at": _now_iso(),
                "metric_tier": "proxy_diagnostic",
                "gt_cross_cam_id_reliable": False,
                "note": "All GT classes use SCOUT sequence_2 GT as proxy_diagnostic only. No Z=0 plane is used as association basis.",
                "geometry_model": {
                    "source": str(gp_path),
                    "split_fitted": "val_only (3000..4199)",
                    "slanted_plane_equation": f"Z = {slp['a']}*X + {slp['b']}*Y + {slp['c']}",
                    "slope_deg": slp["slope_deg"],
                    "undistort_criteria": "TERM_CRITERIA_EPS + TERM_CRITERIA_MAX_ITER, 50, 1e-9",
                    "pairing_rule": "cam_23 -> cam_24 nearest valid timestamp |dt| <= 0.15s (target cam_24 observations reusable)",
                },
                "summary": {
                    "total_links": len(rows),
                    "links_with_n_sync_gt_0_old": int(sum(1 for r in rows if (r["old_n_sync"] or 0) > 0)),
                    "links_with_n_sync_gt_0_new": int(sum(1 for r in rows if r["new_n_sync"] > 0)),
                    "links_n_sync_changed": int(sum(1 for r in rows if r["delta_n_sync"] not in (None, 0))),
                    "links_with_reused_cam24_targets": int(sum(1 for r in rows if r["reused_cam24_targets_count"] > 0)),
                    "links_with_missing_ts_obs": int(sum(1 for r in rows if r["missing_ts_obs_23"] > 0 or r["missing_ts_obs_24"] > 0)),
                    "links_with_dup_ts_extra_obs": int(sum(1 for r in rows if r["dup_ts_extra_obs_23"] > 0 or r["dup_ts_extra_obs_24"] > 0)),
                    "stitched_class_counts_proxy_diagnostic": dict(Counter(r["stitched_class_proxy_diagnostic"] for r in rows)),
                    "raw_class_counts_proxy_diagnostic": dict(Counter(r["raw_class_proxy_diagnostic"] for r in rows)),
                    "proxy_TP_d_slp_m": _class_stats("proxy_TP", "new_d_slp_med_m"),
                    "proxy_FP_diff_GT_d_slp_m": _class_stats("proxy_FP_diff_GT", "new_d_slp_med_m"),
                    "unmatched_GT_None_d_slp_m": _class_stats("unmatched_GT_None", "new_d_slp_med_m"),
                    "proxy_TP_d_ray_m": _class_stats("proxy_TP", "new_d_ray_med_m"),
                    "proxy_FP_diff_GT_d_ray_m": _class_stats("proxy_FP_diff_GT", "new_d_ray_med_m"),
                    "unmatched_GT_None_d_ray_m": _class_stats("unmatched_GT_None", "new_d_ray_med_m"),
                },
                "four_zero_sync_recovery_audit": four_recovery,
                "links": rows,
            }

            (AUDIT_OUT_DIR / "b5_24_links_stitched_audit.json").write_text(
                json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            csv_fields = [
                "cam23_key", "cam24_key", "cam23_members", "cam24_members",
                "hist_cos_sim", "hist_dt_sec",
                "raw_class_proxy_diagnostic", "stitched_class_proxy_diagnostic",
                "raw_gt23_proxy", "raw_gt24_proxy", "stitched_gt23_proxy", "stitched_gt24_proxy",
                "old_n_sync", "new_n_sync", "delta_n_sync",
                "old_d_slp_med_m", "new_d_slp_med_m", "d_slp_p90_m", "d_slp_untrunc_med_m",
                "old_d_ray_med_m", "new_d_ray_med_m", "d_ray_p90_m",
                "obs_total_23", "obs_total_24", "missing_ts_obs_23", "missing_ts_obs_24",
                "dup_ts_extra_obs_23", "dup_ts_extra_obs_24",
                "unique_cam24_targets_matched", "reused_cam24_targets_count",
                "dt_abs_med_sec", "dt_abs_max_sec",
                "valid_slp_pairs", "valid_ray_pairs", "untrunc_pairs",
                "bottom_trunc_pairs", "side_trunc_pairs", "trunc_ratio",
                "anomalies",
            ]
            with (AUDIT_OUT_DIR / "b5_24_links_stitched_audit.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=csv_fields)
                writer.writeheader()
                for r in rows:
                    flat = {k: r[k] for k in csv_fields}
                    flat["cam23_members"] = ";".join(r["cam23_members"])
                    flat["cam24_members"] = ";".join(r["cam24_members"])
                    flat["anomalies"] = ";".join(r["anomalies"])
                    writer.writerow(flat)

            print(
                f"[stage0:audit] Links={len(rows)}, n_sync>0: {audit_payload['summary']['links_with_n_sync_gt_0_old']} -> "
                f"{audit_payload['summary']['links_with_n_sync_gt_0_new']}, changed={audit_payload['summary']['links_n_sync_changed']}"
            )
            for rec in four_recovery:
                print(
                    f"  [4-RECOVERY] {rec['cam23_key']}<->{rec['cam24_key']}: "
                    f"old={rec['old_n_sync']} -> new={rec['new_n_sync']} "
                    f"(d_slp={rec['new_d_slp_med_m']}m, d_ray={rec['new_d_ray_med_m']}m) "
                    f"members=({rec['cam23_members']}, {rec['cam24_members']})"
                )
            print(f"[stage0:audit] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Step 4: Local Offline Blind Human Review Package
# ---------------------------------------------------------------------------
def _make_blurred_crop_pair(
    frame_bgr: np.ndarray,
    all_bboxes_in_frame: list[tuple[float, float, float, float]],
    target_bbox: tuple[float, float, float, float],
    ctx_size: tuple[int, int] = (256, 256),
    tight_size: tuple[int, int] = (140, 256),
) -> Image.Image:
    h_img, w_img = frame_bgr.shape[:2]
    blurred = blur_pedestrian_heads(frame_bgr, all_bboxes_in_frame, head_ratio=0.25, kernel_size=25)

    x1, y1, x2, y2 = [float(v) for v in target_bbox]
    bw = max(8.0, x2 - x1)
    bh = max(12.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Tight crop (small 12% margin)
    tx1 = max(0, int(round(x1 - 0.12 * bw)))
    ty1 = max(0, int(round(y1 - 0.08 * bh)))
    tx2 = min(w_img, int(round(x2 + 0.12 * bw)))
    ty2 = min(h_img, int(round(y2 + 0.08 * bh)))

    # Context crop (~2.4x around target)
    side = max(bw * 2.4, bh * 1.45, 160.0)
    cx1 = max(0, int(round(cx - side / 2.0)))
    cy1 = max(0, int(round(cy - side / 2.0)))
    cx2 = min(w_img, int(round(cx + side / 2.0)))
    cy2 = min(h_img, int(round(cy + side / 2.0)))

    # Draw box only on the target pedestrian
    annotated = blurred.copy()
    cv2.rectangle(
        annotated,
        (int(round(x1)), int(round(y1))),
        (int(round(x2)), int(round(y2))),
        (46, 204, 113),
        3,
    )

    def _fit_rgb(crop_bgr: np.ndarray, size_wh: tuple[int, int]) -> Image.Image:
        tw, th = size_wh
        if crop_bgr.size == 0:
            return Image.new("RGB", (tw, th), (30, 34, 42))
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((tw, th), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (tw, th), (24, 28, 36))
        canvas.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
        return canvas

    im_ctx = _fit_rgb(annotated[cy1:cy2, cx1:cx2], ctx_size)
    im_tight = _fit_rgb(blurred[ty1:ty2, tx1:tx2], tight_size)

    out = Image.new("RGB", (ctx_size[0] + 6 + tight_size[0], ctx_size[1]), (18, 22, 28))
    out.paste(im_ctx, (0, 0))
    out.paste(im_tight, (ctx_size[0] + 6, 0))
    return out


def _render_blind_panel(
    case_id: str,
    sampled_pairs: list[dict[str, Any]],
    sync_available: bool,
    all_boxes_by_cam_frame: dict[str, dict[int, list[tuple[float, float, float, float]]]],
    out_path: Path,
) -> int:
    font = ImageFont.load_default()
    view_w = 256 + 6 + 140
    row_h = 256 + 34
    pad = 18
    gap_mid = 30
    header_h = 46
    n_rows = max(1, len(sampled_pairs))
    canvas_w = pad * 2 + view_w * 2 + gap_mid
    canvas_h = header_h + n_rows * row_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 19, 26))
    draw = ImageDraw.Draw(canvas)
    hdr_note = "Synchronized frames (<=0.15s)" if sync_available else "No synchronized frame within 0.15s"
    draw.text((pad, 15), f"Case {case_id}  |  View A (left) vs View B (right)  |  {hdr_note}", fill=(241, 245, 249), font=font)

    rendered_rows = 0
    for r_idx, sp in enumerate(sampled_pairs):
        f23 = int(sp["src_frame_23"])
        f24 = int(sp["src_frame_24"])
        im23_bgr = cv2.imread(str(IMG_DIR / "cam_23" / f"image_{f23}.jpg"))
        im24_bgr = cv2.imread(str(IMG_DIR / "cam_24" / f"image_{f24}.jpg"))
        if im23_bgr is None or im24_bgr is None:
            continue

        b23_all = all_boxes_by_cam_frame["cam_23"].get(f23, [tuple(sp["bbox_23"])])
        b24_all = all_boxes_by_cam_frame["cam_24"].get(f24, [tuple(sp["bbox_24"])])
        tile_a = _make_blurred_crop_pair(im23_bgr, b23_all, tuple(sp["bbox_23"]))
        tile_b = _make_blurred_crop_pair(im24_bgr, b24_all, tuple(sp["bbox_24"]))

        y0 = header_h + r_idx * row_h
        draw.text(
            (pad, y0 + 6),
            f"Pair {r_idx + 1}/{len(sampled_pairs)}   View A  tA={sp['ts_23']:.2f}s",
            fill=(186, 230, 253),
            font=font,
        )
        draw.text(
            (pad + view_w + gap_mid, y0 + 6),
            f"View B  tB={sp['ts_24']:.2f}s",
            fill=(186, 230, 253),
            font=font,
        )
        canvas.paste(tile_a, (pad, y0 + 24))
        canvas.paste(tile_b, (pad + view_w + gap_mid, y0 + 24))
        rendered_rows += 1

    canvas.save(out_path)
    return rendered_rows


def _build_offline_viewer_html(case_ids: list[str]) -> str:
    cases_json = json.dumps(case_ids)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Blind Review Viewer (Offline Local)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f131a; color:#e5e7eb; margin:0; padding:16px; }}
  .bar {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px; flex-wrap:wrap; }}
  .btn {{ background:#1f2937; color:#f3f4f6; border:1px solid #374151; border-radius:6px; padding:8px 14px; cursor:pointer; font-size:14px; }}
  .btn:hover {{ background:#374151; }}
  .btn.active-same {{ background:#065f46; border-color:#10b981; }}
  .btn.active-diff {{ background:#7f1d1d; border-color:#ef4444; }}
  .btn.active-unc {{ background:#78350f; border-color:#f59e0b; }}
  .panel-wrap {{ background:#161b24; border:1px solid #2a3342; border-radius:8px; padding:10px; text-align:center; overflow:auto; }}
  .panel-wrap img {{ max-width:100%; height:auto; border-radius:4px; }}
  .controls {{ display:flex; gap:10px; align-items:center; margin-top:12px; flex-wrap:wrap; }}
  input[type=text], select {{ background:#111827; color:#f3f4f6; border:1px solid #374151; border-radius:6px; padding:7px 10px; }}
  .muted {{ color:#9ca3af; font-size:13px; }}
</style>
</head>
<body>
  <div class="bar">
    <div>
      <strong id="title">Case</strong>
      <span class="muted" id="progress"></span>
    </div>
    <div>
      <button class="btn" onclick="prev()">&larr; Prev</button>
      <button class="btn" onclick="next()">Next &rarr;</button>
      <button class="btn" onclick="exportCsv()">Export CSV</button>
    </div>
  </div>
  <div class="panel-wrap"><img id="panelImg" src="" alt="review panel"></div>
  <div class="controls">
    <button class="btn" id="btnSame" onclick="setLabel('same_person')">[1] 同人 (same_person)</button>
    <button class="btn" id="btnDiff" onclick="setLabel('diff_person')">[2] 异人 (diff_person)</button>
    <button class="btn" id="btnUnc" onclick="setLabel('uncertain')">[3] 无法判断 (uncertain)</button>
    <select id="confSel" onchange="saveField('confidence', this.value)">
      <option value="">confidence (optional)</option>
      <option value="high">high</option>
      <option value="medium">medium</option>
      <option value="low">low</option>
    </select>
    <input type="text" id="notesInput" placeholder="notes (optional)" style="min-width:260px;" oninput="saveField('notes', this.value)">
  </div>
  <p class="muted">Offline local viewer. Shortcuts: 1=same_person, 2=diff_person, 3=uncertain, Left/Right arrows=navigate. Progress persists in browser localStorage.</p>
<script>
const CASES = {cases_json};
const STORE_KEY = "geo_stage0_blind_review_v1";
let idx = 0;
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function persist() {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }}
function curId() {{ return CASES[idx]; }}
function render() {{
  const id = curId();
  const rec = state[id] || {{ judgment: "", confidence: "", notes: "" }};
  document.getElementById("title").textContent = id;
  const done = CASES.filter(c => state[c] && state[c].judgment).length;
  document.getElementById("progress").textContent = `  (${{idx + 1}}/${{CASES.length}} | labeled: ${{done}}/${{CASES.length}})`;
  document.getElementById("panelImg").src = `panels/${{id}}.png`;
  document.getElementById("btnSame").className = "btn" + (rec.judgment === "same_person" ? " active-same" : "");
  document.getElementById("btnDiff").className = "btn" + (rec.judgment === "diff_person" ? " active-diff" : "");
  document.getElementById("btnUnc").className = "btn" + (rec.judgment === "uncertain" ? " active-unc" : "");
  document.getElementById("confSel").value = rec.confidence || "";
  document.getElementById("notesInput").value = rec.notes || "";
}}
function setLabel(v) {{
  const id = curId();
  state[id] = Object.assign({{ judgment: "", confidence: "", notes: "" }}, state[id], {{ judgment: v }});
  persist(); render();
}}
function saveField(k, v) {{
  const id = curId();
  state[id] = Object.assign({{ judgment: "", confidence: "", notes: "" }}, state[id]);
  state[id][k] = v; persist();
}}
function prev() {{ if (idx > 0) {{ idx--; render(); }} }}
function next() {{ if (idx < CASES.length - 1) {{ idx++; render(); }} }}
function exportCsv() {{
  const rows = [["case_id", "judgment", "confidence", "notes"]];
  for (const id of CASES) {{
    const r = state[id] || {{ judgment: "", confidence: "", notes: "" }};
    rows.push([id, r.judgment, r.confidence, (r.notes || "").replaceAll('"', '""')]);
  }}
  const csv = rows.map(r => r.map(x => `"${{x}}"`).join(",")).join("\\n") + "\\n";
  const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind_review_sheet_completed.csv";
  a.click();
}}
document.addEventListener("keydown", e => {{
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setLabel("same_person");
  else if (e.key === "2") setLabel("diff_person");
  else if (e.key === "3") setLabel("uncertain");
  else if (e.key === "ArrowLeft") prev();
  else if (e.key === "ArrowRight") next();
}});
render();
</script>
</body>
</html>
"""


def step_blind() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    panels_dir = BLIND_OUT_DIR / "panels"
    priv_dir = BLIND_OUT_DIR / "PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW"
    panels_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    # Clear old generated panels inside this Stage 0 dir only
    for old_p in panels_dir.glob("CASE_*.png"):
        old_p.unlink()

    log_path = LOGS_DIR / "run_blind_review.log"
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage0:blind] Started at {_now_iso()}")
            rng = random.Random(20261227)

            gp = json.loads((VAL_OUT_DIR / "val_geometry_params.json").read_text(encoding="utf-8"))
            slp = gp["slanted_plane_val"]
            p_norm = np.asarray(slp["normal"], dtype=np.float64)
            p_d = float(slp["d"])
            c23 = load_calibration(CAL_DIR / "cam_23.json", "cam_23")
            c24 = load_calibration(CAL_DIR / "cam_24.json", "cam_24")

            p1_hist = HIST_B5_DIR / "phase1_tracking"
            raw_npz_path = HIST_B5_DIR / "phase2_association" / "raw_tracklet_embeddings.npz"
            _, raw_dict_map, _, stats_by_cam = _load_raw_tracklets_and_embs(p1_hist, raw_npz_path)

            # All detected bboxes per (cam, source_frame) so bystander heads are blurred too
            all_boxes_by_cam_frame: dict[str, dict[int, list[tuple[float, float, float, float]]]] = {
                "cam_23": defaultdict(list),
                "cam_24": defaultdict(list),
            }
            for k, td in raw_dict_map.items():
                cam = td["camera_id"]
                for o in td["observations"]:
                    sf = int(o.get("source_frame", -1))
                    if sf >= 0:
                        all_boxes_by_cam_frame[cam][sf].append(tuple(float(x) for x in o["bbox_xyxy"]))

            a0_gid = json.loads((A0_OUT_DIR / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
            hist_gid = json.loads((HIST_B5_DIR / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
            _, stitched_members = resolve_stitching_provenance(a0_gid)

            with np.load(A0_OUT_DIR / "phase2_association" / "tracklet_embeddings.npz", allow_pickle=False) as snpz:
                st_emb = {str(k): snpz["embeddings"][i].astype(np.float64) for i, k in enumerate(snpz["tracklet_keys"].tolist())}

            stitched_obs: dict[str, list[dict[str, Any]]] = {}
            stitched_trks_by_cam: dict[str, list[dict[str, Any]]] = {"cam_23": [], "cam_24": []}
            for sk, mlist in stitched_members.items():
                cam = sk.split(":", 1)[0]
                m_obs = _merge_member_observations(mlist, raw_dict_map)
                stitched_obs[sk] = m_obs
                stitched_trks_by_cam[cam].append({"tracklet_key": sk, "observations": m_obs})

            gt_by_cam = {
                cam: load_scout_mot_gt(
                    MOT_DIR / f"{cam}.txt",
                    TEST_RANGE[0],
                    TEST_RANGE[1],
                    source_frame_ids=stats_by_cam[cam].get("source_frame_ids"),
                )
                for cam in ("cam_23", "cam_24")
            }
            stitched_k2gt = map_tracklets_to_gt(stitched_trks_by_cam, gt_by_cam, iou_thresh=0.50, min_match_ratio=0.30)

            b5_pairs = {_norm_undirected(lk["src_key"], lk["dst_key"]): lk for lk in hist_gid["links"]}
            keys_23 = sorted(k for k in stitched_members if k.startswith("cam_23:"))
            keys_24 = sorted(k for k in stitched_members if k.startswith("cam_24:"))

            # Build full candidate pool across stitched cam_23 x cam_24
            all_pool: list[dict[str, Any]] = []
            for k23 in keys_23:
                for k24 in keys_24:
                    in_b5 = (k23, k24) in b5_pairs
                    obs23, obs24 = stitched_obs[k23], stitched_obs[k24]
                    if not in_b5:
                        # Quick time overlap check (+/- 0.5s) before geometry
                        t23_0, t23_1 = float(obs23[0]["timestamp_sec"]), float(obs23[-1]["timestamp_sec"])
                        t24_0, t24_1 = float(obs24[0]["timestamp_sec"]), float(obs24[-1]["timestamp_sec"])
                        if min(t23_1, t24_1) < max(t23_0, t24_0) - 0.5:
                            continue
                    geom = _evaluate_stitched_pair_geometry(obs23, obs24, c23, c24, p_norm, p_d, max_dt_sec=SYNC_MAX_DT_SEC)
                    if not in_b5 and geom["n_sync"] < 3:
                        continue
                    e23, e24 = st_emb.get(k23), st_emb.get(k24)
                    cos_sim = float(np.dot(e23 / max(1e-12, np.linalg.norm(e23)), e24 / max(1e-12, np.linalg.norm(e24)))) if (e23 is not None and e24 is not None) else None
                    g23, g24 = stitched_k2gt.get(k23), stitched_k2gt.get(k24)
                    all_pool.append(
                        {
                            "cam23_key": k23,
                            "cam24_key": k24,
                            "cam23_members": stitched_members[k23],
                            "cam24_members": stitched_members[k24],
                            "in_b5": in_b5,
                            "hist_cos_sim": float(b5_pairs[(k23, k24)]["cosine_sim"]) if in_b5 else None,
                            "repro_cos_sim": round(cos_sim, 5) if cos_sim is not None else None,
                            "gt23_proxy": g23,
                            "gt24_proxy": g24,
                            "n_sync": geom["n_sync"],
                            "d_slp_med_m": geom["d_slp_med_m"],
                            "d_ray_med_m": geom["d_ray_med_m"],
                            "matched_pairs_meta": geom["matched_pairs_meta"],
                        }
                    )

            # Stratum A: all 24 B5 links
            stratum_a = [dict(p, stratum="A_b5_accepted") for p in all_pool if p["in_b5"]]
            assert len(stratum_a) == 24, f"Expected 24 B5 links in Stratum A, got {len(stratum_a)}"

            # Stratum B: non-B5 close or suspected GT split / missed proxy_same_GT (d_slp < 1.2m, n_sync >= 3)
            non_b5 = [p for p in all_pool if not p["in_b5"]]
            close_cands = [p for p in non_b5 if p["d_slp_med_m"] is not None and p["d_slp_med_m"] < 1.2]
            close_same_gt = sorted(
                [p for p in close_cands if p["gt23_proxy"] is not None and p["gt24_proxy"] is not None and p["gt23_proxy"] == p["gt24_proxy"]],
                key=lambda x: (x["d_slp_med_m"], -(x["repro_cos_sim"] or 0.0)),
            )
            close_diff_gt = sorted(
                [p for p in close_cands if p["gt23_proxy"] is not None and p["gt24_proxy"] is not None and p["gt23_proxy"] != p["gt24_proxy"]],
                key=lambda x: (-(x["repro_cos_sim"] or 0.0), x["d_slp_med_m"]),
            )
            close_none_gt = sorted(
                [p for p in close_cands if p["gt23_proxy"] is None or p["gt24_proxy"] is None],
                key=lambda x: (-(x["repro_cos_sim"] or 0.0), x["d_slp_med_m"]),
            )
            # Take up to 4 same_gt missed by B5, up to 5 diff_gt close/split-suspect, rest from remaining close_cands
            stratum_b_raw: list[dict[str, Any]] = []
            used_b: set[tuple[str, str]] = set()
            for bucket, cap in ((close_same_gt, 4), (close_diff_gt, 5), (close_none_gt, 3)):
                for p in bucket:
                    key = (p["cam23_key"], p["cam24_key"])
                    if key not in used_b and len([x for x in stratum_b_raw if x in bucket]) < cap:
                        stratum_b_raw.append(p)
                        used_b.add(key)
            for p in sorted(close_cands, key=lambda x: (-(x["repro_cos_sim"] or 0.0), x["d_slp_med_m"])):
                if len(stratum_b_raw) >= 12:
                    break
                key = (p["cam23_key"], p["cam24_key"])
                if key not in used_b:
                    stratum_b_raw.append(p)
                    used_b.add(key)
            stratum_b = [dict(p, stratum="B_non_b5_close_or_split_suspect") for p in stratum_b_raw[:12]]

            # Stratum C: control distractors (6 hard appearance-similar far/mid + 6 random far)
            hard_ctrl_pool = sorted(
                [
                    p
                    for p in non_b5
                    if (p["cam23_key"], p["cam24_key"]) not in used_b
                    and p["d_slp_med_m"] is not None
                    and ((p["d_slp_med_m"] >= 2.0 and (p["repro_cos_sim"] or 0.0) >= 0.45) or (1.2 <= p["d_slp_med_m"] < 3.5 and (p["repro_cos_sim"] or 0.0) >= 0.50))
                ],
                key=lambda x: -(x["repro_cos_sim"] or 0.0),
            )
            stratum_c_hard = hard_ctrl_pool[:6]
            used_c = used_b | {(p["cam23_key"], p["cam24_key"]) for p in stratum_c_hard}
            far_ctrl_pool = [
                p for p in non_b5
                if (p["cam23_key"], p["cam24_key"]) not in used_c
                and p["d_slp_med_m"] is not None
                and p["d_slp_med_m"] >= 3.5
            ]
            rng.shuffle(far_ctrl_pool)
            stratum_c_far = far_ctrl_pool[: max(0, 12 - len(stratum_c_hard))]
            stratum_c = [
                *[dict(p, stratum="C_hard_control_distractor") for p in stratum_c_hard],
                *[dict(p, stratum="C_far_control_distractor") for p in stratum_c_far],
            ]

            selected = [*stratum_a, *stratum_b, *stratum_c]
            rng.shuffle(selected)

            case_ids: list[str] = []
            key_mapping_rows: list[dict[str, Any]] = []
            sheet_rows: list[dict[str, str]] = []

            for idx, item in enumerate(selected, start=1):
                cid = f"CASE_{idx:03d}"
                case_ids.append(cid)
                sync_pairs = item["matched_pairs_meta"]
                if sync_pairs:
                    sync_ok = True
                    pick_idx = np.linspace(0, len(sync_pairs) - 1, num=min(4, len(sync_pairs)), dtype=int)
                    sampled_pairs = [sync_pairs[int(pi)] for pi in sorted(set(pick_idx.tolist()))]
                else:
                    sync_ok = False
                    o23 = stitched_obs[item["cam23_key"]]
                    o24 = stitched_obs[item["cam24_key"]]
                    n_show = min(4, len(o23), len(o24))
                    i23 = np.linspace(0, len(o23) - 1, num=n_show, dtype=int)
                    i24 = np.linspace(0, len(o24) - 1, num=n_show, dtype=int)
                    sampled_pairs = [
                        {
                            "src_frame_23": int(o23[int(a)].get("source_frame", -1)),
                            "src_frame_24": int(o24[int(b)].get("source_frame", -1)),
                            "ts_23": float(o23[int(a)]["timestamp_sec"]),
                            "ts_24": float(o24[int(b)]["timestamp_sec"]),
                            "bbox_23": list(o23[int(a)]["bbox_xyxy"]),
                            "bbox_24": list(o24[int(b)]["bbox_xyxy"]),
                        }
                        for a, b in zip(i23, i24)
                    ]

                out_png = panels_dir / f"{cid}.png"
                n_rendered = _render_blind_panel(cid, sampled_pairs, sync_ok, all_boxes_by_cam_frame, out_png)
                assert n_rendered >= 1, f"Failed to render frames for {cid}"

                sheet_rows.append({"case_id": cid, "judgment": "", "confidence": "", "notes": ""})
                key_mapping_rows.append(
                    {
                        "case_id": cid,
                        "stratum": item["stratum"],
                        "cam23_key": item["cam23_key"],
                        "cam24_key": item["cam24_key"],
                        "cam23_members": item["cam23_members"],
                        "cam24_members": item["cam24_members"],
                        "in_b5": item["in_b5"],
                        "hist_cos_sim": item["hist_cos_sim"],
                        "repro_cos_sim": item["repro_cos_sim"],
                        "gt23_proxy_diagnostic": item["gt23_proxy"],
                        "gt24_proxy_diagnostic": item["gt24_proxy"],
                        "n_sync": item["n_sync"],
                        "sync_frames_rendered": n_rendered,
                        "sync_available": sync_ok,
                        "d_slp_med_m": item["d_slp_med_m"],
                        "d_ray_med_m": item["d_ray_med_m"],
                        "sampled_source_frames_23": [int(sp["src_frame_23"]) for sp in sampled_pairs],
                        "sampled_source_frames_24": [int(sp["src_frame_24"]) for sp in sampled_pairs],
                    }
                )

            # Reviewer-facing files (NO spoilers, blank answers)
            with (BLIND_OUT_DIR / "blind_review_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["case_id", "judgment", "confidence", "notes"])
                writer.writeheader()
                writer.writerows(sheet_rows)

            reviewer_md = """# 人工盲审说明（本地离线）

1. 打开同目录的 `blind_review_viewer.html`（完全离线本地运行，无需联网）。
2. 每个案例展示 `View A`（左侧）与 `View B`（右侧）多帧双视角拼图，每侧包含场景上下文图（目标行人带绿框）和紧凑全身图；画面内所有行人头部均已高斯模糊脱敏。
3. 请仅依据衣着、背包、体型、步态与相对位置判断是否属于同一行人，在以下三个标签中选择其一：
   - `same_person`（快捷键 `1`）：同人
   - `diff_person`（快捷键 `2`）：异人
   - `uncertain`（快捷键 `3`）：无法判断（例如遮挡严重、画质不足或画面不明确）
4. `confidence`（`high` / `medium` / `low`）与 `notes` 可选填。
5. 完成标注后点击 **Export CSV** 导出结果，并保存回本目录（例如 `blind_review_sheet_completed.csv`）。也可以直接编辑空白表 `blind_review_sheet.csv`。
6. 请勿提前打开 `PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW/` 目录，以保证盲审独立性。
"""
            (BLIND_OUT_DIR / "README_REVIEWER.md").write_text(reviewer_md, encoding="utf-8")
            (BLIND_OUT_DIR / "blind_review_viewer.html").write_text(_build_offline_viewer_html(case_ids), encoding="utf-8")

            # Isolated private key & sampling manifest
            sampling_manifest = {
                "generated_at": _now_iso(),
                "seed": 20261227,
                "metric_tier": "proxy_diagnostic_until_human_verified",
                "total_cases": len(selected),
                "candidate_pool_size": len(all_pool),
                "strata_counts": dict(Counter(x["stratum"] for x in selected)),
                "sampling_method": {
                    "A_b5_accepted": "All 24 historical B5 accepted cross-camera links (includes suspected GT splits, far outlier, unmatched GT=None, and stitched-member links).",
                    "B_non_b5_close_or_split_suspect": "Up to 12 non-B5 overlapping stitched pairs (n_sync>=3, d_slp_med_m<1.2m): prioritized up to 4 missed proxy same-GT, up to 5 close diff-GT split suspects, up to 3 close none-GT, then highest cosine.",
                    "C_control_distractors": "Up to 12 non-B5 overlapping stitched pairs (n_sync>=3): up to 6 hard appearance-similar mid/far controls + remaining random far controls (d_slp_med_m>=3.5m).",
                },
                "close_pool_available": len(close_cands),
                "hard_ctrl_pool_available": len(hard_ctrl_pool),
                "far_ctrl_pool_available": len(far_ctrl_pool),
            }
            (priv_dir / "sampling_manifest.json").write_text(json.dumps(sampling_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            (priv_dir / "blind_key_mapping.json").write_text(json.dumps(key_mapping_rows, indent=2, ensure_ascii=False), encoding="utf-8")
            with (priv_dir / "blind_key_mapping.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(key_mapping_rows[0].keys()))
                writer.writeheader()
                for kr in key_mapping_rows:
                    flat = dict(kr)
                    flat["cam23_members"] = ";".join(kr["cam23_members"])
                    flat["cam24_members"] = ";".join(kr["cam24_members"])
                    flat["sampled_source_frames_23"] = ";".join(str(x) for x in kr["sampled_source_frames_23"])
                    flat["sampled_source_frames_24"] = ";".join(str(x) for x in kr["sampled_source_frames_24"])
                    writer.writerow(flat)

            # Automated spoiler-leak verification across reviewer-facing artifacts
            forbidden = [
                "cam_23:T", "cam_24:T", "cam_23", "cam_24",
                "cos_sim", "cosine", "d_slp", "d_ray",
                "proxy_TP", "proxy_FP", "gt23", "gt24",
                "stratum", "2796", "2797", "2798", "2725", "2726", "2730", "2716",
            ]
            leaks = []
            for fname in ("blind_review_viewer.html", "blind_review_sheet.csv", "README_REVIEWER.md"):
                txt = (BLIND_OUT_DIR / fname).read_text(encoding="utf-8")
                for tok in forbidden:
                    if tok in txt:
                        leaks.append((fname, tok))
            for pf in panels_dir.iterdir():
                for tok in forbidden:
                    if tok in pf.name:
                        leaks.append((pf.name, tok))
            assert not leaks, f"Spoiler leak detected in blind review files: {leaks}"

            print(
                f"[stage0:blind] Built {len(case_ids)} blurred blind review panels "
                f"(strata={sampling_manifest['strata_counts']}); spoiler_leaks=0"
            )
            print(f"[stage0:blind] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 Plaza 3D geometry prep runner")
    parser.add_argument("--step", choices=["val", "a0", "audit", "blind", "all"], required=True)
    args = parser.parse_args()

    if args.step in ("val", "all"):
        step_val()
    if args.step in ("a0", "all"):
        step_a0()
    if args.step in ("audit", "all"):
        step_audit()
    if args.step in ("blind", "all"):
        step_blind()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
