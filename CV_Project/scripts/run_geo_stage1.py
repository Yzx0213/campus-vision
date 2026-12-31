"""Reproducible runner for Plaza Stage 1: Val calibration/freeze, A0-A3 & sub-ablations, and blind-gap audit.

Steps:
  --step calibrate-val    : Calibrate geometry scales on Val (3000..4199) ONLY & freeze SHA256.
  --step run-val          : Run A0, A1, A2, A3_interp, A3_dyn, A3 on Stage 0 Val stitched tracklets.
  --step run-test         : Verify frozen SHA256 gate, then run all 6 methods on frozen B5 Test tracklets.
  --step check-blind-gap  : Audit union of Test predictions vs Stage 0 48-case pool; build supplement if missing.
  --step all              : Execute calibrate-val -> run-val -> run-test -> check-blind-gap.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from src.association.geometry_cost import (  # noqa: E402
    VALID_GEOMETRY_MODES,
    GeometryCostConfig,
    GeometryCostEvaluator,
)
from src.association.stitching import (  # noqa: E402
    resolve_stitching_provenance,
    stitch_same_camera_tracklets_with_map,
)
from src.association.topology import CameraTopology  # noqa: E402
from src.data_manager.schemas import Tracklet, TrackObservation  # noqa: E402
from src.data_manager.video_loader import load_cameras_config  # noqa: E402
from src.evaluation.mtmct_metrics import map_tracklets_to_gt  # noqa: E402
from src.evaluation.scout_gt import compute_iou_xyxy, load_scout_mot_gt  # noqa: E402
from src.geometry.calibration import (  # noqa: E402
    SlantedPlane,
    backproject_pixel_to_plane,
    compute_foot_vertical_jacobian,
    load_calibration,
    skew_ray_closest_distance,
    undistort_pixel_rays_world,
)
from src.privacy.anonymizer import AnonymousIdManager, blur_pedestrian_heads  # noqa: E402
from src.utils.paths import resolve_path_token  # noqa: E402

STAGE0_DIR = PROJECT_ROOT / "experiments" / "geo_stage0"
STAGE1_DIR = PROJECT_ROOT / "experiments" / "geo_stage1"
CFG_DIR = STAGE1_DIR / "configs"
CAL_OUT_DIR = STAGE1_DIR / "calibration"
LOGS_DIR = STAGE1_DIR / "logs"

STAGE0_VAL_DIR = STAGE0_DIR / "val_plaza"
STAGE0_A0_DIR = STAGE0_DIR / "a0_repro"
STAGE0_BLIND_MAP = (
    STAGE0_DIR / "blind_review" / "PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW" / "blind_key_mapping.json"
)
HIST_B5_DIR = PROJECT_ROOT / "outputs" / "scout_plaza_b5"
BASE_CFG_PATH = PROJECT_ROOT / "configs" / "base_config.yaml"
PLAZA_TEST_CAMS_YAML = PROJECT_ROOT / "configs" / "scout_plaza_cam23_24.yaml"
PLAZA_VAL_CAMS_YAML = STAGE0_DIR / "configs" / "scout_plaza_val_cam23_24.yaml"
VAL_CALIB_YAML = PROJECT_ROOT / "experiments" / "revised_metrics" / "val_calibrated_params.yaml"

SCOUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"
CAL_DIR = SCOUT_ROOT / "calibrations"
MOT_DIR = SCOUT_ROOT / "annotations" / "mot_format" / "sequence_2"
IMG_DIR = SCOUT_ROOT / "images" / "sequence_2"

FROZEN_YAML = CFG_DIR / "frozen_stage1_params.yaml"
FROZEN_JSON = CFG_DIR / "frozen_stage1_params.json"
FROZEN_SHA = CFG_DIR / "frozen_stage1_params.sha256"

VAL_RANGE = (3000, 4199)
TEST_RANGE = (8400, 9599)
IMG_WH = (1920, 1080)

METHODS: list[tuple[str, str]] = [
    ("a0", "none"),
    ("a1", "hard_gate"),
    ("a2", "soft_fixed"),
    ("a3_interp", "soft_interp"),
    ("a3_dyn", "soft_dynamic"),
    ("a3", "soft_full"),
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


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm_pair(a: str, b: str) -> tuple[str, str]:
    if a.startswith("cam_24:") and b.startswith("cam_23:"):
        return (b, a)
    if a.startswith("cam_23:") and b.startswith("cam_24:"):
        return (a, b)
    return (a, b) if a <= b else (b, a)


def _stats_dict(arr: np.ndarray | list[float], ndigits: int = 4) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"count": 0, "min": None, "median": None, "mean": None, "p75": None, "p90": None, "p95": None, "p99": None, "max": None}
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


def _load_plaza_priors() -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(VAL_CALIB_YAML.read_text(encoding="utf-8")) or {}
    return dict(data["scenarios"]["plaza"]["directed_temporal_priors"])


_OUT_SUBDIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _validate_out_subdir(out_subdir: str | None) -> str | None:
    """Validate an optional single-segment safe relative output subdirectory name."""
    if out_subdir is None:
        return None
    if not isinstance(out_subdir, str):
        raise ValueError(f"--out-subdir must be a string or None, got {type(out_subdir).__name__}")
    if out_subdir == "" or out_subdir != out_subdir.strip():
        raise ValueError(f"Invalid --out-subdir {out_subdir!r}: empty or padded whitespace")
    if out_subdir in (".", "..") or ".." in out_subdir or "/" in out_subdir or "\\" in out_subdir or ":" in out_subdir:
        raise ValueError(f"Invalid --out-subdir {out_subdir!r}: path separators, traversal, or drive letters forbidden")
    if not _OUT_SUBDIR_RE.fullmatch(out_subdir):
        raise ValueError(f"Invalid --out-subdir {out_subdir!r}: allowed pattern is {_OUT_SUBDIR_RE.pattern}")
    if out_subdir.split(".", 1)[0].upper() in _WIN_RESERVED_NAMES:
        raise ValueError(f"Invalid --out-subdir {out_subdir!r}: Windows reserved device name")
    return out_subdir


def _safe_child_dir(parent: Path, out_subdir: str | None) -> Path:
    """Resolve ``parent / out_subdir`` safely and guarantee it stays directly inside ``parent``."""
    safe = _validate_out_subdir(out_subdir)
    if safe is None:
        return parent
    parent_res = parent.resolve()
    target_res = (parent_res / safe).resolve()
    if target_res.parent != parent_res:
        raise ValueError(f"Resolved --out-subdir {target_res} escapes parent directory {parent_res}")
    return target_res


def _extract_frozen_methods(frozen_payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract ordered ``(method_name, geometry_mode)`` tuples strictly from frozen YAML payload."""
    methods_raw = frozen_payload.get("methods")
    if not isinstance(methods_raw, dict) or not methods_raw:
        raise ValueError("Frozen YAML 'methods' must be a non-empty mapping")
    out: list[tuple[str, str]] = []
    for m_name, m_mode in methods_raw.items():
        name_s = str(m_name).strip()
        mode_s = str(m_mode).strip()
        if not name_s or "/" in name_s or "\\" in name_s or ".." in name_s or ":" in name_s:
            raise ValueError(f"Invalid method name in frozen YAML: {m_name!r}")
        if mode_s not in VALID_GEOMETRY_MODES:
            raise ValueError(
                f"Invalid geometry mode {mode_s!r} for method {name_s!r}; expected one of {sorted(VALID_GEOMETRY_MODES)}"
            )
        out.append((name_s, mode_s))
    return out


def load_verified_frozen_params(
    frozen_yaml: Path | None = None,
    frozen_sha: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Read frozen YAML bytes once, verify SHA256 on those exact bytes, and parse payload from them.

    Never reads ``FROZEN_JSON`` at runtime so mutating the companion JSON cannot alter execution,
    while any mutation of the YAML aborts immediately with ``ValueError``.
    """
    yaml_path = FROZEN_YAML if frozen_yaml is None else Path(frozen_yaml)
    sha_path = FROZEN_SHA if frozen_sha is None else Path(frozen_sha)
    if not yaml_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError(
            f"Frozen Stage 1 config or SHA256 missing: {yaml_path}, {sha_path}. Run calibrate-val first."
        )
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    raw_bytes = yaml_path.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest().lower()
    if actual != expected:
        raise ValueError(
            f"Frozen parameter SHA256 mismatch! expected={expected}, actual={actual} ({yaml_path})"
        )
    payload = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Frozen YAML must parse to a mapping: {yaml_path}")
    required_keys = (
        "cameras",
        "calibration_paths",
        "plane",
        "association",
        "geometry_base_params",
        "methods",
    )
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ValueError(f"Frozen YAML missing required keys {missing}: {yaml_path}")
    cameras = payload["cameras"]
    cal_paths = payload["calibration_paths"]
    if not isinstance(cameras, list) or len(cameras) < 2:
        raise ValueError(f"Frozen YAML 'cameras' must contain >= 2 cameras, got {cameras!r}")
    if not isinstance(cal_paths, dict):
        raise ValueError("Frozen YAML 'calibration_paths' must be a mapping")
    for cid in cameras:
        if str(cid) not in cal_paths:
            raise ValueError(f"Frozen YAML 'calibration_paths' missing entry for camera {cid!r}")
    _extract_frozen_methods(payload)
    return payload, actual


def verify_frozen_params_sha256(
    frozen_yaml: Path | None = None,
    frozen_sha: Path | None = None,
) -> str:
    """Hard freeze gate: refuses execution if frozen Val YAML parameters were tampered with."""
    _, actual = load_verified_frozen_params(frozen_yaml=frozen_yaml, frozen_sha=frozen_sha)
    return actual


# ---------------------------------------------------------------------------
# Step 1: Val-only calibration & parameter freeze
# ---------------------------------------------------------------------------
def step_calibrate_val() -> None:
    calib_out_path = CAL_OUT_DIR / "val_geometry_calibration.json"
    existing_frozen = [p for p in (FROZEN_YAML, FROZEN_JSON, FROZEN_SHA, calib_out_path) if p.exists()]
    if existing_frozen:
        raise FileExistsError(
            "Refusing to overwrite existing frozen Val calibration artifacts: "
            + ", ".join(str(p) for p in existing_frozen)
        )
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    CAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "calibrate_val.log"

    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage1:calibrate-val] Started at {_now_iso()}")
            gp_path = STAGE0_VAL_DIR / "val_geometry_params.json"
            gp = json.loads(gp_path.read_text(encoding="utf-8"))
            plane = SlantedPlane.from_dict(gp)
            plane_z_p90 = float(gp["slanted_plane_val"]["z_residual_abs_m"]["p90"])

            c23 = load_calibration(CAL_DIR / "cam_23.json", "cam_23")
            c24 = load_calibration(CAL_DIR / "cam_24.json", "cam_24")
            calibs = {"cam_23": c23, "cam_24": c24}

            # Single-camera Val detector backprojection error distributions (STRICTLY Val 3000..4199!)
            per_cam_stats: dict[str, Any] = {}
            all_untrunc_px_v: list[float] = []
            all_int_errs: list[float] = []
            all_trunc_errs: list[float] = []
            det_matched: dict[str, dict[int, list[tuple[dict[str, Any], np.ndarray]]]] = {}

            for cam in ("cam_23", "cam_24"):
                td = json.loads((STAGE0_VAL_DIR / "phase1_tracking" / f"tracks_{cam}.json").read_text(encoding="utf-8"))
                sids = td["stats"]["source_frame_ids"]
                assert int(sids[0]) == VAL_RANGE[0] and int(sids[-1]) == VAL_RANGE[1]
                gt = load_scout_mot_gt(MOT_DIR / f"{cam}.txt", VAL_RANGE[0], VAL_RANGE[1], source_frame_ids=sids)
                by_f: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for trk in td["tracklets"]:
                    for o in trk["observations"]:
                        by_f[int(o["frame_idx"])].append(o)

                errs_all, errs_int, errs_trunc, px_v_vals = [], [], [], []
                m_by_f: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
                for fi, olist in by_f.items():
                    gts = gt.get(fi, [])
                    if not gts:
                        continue
                    for o in olist:
                        b = tuple(float(x) for x in o["bbox_xyxy"])
                        best_i, best_g = 0.0, None
                        for g in gts:
                            iou = compute_iou_xyxy(b, g["bbox_xyxy"])
                            if iou > best_i:
                                best_i, best_g = iou, g
                        if best_g is None or best_i < 0.50:
                            continue
                        w_gt = np.asarray(best_g["world_xyz"], dtype=np.float64)
                        m_by_f[fi].append((o, w_gt))
                        uv = np.array([[0.5 * (b[0] + b[2]), b[3]]], dtype=np.float64)
                        p_w, ok_p = backproject_pixel_to_plane(uv, calibs[cam], plane, use_distortion=True)
                        jv, ok_j = compute_foot_vertical_jacobian(uv, calibs[cam], plane, dv_px=1.0, use_distortion=True)
                        if not (ok_p[0] and ok_j[0]):
                            continue
                        err = float(np.linalg.norm(p_w[0, :2] - w_gt[:2]))
                        trunc = (b[3] >= IMG_WH[1] - 5.0) or (b[0] <= 5.0) or (b[2] >= IMG_WH[0] - 5.0)
                        errs_all.append(err)
                        if trunc:
                            errs_trunc.append(err)
                            all_trunc_errs.append(err)
                        else:
                            errs_int.append(err)
                            all_int_errs.append(err)
                            if jv[0] > 1e-4:
                                px_v_vals.append(err / float(jv[0]))
                                all_untrunc_px_v.append(err / float(jv[0]))

                det_matched[cam] = m_by_f
                per_cam_stats[cam] = {
                    "matched_det_boxes_iou0p5": len(errs_all),
                    "xy_err_all_m": _stats_dict(errs_all),
                    "xy_err_interior_m": _stats_dict(errs_int),
                    "xy_err_truncated_m": _stats_dict(errs_trunc),
                    "implied_sigma_px_v_untrunc": _stats_dict(px_v_vals, ndigits=3),
                }

            # Cross-view Val pairs matched to IDENTICAL 3D GT world point (<=0.05m) on same frame (ID-noise-free!)
            d_slp_same3d, d_ray_same3d = [], []
            d_slp_ut, d_ray_ut, d_slp_tr = [], [], []
            for fi in sorted(set(det_matched["cam_23"]) & set(det_matched["cam_24"])):
                for o23, w23 in det_matched["cam_23"][fi]:
                    for o24, w24 in det_matched["cam_24"][fi]:
                        if float(np.linalg.norm(w23 - w24)) > 0.05:
                            continue
                        b1, b2 = o23["bbox_xyxy"], o24["bbox_xyxy"]
                        uv1 = np.array([[0.5 * (b1[0] + b1[2]), b1[3]]], dtype=np.float64)
                        uv2 = np.array([[0.5 * (b2[0] + b2[2]), b2[3]]], dtype=np.float64)
                        p1, ok1 = backproject_pixel_to_plane(uv1, c23, plane, use_distortion=True)
                        p2, ok2 = backproject_pixel_to_plane(uv2, c24, plane, use_distortion=True)
                        u1, ru1 = undistort_pixel_rays_world(uv1, c23, use_distortion=True)
                        u2, ru2 = undistort_pixel_rays_world(uv2, c24, use_distortion=True)
                        trunc = (
                            b1[3] >= IMG_WH[1] - 5.0
                            or b2[3] >= IMG_WH[1] - 5.0
                            or b1[0] <= 5.0
                            or b1[2] >= IMG_WH[0] - 5.0
                            or b2[0] <= 5.0
                            or b2[2] >= IMG_WH[0] - 5.0
                        )
                        if ok1[0] and ok2[0]:
                            ds = float(np.linalg.norm(p1[0, :2] - p2[0, :2]))
                            d_slp_same3d.append(ds)
                            if trunc:
                                d_slp_tr.append(ds)
                            else:
                                d_slp_ut.append(ds)
                        if ru1[0] and ru2[0]:
                            dr, r_ok, _, _ = skew_ray_closest_distance(c23.camera_center, u1[0], c24.camera_center, u2[0])
                            if r_ok:
                                d_ray_same3d.append(dr)
                                if not trunc:
                                    d_ray_ut.append(dr)

            # Prespecified engineering constants vs Val-estimated parameters
            hard_k_sigma = 3.0
            prespecified_constants = {
                "sync_max_dt_sec": 0.15,
                "dup_ts_eps_sec": 1e-4,
                "max_interp_span_sec": 0.35,
                "max_interp_foot_speed_px_per_sec": 600.0,
                "min_support_frames": 3,
                "full_support_frames": 8,
                "beta_slp": 0.5,
                "lambda_g": 0.35,
                "hard_k_sigma": hard_k_sigma,
                "hard_contradiction_frac": 0.75,
                "single_modality_hard_scale": 1.25,
                "trunc_relax_factor": 1.5,
                "trunc_ratio_relax_thresh": 0.5,
                "far_jv_thresh_m_per_px": 0.04,
                "v_ped_mps": 1.4,
                "min_r_unc": 0.35,
                "img_wh": list(IMG_WH),
                "border_trunc_pad_px": 5.0,
                "max_range_m": 500.0,
                "min_ray_sin_angle": 1e-3,
                "use_distortion": True,
                "similarity_threshold": 0.65,
                "temporal_prior_weight": 0.10,
                "unmatched_penalty": 0.225,
                "dummy_pair_threshold": 0.45,
            }

            sigma_slp_fixed = round(float(np.percentile(d_slp_same3d, 95)), 4)
            sigma_ray_fixed = round(float(np.percentile(d_ray_same3d, 95)), 4)
            tau_slp_hard = round(hard_k_sigma * sigma_slp_fixed, 4)
            tau_ray_hard = round(hard_k_sigma * sigma_ray_fixed, 4)
            sigma_px_v = round(float(np.median(all_untrunc_px_v)), 4)
            med_int = float(np.median(all_int_errs))
            med_tr = float(np.median(all_trunc_errs))
            sigma_trunc_m = round(math.sqrt(max(0.0, med_tr ** 2 - med_int ** 2)), 4)
            sigma_floor_m = round(max(3.0 * plane_z_p90, 0.15), 4)

            val_estimated = {
                "sigma_slp_fixed": sigma_slp_fixed,
                "sigma_ray_fixed": sigma_ray_fixed,
                "tau_slp_hard": tau_slp_hard,
                "tau_ray_hard": tau_ray_hard,
                "sigma_px_v": sigma_px_v,
                "sigma_trunc_m": sigma_trunc_m,
                "sigma_floor_m": sigma_floor_m,
            }

            calib_report = {
                "generated_at": _now_iso(),
                "calibration_split": "val_only (sequence_2 frames 3000..4199)",
                "uses_test_data": False,
                "uses_noisy_cross_cam_gt_ids": False,
                "uses_blind_review_labels": False,
                "plane_source": str(gp_path),
                "plane": plane.to_dict(),
                "plane_val_z_resid_p90_m": plane_z_p90,
                "per_camera_val_det_error": per_cam_stats,
                "pooled_interior_xy_err_m": _stats_dict(all_int_errs),
                "pooled_truncated_xy_err_m": _stats_dict(all_trunc_errs),
                "pooled_untrunc_implied_px_v": _stats_dict(all_untrunc_px_v, ndigits=3),
                "val_same_3d_point_cross_view": {
                    "rule": "Same-frame Val detections IoU>=0.50 matched to identical 3D GT world point (||w23-w24||<=0.05m)",
                    "d_slp_all_m": _stats_dict(d_slp_same3d),
                    "d_slp_untrunc_m": _stats_dict(d_slp_ut),
                    "d_slp_trunc_m": _stats_dict(d_slp_tr),
                    "d_ray_all_m": _stats_dict(d_ray_same3d),
                    "d_ray_untrunc_m": _stats_dict(d_ray_ut),
                },
                "estimation_formulas": {
                    "sigma_slp_fixed": "P95(VAL_SAME3D d_slp_all_m)",
                    "sigma_ray_fixed": "P95(VAL_SAME3D d_ray_all_m)",
                    "tau_slp_hard": "hard_k_sigma * sigma_slp_fixed (3.0 * P95)",
                    "tau_ray_hard": "hard_k_sigma * sigma_ray_fixed (3.0 * P95)",
                    "sigma_px_v": "median(err_xy_untrunc / J_v) across pooled Val cam_23+cam_24 detections",
                    "sigma_trunc_m": "sqrt(max(0, median(err_trunc)^2 - median(err_interior)^2))",
                    "sigma_floor_m": "max(3.0 * val_plane_z_resid_p90_m, 0.15)",
                },
                "prespecified_engineering_constants": prespecified_constants,
                "val_estimated_parameters": val_estimated,
            }
            (CAL_OUT_DIR / "val_geometry_calibration.json").write_text(
                json.dumps(calib_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # Freeze Stage 1 parameters & SHA256
            frozen_payload = {
                "frozen_at": _now_iso(),
                "calibration_split": "val_only_3000_4199",
                "uses_test_data": False,
                "cameras": ["cam_23", "cam_24"],
                "calibration_paths": {
                    "cam_23": "${PROJECT_ROOT}/Datasets/SCOUT/scout/calibrations/cam_23.json",
                    "cam_24": "${PROJECT_ROOT}/Datasets/SCOUT/scout/calibrations/cam_24.json",
                },
                "plane_params_json": "${PROJECT_ROOT}/experiments/geo_stage0/val_plaza/val_geometry_params.json",
                "plane": plane.to_dict(),
                "association": {
                    "similarity_threshold": 0.65,
                    "assignment_mode": "pre_gated_dummy",
                    "temporal_prior_weight": 0.10,
                    "temporal_priors": _load_plaza_priors(),
                    "enable_same_cam_stitching": True,
                    "stitch_max_gap_sec": 5.0,
                    "stitch_min_sim": 0.70,
                    "stitch_max_speed_px_per_sec": 450.0,
                    "transitive_consistency_check": True,
                    "default_time_window_sec": [0.0, 60.0],
                    "overlap_min_sec": 0.0,
                    "overlap_sync_tolerance_sec": 0.5,
                },
                "geometry_base_params": {
                    **{k: v for k, v in prespecified_constants.items() if k not in {
                        "hard_k_sigma", "similarity_threshold", "temporal_prior_weight",
                        "unmatched_penalty", "dummy_pair_threshold",
                    }},
                    **val_estimated,
                },
                "methods": {m_name: m_mode for m_name, m_mode in METHODS},
                "dummy_boundary_formula": "unmatched_penalty = 0.5 * ((1 - 0.65) + 0.10) = 0.225; dummy_pair_threshold = 0.45",
            }
            FROZEN_YAML.write_text(yaml.safe_dump(frozen_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
            FROZEN_JSON.write_text(json.dumps(frozen_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            frozen_sha_val = _sha256_file(FROZEN_YAML)
            FROZEN_SHA.write_text(f"{frozen_sha_val}  {FROZEN_YAML.name}\n", encoding="utf-8")

            # Generate pipeline-ready base configs for each method (without modifying configs/)
            base_tpl = yaml.safe_load(BASE_CFG_PATH.read_text(encoding="utf-8")) or {}
            plaza_priors = _load_plaza_priors()
            for m_name, m_mode in METHODS:
                mc = json.loads(json.dumps(base_tpl))
                mc["data"]["use_real_timestamps"] = True
                mc["detector"]["conf"] = 0.05
                mc["reid"]["pooling"] = "quality_weighted"
                mc["reid"]["flip_tta"] = False
                mc["privacy"]["retain_raw_crops"] = False
                mc["association"]["similarity_threshold"] = 0.65
                mc["association"]["assignment_mode"] = "pre_gated_dummy"
                mc["association"]["temporal_prior_weight"] = 0.10
                mc["association"]["temporal_priors"] = plaza_priors
                mc["association"]["enable_same_cam_stitching"] = True
                mc["association"]["transitive_consistency_check"] = True
                mc["geometry"] = {
                    "enabled": m_mode != "none",
                    "cameras": ["cam_23", "cam_24"],
                    "plane_params_json": "${PROJECT_ROOT}/experiments/geo_stage0/val_plaza/val_geometry_params.json",
                    "params": {
                        "mode": m_mode,
                        **frozen_payload["geometry_base_params"],
                    },
                }
                (CFG_DIR / f"base_plaza_{m_name}.yaml").write_text(
                    yaml.safe_dump(mc, allow_unicode=True, sort_keys=False), encoding="utf-8"
                )

            print(f"[stage1:calibrate-val] Val SAME3D n_slp={len(d_slp_same3d)}, n_ray={len(d_ray_same3d)}")
            print(f"[stage1:calibrate-val] Estimated: {val_estimated}")
            print(f"[stage1:calibrate-val] Frozen SHA256: {frozen_sha_val}")
            print(f"[stage1:calibrate-val] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Shared tracklet reconstruction & 6-method offline replay
# ---------------------------------------------------------------------------
def _load_val_stitched_tracklets() -> tuple[list[Tracklet], dict[str, list[str]], dict[str, Any]]:
    p1 = STAGE0_VAL_DIR / "phase1_tracking"
    p2 = STAGE0_VAL_DIR / "phase2_association"
    raw_dict: dict[str, dict[str, Any]] = {}
    stats_by_cam: dict[str, Any] = {}
    for cam in ("cam_23", "cam_24"):
        payload = json.loads((p1 / f"tracks_{cam}.json").read_text(encoding="utf-8"))
        stats_by_cam[cam] = payload["stats"]
        for td in payload["tracklets"]:
            raw_dict[str(td["tracklet_key"])] = td

    gid = json.loads((p2 / "global_identities.json").read_text(encoding="utf-8"))
    _, mem_map = resolve_stitching_provenance(gid)
    with np.load(p2 / "tracklet_embeddings.npz", allow_pickle=False) as snpz:
        emb_map = {str(k): snpz["embeddings"][i].astype(np.float32) for i, k in enumerate(snpz["tracklet_keys"].tolist())}

    stitched: list[Tracklet] = []
    for sk, members in sorted(mem_map.items()):
        cam = sk.split(":", 1)[0]
        tid = int(sk.rsplit(":T", 1)[1])
        obs_all: list[TrackObservation] = []
        for mk in members:
            for o in raw_dict[mk]["observations"]:
                obs_all.append(
                    TrackObservation(
                        frame_idx=int(o["frame_idx"]),
                        timestamp_sec=float(o["timestamp_sec"]),
                        bbox_xyxy=tuple(float(x) for x in o["bbox_xyxy"]),
                        conf=float(o["conf"]),
                        source_frame=int(o.get("source_frame", -1)),
                        timestamp_valid=bool(o.get("timestamp_valid", True)),
                    )
                )
        obs_all.sort(key=lambda o: (o.frame_idx, o.timestamp_sec))
        stitched.append(Tracklet(camera_id=cam, local_track_id=tid, observations=obs_all, embedding=emb_map.get(sk)))
    stitched.sort(key=lambda t: (t.start_frame, t.start_time_sec, t.local_track_id))
    return stitched, mem_map, stats_by_cam


def _load_test_stitched_tracklets(
    assoc_cfg: dict[str, Any] | None = None,
) -> tuple[list[Tracklet], dict[str, str], dict[str, list[str]], dict[str, Any]]:
    """Re-stitch from frozen B5 raw tracks + raw_tracklet_embeddings + Stage 0 recomputed quality scores."""
    p1 = HIST_B5_DIR / "phase1_tracking"
    p2 = HIST_B5_DIR / "phase2_association"
    q_data = json.loads((STAGE0_A0_DIR / "recomputed_raw_quality_scores.json").read_text(encoding="utf-8"))
    q_map = {k: float(v["quality_score"]) for k, v in q_data["tracklets"].items()}

    with np.load(p2 / "raw_tracklet_embeddings.npz", allow_pickle=False) as rnpz:
        raw_emb = {str(k): rnpz["embeddings"][i].astype(np.float32) for i, k in enumerate(rnpz["tracklet_keys"].tolist())}

    raw_trks: list[Tracklet] = []
    stats_by_cam: dict[str, Any] = {}
    for cam in ("cam_23", "cam_24"):
        payload = json.loads((p1 / f"tracks_{cam}.json").read_text(encoding="utf-8"))
        stats_by_cam[cam] = payload["stats"]
        for td in payload["tracklets"]:
            k = str(td["tracklet_key"])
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
            raw_trks.append(
                Tracklet(
                    camera_id=str(td["camera_id"]),
                    local_track_id=int(td["local_track_id"]),
                    observations=obs,
                    embedding=raw_emb.get(k),
                    quality_score=q_map.get(k, 0.0),
                )
            )

    if assoc_cfg is None:
        base_cfg = yaml.safe_load(BASE_CFG_PATH.read_text(encoding="utf-8")) or {}
        assoc_cfg = base_cfg.get("association") or {}
    stitched, r2s = stitch_same_camera_tracklets_with_map(
        raw_trks,
        max_gap_sec=float(assoc_cfg.get("stitch_max_gap_sec", 5.0)),
        min_sim=float(assoc_cfg.get("stitch_min_sim", 0.70)),
        max_speed_px_per_sec=float(assoc_cfg.get("stitch_max_speed_px_per_sec", 450.0)),
    )
    mem_map: dict[str, list[str]] = defaultdict(list)
    for rk, sk in sorted(r2s.items()):
        mem_map[sk].append(rk)
    for sk in list(mem_map.keys()):
        rest = sorted(k for k in mem_map[sk] if k != sk)
        mem_map[sk] = [sk, *rest]
    return stitched, r2s, dict(mem_map), stats_by_cam


def _run_split_comparison(
    split_name: str,
    stitched_trks: list[Tracklet],
    raw_to_stitched: dict[str, str],
    cams_yaml: Path,
    frame_range: tuple[int, int],
    stats_by_cam: dict[str, Any],
    ref_a0_gid_path: Path | None,
    out_root: Path,
    frozen_sha_val: str | None = None,
    frozen_yaml: Path | None = None,
    frozen_sha: Path | None = None,
    gt_by_cam_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    yaml_path = FROZEN_YAML if frozen_yaml is None else Path(frozen_yaml)
    sha_path = FROZEN_SHA if frozen_sha is None else Path(frozen_sha)
    frozen_payload, verified_sha = load_verified_frozen_params(
        frozen_yaml=yaml_path,
        frozen_sha=sha_path,
    )
    if frozen_sha_val is not None and frozen_sha_val.lower() != verified_sha:
        raise ValueError(
            f"Caller frozen_sha_val {frozen_sha_val} does not match verified YAML SHA256 {verified_sha}"
        )
    frozen_sha_val = verified_sha
    methods_list = _extract_frozen_methods(frozen_payload)
    cameras = [str(c) for c in frozen_payload["cameras"]]
    cal_paths = frozen_payload["calibration_paths"]
    calibs = {
        cid: load_calibration(resolve_path_token(cal_paths[cid], project_root=PROJECT_ROOT), cid)
        for cid in cameras
    }
    plane = SlantedPlane.from_dict(frozen_payload["plane"])

    _, _, edges = load_cameras_config(cams_yaml)
    assoc_p = frozen_payload["association"]
    topo = CameraTopology(
        edges=edges,
        default_time_window_sec=(float(assoc_p["default_time_window_sec"][0]), float(assoc_p["default_time_window_sec"][1])),
        use_topology=True,
        min_overlap_sec=float(assoc_p["overlap_min_sec"]),
        sync_tolerance_sec=float(assoc_p["overlap_sync_tolerance_sec"]),
        temporal_priors=assoc_p["temporal_priors"],
    )

    # SCOUT GT strictly for proxy_diagnostic summary only
    if gt_by_cam_override is not None:
        gt_by_cam = gt_by_cam_override
    else:
        gt_by_cam = {
            cam: load_scout_mot_gt(
                MOT_DIR / f"{cam}.txt",
                frame_range[0],
                frame_range[1],
                source_frame_ids=stats_by_cam[cam].get("source_frame_ids"),
            )
            for cam in cameras
        }
    trks_by_cam_dict = {
        cam: [t.to_dict(include_observations=True) for t in stitched_trks if t.camera_id == cam]
        for cam in cameras
    }
    k2gt = map_tracklets_to_gt(trks_by_cam_dict, gt_by_cam, iou_thresh=0.50, min_match_ratio=0.30)

    base_geo_params = frozen_payload["geometry_base_params"]
    ref_a0_gid: dict[str, Any] | None = None
    ref_a0_links: dict[tuple[str, str], dict[str, Any]] = {}
    if ref_a0_gid_path is not None and any(m_name == "a0" for m_name, _ in methods_list):
        ref_a0_gid = json.loads(ref_a0_gid_path.read_text(encoding="utf-8"))
        ref_a0_links = {_norm_pair(lk["src_key"], lk["dst_key"]): lk for lk in ref_a0_gid["links"]}

    summary_rows: list[dict[str, Any]] = []
    a0_edges_set: set[tuple[str, str]] = set()
    a0_check: dict[str, Any] = {}

    for m_name, m_mode in methods_list:
        m_dir = out_root / m_name
        p2_dir = m_dir / "phase2_association"
        if m_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing method output directory: {m_dir}")
        p2_dir.mkdir(parents=True, exist_ok=True)

        geo_eval: GeometryCostEvaluator | None = None
        if m_mode != "none":
            gcfg = GeometryCostConfig.from_dict({"mode": m_mode, **base_geo_params})
            geo_eval = GeometryCostEvaluator(calibrations=calibs, plane=plane, config=gcfg)

        associator = CrossCameraAssociator(
            topology=topo,
            similarity_threshold=float(assoc_p["similarity_threshold"]),
            use_hungarian=True,
            assignment_mode=str(assoc_p["assignment_mode"]),
            temporal_prior_weight=float(assoc_p["temporal_prior_weight"]),
            transitive_consistency_check=bool(assoc_p["transitive_consistency_check"]),
            geometry_evaluator=geo_eval,
        )

        t0 = time.perf_counter()
        res = associator.associate(stitched_trks, id_manager=AnonymousIdManager(prefix="Anon-"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        for rk, sk in raw_to_stitched.items():
            if rk not in res["tracklet_to_anon"] and sk in res["tracklet_to_anon"]:
                res["tracklet_to_anon"][rk] = res["tracklet_to_anon"][sk]
        res["raw_to_stitched"] = dict(raw_to_stitched)

        export_association_results(res, stitched_trks, p2_dir, raw_to_stitched=raw_to_stitched)

        cand_audit = res["candidate_audit"]
        assign_audit = res["assignment_audit"]
        (m_dir / "candidate_audit.json").write_text(
            json.dumps(
                {
                    "split": split_name,
                    "method": m_name,
                    "geometry_mode": m_mode,
                    "frozen_sha256": frozen_sha_val,
                    "candidate_count": len(cand_audit),
                    "candidates": cand_audit,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        if cand_audit:
            cand_fields = list(cand_audit[0].keys())
            all_keys = list(cand_fields)
            for row in cand_audit:
                for k in row.keys():
                    if k not in all_keys:
                        all_keys.append(k)
            with (m_dir / "candidate_audit.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=all_keys)
                w.writeheader()
                w.writerows(cand_audit)

        (m_dir / "assignment_audit.json").write_text(
            json.dumps(
                {
                    "split": split_name,
                    "method": m_name,
                    "geometry_mode": m_mode,
                    "frozen_sha256": frozen_sha_val,
                    "offline_association_replay_ms": round(elapsed_ms, 3),
                    "timing_scope_note": "Offline association replay on cached stitched tracklets only (NOT full-video FPS).",
                    "camera_pairs": assign_audit,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Edges & diff vs A0
        cur_links = {_norm_pair(lk.src_key, lk.dst_key): lk.to_dict() for lk in res["links"]}
        cur_edges = set(cur_links.keys())
        if m_name == "a0":
            a0_edges_set = cur_edges
            if ref_a0_gid is not None:
                same_as_stage0 = cur_edges == set(ref_a0_links.keys())
                max_dc = max(
                    (abs(float(cur_links[p]["cosine_sim"]) - float(ref_a0_links[p]["cosine_sim"])) for p in cur_edges & set(ref_a0_links)),
                    default=0.0,
                )
                max_dj = max(
                    (abs(float(cur_links[p]["joint_cost"]) - float(ref_a0_links[p]["joint_cost"])) for p in cur_edges & set(ref_a0_links)),
                    default=0.0,
                )
                a0_check = {
                    "ref_gid_path": str(ref_a0_gid_path),
                    "repro_links_count": len(cur_edges),
                    "ref_links_count": len(ref_a0_links),
                    "repro_identities_count": len(res["identities"]),
                    "ref_identities_count": int(ref_a0_gid["total_identities"]),
                    "same_undirected_edges": same_as_stage0,
                    "max_abs_delta_cos_sim": round(max_dc, 8),
                    "max_abs_delta_joint_cost": round(max_dj, 8),
                }

        added = sorted(cur_edges - a0_edges_set)
        dropped = sorted(a0_edges_set - cur_edges)
        retained = sorted(cur_edges & a0_edges_set)

        same_cam_conflicts = 0
        for gid in res["identities"]:
            cams = [k.split(":", 1)[0] for k in gid.tracklet_keys]
            if len(cams) != len(set(cams)):
                same_cam_conflicts += 1

        fallback_counts = Counter(r["geo_status"] for r in cand_audit if r.get("geo_fallback_to_a0"))
        hard_rej_counts = Counter(r["geo_reject_reason"] for r in cand_audit if r.get("geo_hard_reject"))
        outcome_counts = Counter(r["assignment_outcome"] for r in cand_audit)

        diff_payload = {
            "split": split_name,
            "method": m_name,
            "geometry_mode": m_mode,
            "added_vs_a0": [f"{a}<->{b}" for a, b in added],
            "dropped_vs_a0": [f"{a}<->{b}" for a, b in dropped],
            "retained_vs_a0": [f"{a}<->{b}" for a, b in retained],
            "added_count": len(added),
            "dropped_count": len(dropped),
            "retained_count": len(retained),
            "same_cam_conflicts": same_cam_conflicts,
            "fallback_counts": dict(fallback_counts),
            "hard_reject_counts": dict(hard_rej_counts),
            "assignment_outcome_counts": dict(outcome_counts),
            "offline_association_replay_ms": round(elapsed_ms, 3),
        }
        (m_dir / "diff_vs_a0.json").write_text(json.dumps(diff_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Proxy diagnostic counts on SCOUT sequence_2 GT (NEVER authoritative!)
        proxy_tp = proxy_fp = proxy_none = 0
        for k23, k24 in cur_edges:
            g23, g24 = k2gt.get(k23), k2gt.get(k24)
            if g23 is not None and g24 is not None:
                if g23 == g24:
                    proxy_tp += 1
                else:
                    proxy_fp += 1
            else:
                proxy_none += 1

        summary_rows.append(
            {
                "split": split_name,
                "method": m_name,
                "geometry_mode": m_mode,
                "frozen_sha256": frozen_sha_val or "val_calibration_phase",
                "stitched_tracklets": len(stitched_trks),
                "total_identities": len(res["identities"]),
                "cross_cam_identities": sum(1 for g in res["identities"] if len(g.cameras) > 1),
                "links_count": len(cur_edges),
                "added_vs_a0": len(added),
                "dropped_vs_a0": len(dropped),
                "retained_vs_a0": len(retained),
                "candidates_passed_app_topo": len(cand_audit),
                "hard_rejected_geo": sum(hard_rej_counts.values()),
                "fallback_to_a0_geo": sum(fallback_counts.values()),
                "dummy_rejected_above_boundary": int(outcome_counts.get("dummy_rejected_above_boundary", 0)),
                "lost_competition": int(outcome_counts.get("lost_competition", 0)),
                "global_conflict": int(outcome_counts.get("global_conflict", 0)),
                "same_cam_conflicts": same_cam_conflicts,
                "offline_association_replay_ms": round(elapsed_ms, 3),
                "metric_tier": "proxy_diagnostic",
                "proxy_tp_count": proxy_tp,
                "proxy_fp_diff_gt_count": proxy_fp,
                "proxy_gt_none_count": proxy_none,
            }
        )
        print(
            f"[stage1:{split_name}:{m_name}] mode={m_mode} | links={len(cur_edges)} "
            f"(+{len(added)}/-{len(dropped)}) | hard_rej={sum(hard_rej_counts.values())} "
            f"| dummy_rej={outcome_counts.get('dummy_rejected_above_boundary', 0)} "
            f"| fallback={sum(fallback_counts.values())} | {elapsed_ms:.2f}ms"
        )

    if a0_check:
        assert a0_check.get("same_undirected_edges"), f"A0 reproduction failed on {split_name}: {a0_check}"
    return {
        "generated_at": _now_iso(),
        "split": split_name,
        "frozen_yaml_path": str(yaml_path),
        "frozen_sha256": frozen_sha_val,
        "methods_executed": [m_name for m_name, _ in methods_list],
        "timing_scope_note": "Offline association replay on cached stitched tracklets only (NOT full-video FPS).",
        "metric_tier": "proxy_diagnostic",
        "disclaimer": (
            "Dropped link counts or reduced 3D distances do NOT by themselves prove identity precision gains. "
            "SCOUT sequence_2 GT cross-camera counts are proxy_diagnostic only until human blind review completes."
        ),
        "a0_reproduction_check": a0_check,
        "rows": summary_rows,
    }


def step_run_val(out_subdir: str | None = None) -> None:
    safe_subdir = _validate_out_subdir(out_subdir)
    frozen_payload, sha_val = load_verified_frozen_params()
    methods_list = _extract_frozen_methods(frozen_payload)
    out_root = _safe_child_dir(STAGE1_DIR / "runs" / "val", safe_subdir)
    sum_dir = STAGE1_DIR / "summary"
    tag = f"_{safe_subdir}" if safe_subdir else ""
    sum_json = sum_dir / f"val_comparison{tag}.json"
    sum_csv = sum_dir / f"val_comparison{tag}.csv"
    log_path = LOGS_DIR / f"run_val{tag}.log"

    conflicts: list[Path] = []
    if safe_subdir is not None and out_root.exists():
        conflicts.append(out_root)
    for m_name, _ in methods_list:
        if (out_root / m_name).exists():
            conflicts.append(out_root / m_name)
    for p in (sum_json, sum_csv, log_path):
        if p.exists():
            conflicts.append(p)
    if conflicts:
        raise FileExistsError(
            "Refusing to overwrite existing Val run artifacts (pass a new --out-subdir): "
            + ", ".join(str(p) for p in conflicts)
        )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage1:run-val] Started at {_now_iso()} | out_subdir={safe_subdir!r}")
            print(f"[stage1:run-val] Frozen YAML verified OK: {FROZEN_YAML} (sha256={sha_val})")
            stitched, mem_map, stats_by_cam = _load_val_stitched_tracklets()
            r2s = {mk: sk for sk, mlist in mem_map.items() for mk in mlist}
            summary = _run_split_comparison(
                split_name="val",
                stitched_trks=stitched,
                raw_to_stitched=r2s,
                cams_yaml=PLAZA_VAL_CAMS_YAML,
                frame_range=VAL_RANGE,
                stats_by_cam=stats_by_cam,
                ref_a0_gid_path=STAGE0_VAL_DIR / "phase2_association" / "global_identities.json",
                out_root=out_root,
                frozen_sha_val=sha_val,
                frozen_yaml=FROZEN_YAML,
                frozen_sha=FROZEN_SHA,
            )
            sum_dir.mkdir(parents=True, exist_ok=True)
            sum_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            with sum_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(summary["rows"][0].keys()))
                w.writeheader()
                w.writerows(summary["rows"])
            print(f"[stage1:run-val] A0 check: {summary['a0_reproduction_check']}")
            print(f"[stage1:run-val] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def step_run_test(out_subdir: str | None = None) -> None:
    safe_subdir = _validate_out_subdir(out_subdir)
    # HARD FREEZE GATE before loading any Test data
    frozen_payload, sha_val = load_verified_frozen_params()
    methods_list = _extract_frozen_methods(frozen_payload)
    out_root = _safe_child_dir(STAGE1_DIR / "runs" / "test", safe_subdir)
    sum_dir = STAGE1_DIR / "summary"
    tag = f"_{safe_subdir}" if safe_subdir else ""
    sum_json = sum_dir / f"test_comparison{tag}.json"
    sum_csv = sum_dir / f"test_comparison{tag}.csv"
    comb_json = sum_dir / f"stage1_comparison{tag}.json"
    comb_csv = sum_dir / f"stage1_comparison{tag}.csv"
    log_path = LOGS_DIR / f"run_test{tag}.log"

    conflicts: list[Path] = []
    if safe_subdir is not None and out_root.exists():
        conflicts.append(out_root)
    for m_name, _ in methods_list:
        if (out_root / m_name).exists():
            conflicts.append(out_root / m_name)
    for p in (sum_json, sum_csv, comb_json, comb_csv, log_path):
        if p.exists():
            conflicts.append(p)
    if conflicts:
        raise FileExistsError(
            "Refusing to overwrite existing Test run artifacts (pass a new --out-subdir): "
            + ", ".join(str(p) for p in conflicts)
        )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage1:run-test] Started at {_now_iso()} | out_subdir={safe_subdir!r}")
            print(f"[stage1:run-test] Frozen YAML verified OK: {FROZEN_YAML} (sha256={sha_val})")
            stitched, r2s, _, stats_by_cam = _load_test_stitched_tracklets(
                assoc_cfg=frozen_payload["association"]
            )
            summary = _run_split_comparison(
                split_name="test",
                stitched_trks=stitched,
                raw_to_stitched=r2s,
                cams_yaml=PLAZA_TEST_CAMS_YAML,
                frame_range=TEST_RANGE,
                stats_by_cam=stats_by_cam,
                ref_a0_gid_path=STAGE0_A0_DIR / "phase2_association" / "global_identities.json",
                out_root=out_root,
                frozen_sha_val=sha_val,
                frozen_yaml=FROZEN_YAML,
                frozen_sha=FROZEN_SHA,
            )
            # Also verify endpoints vs historical B5 when a0 is included
            if any(m_name == "a0" for m_name, _ in methods_list):
                hist_gid = json.loads((HIST_B5_DIR / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
                a0_gid = json.loads((out_root / "a0" / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
                hl = {_norm_pair(l["src_key"], l["dst_key"]): l for l in hist_gid["links"]}
                al = {_norm_pair(l["src_key"], l["dst_key"]): l for l in a0_gid["links"]}
                summary["historical_b5_a0_check"] = {
                    "same_undirected_edges": set(hl) == set(al),
                    "max_abs_delta_cos_sim": round(
                        max(abs(float(al[p]["cosine_sim"]) - float(hl[p]["cosine_sim"])) for p in set(hl) & set(al)),
                        8,
                    ),
                }

            sum_dir.mkdir(parents=True, exist_ok=True)
            sum_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            with sum_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(summary["rows"][0].keys()))
                w.writeheader()
                w.writerows(summary["rows"])

            # Combined Val + Test summary if Val summary exists
            val_sum_path = sum_dir / f"val_comparison{tag}.json"
            if val_sum_path.is_file():
                vs = json.loads(val_sum_path.read_text(encoding="utf-8"))
                combined_rows = [*vs["rows"], *summary["rows"]]
                comb_json.write_text(
                    json.dumps(
                        {
                            "generated_at": _now_iso(),
                            "frozen_yaml_path": str(FROZEN_YAML),
                            "frozen_sha256": sha_val,
                            "out_subdir": safe_subdir,
                            "val_a0_check": vs["a0_reproduction_check"],
                            "test_a0_check": summary["a0_reproduction_check"],
                            "historical_b5_a0_check": summary.get("historical_b5_a0_check"),
                            "metric_tier": "proxy_diagnostic",
                            "rows": combined_rows,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                with comb_csv.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(combined_rows[0].keys()))
                    w.writeheader()
                    w.writerows(combined_rows)

            print(f"[stage1:run-test] A0 check: {summary['a0_reproduction_check']}")
            print(f"[stage1:run-test] Hist B5 check: {summary.get('historical_b5_a0_check')}")
            print(f"[stage1:run-test] Completed at {_now_iso()}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Step 4: Blind Review Pool Coverage Audit & Optional Supplement
# ---------------------------------------------------------------------------
def _make_blurred_crop_pair(
    frame_bgr: np.ndarray,
    all_bboxes: list[tuple[float, float, float, float]],
    target_bbox: tuple[float, float, float, float],
    ctx_size: tuple[int, int] = (256, 256),
    tight_size: tuple[int, int] = (140, 256),
) -> Image.Image:
    h_img, w_img = frame_bgr.shape[:2]
    blurred = blur_pedestrian_heads(frame_bgr, all_bboxes, head_ratio=0.25, kernel_size=25)
    x1, y1, x2, y2 = [float(v) for v in target_bbox]
    bw, bh = max(8.0, x2 - x1), max(12.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    tx1 = max(0, int(round(x1 - 0.12 * bw)))
    ty1 = max(0, int(round(y1 - 0.08 * bh)))
    tx2 = min(w_img, int(round(x2 + 0.12 * bw)))
    ty2 = min(h_img, int(round(y2 + 0.08 * bh)))

    side = max(bw * 2.4, bh * 1.45, 160.0)
    cx1 = max(0, int(round(cx - side / 2.0)))
    cy1 = max(0, int(round(cy - side / 2.0)))
    cx2 = min(w_img, int(round(cx + side / 2.0)))
    cy2 = min(h_img, int(round(cy + side / 2.0)))

    annotated = blurred.copy()
    cv2.rectangle(annotated, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (46, 204, 113), 3)

    def _fit(crop_bgr: np.ndarray, size_wh: tuple[int, int]) -> Image.Image:
        tw, th = size_wh
        if crop_bgr.size == 0:
            return Image.new("RGB", (tw, th), (30, 34, 42))
        im = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        im.thumbnail((tw, th), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (tw, th), (24, 28, 36))
        canvas.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
        return canvas

    out = Image.new("RGB", (ctx_size[0] + 6 + tight_size[0], ctx_size[1]), (18, 22, 28))
    out.paste(_fit(annotated[cy1:cy2, cx1:cx2], ctx_size), (0, 0))
    out.paste(_fit(blurred[ty1:ty2, tx1:tx2], tight_size), (ctx_size[0] + 6, 0))
    return out


def _load_existing_supplement_mapping(sup_dir: Path) -> tuple[dict[tuple[str, str], str], int]:
    """Read-only loader for existing supplement case IDs so repeated runs preserve SUP_XXX stability."""
    existing_map_path = sup_dir / "PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW" / "supplement_key_mapping.json"
    pair_to_id: dict[tuple[str, str], str] = {}
    max_num = 0
    if not existing_map_path.is_file():
        return pair_to_id, max_num
    rows = json.loads(existing_map_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Existing supplement mapping must be a list: {existing_map_path}")
    for entry in rows:
        cid = str(entry["case_id"]).strip()
        pair = _norm_pair(str(entry["cam23_key"]), str(entry["cam24_key"]))
        pair_to_id[pair] = cid
        m = re.fullmatch(r"SUP_(\d+)", cid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return pair_to_id, max_num


def step_check_blind_gap(out_subdir: str | None = None) -> None:
    safe_subdir = _validate_out_subdir(out_subdir)
    frozen_payload, sha_val = load_verified_frozen_params()
    methods_list = _extract_frozen_methods(frozen_payload)
    sup_dir = STAGE1_DIR / "blind_review_supplement"
    tag = f"_{safe_subdir}" if safe_subdir else ""
    audit_path = sup_dir / f"coverage_audit{tag}.json"
    log_path = LOGS_DIR / f"check_blind_gap{tag}.log"
    test_root = _safe_child_dir(STAGE1_DIR / "runs" / "test", safe_subdir)

    conflicts = [p for p in (audit_path, log_path) if p.exists()]
    if conflicts:
        raise FileExistsError(
            "Refusing to overwrite existing blind-gap audit artifacts (pass a new --out-subdir): "
            + ", ".join(str(p) for p in conflicts)
        )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sup_dir.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log_fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, log_fh)
        sys.stderr = _TeeStream(old_err, log_fh)
        try:
            print(f"[stage1:check-blind-gap] Started at {_now_iso()} | out_subdir={safe_subdir!r}")
            print(f"[stage1:check-blind-gap] Frozen YAML verified OK: {FROZEN_YAML} (sha256={sha_val})")
            stage0_rows = json.loads(STAGE0_BLIND_MAP.read_text(encoding="utf-8"))
            covered_pairs = {_norm_pair(str(r["cam23_key"]), str(r["cam24_key"])) for r in stage0_rows}
            existing_sup_pair_to_id, max_sup_num = _load_existing_supplement_mapping(sup_dir)

            union_edges: set[tuple[str, str]] = set()
            missing_by_method: dict[str, list[str]] = {}
            uncovered_all_by_method: dict[str, list[str]] = {}
            for m_name, _ in methods_list:
                gid = json.loads((test_root / m_name / "phase2_association" / "global_identities.json").read_text(encoding="utf-8"))
                edges = {_norm_pair(str(l["src_key"]), str(l["dst_key"])) for l in gid["links"]}
                union_edges |= edges
                missing_by_method[m_name] = [f"{a}<->{b}" for a, b in sorted(edges - covered_pairs)]
                uncovered_all_by_method[m_name] = [
                    f"{a}<->{b}" for a, b in sorted(edges - covered_pairs - set(existing_sup_pair_to_id.keys()))
                ]

            missing_union = sorted(union_edges - covered_pairs)
            reused_existing_sup = {
                f"{a}<->{b}": existing_sup_pair_to_id[(a, b)]
                for (a, b) in missing_union
                if (a, b) in existing_sup_pair_to_id
            }
            brand_new_missing = sorted(p for p in missing_union if p not in existing_sup_pair_to_id)

            audit = {
                "generated_at": _now_iso(),
                "out_subdir": safe_subdir,
                "frozen_yaml_path": str(FROZEN_YAML),
                "frozen_sha256": sha_val,
                "stage0_pool_path": str(STAGE0_BLIND_MAP),
                "stage0_pool_size": len(covered_pairs),
                "existing_supplement_pool_size": len(existing_sup_pair_to_id),
                "union_test_predicted_edges_count": len(union_edges),
                "union_test_predicted_edges": [f"{a}<->{b}" for a, b in sorted(union_edges)],
                "covered_count": len(union_edges) - len(missing_union),
                "missing_count": len(missing_union),
                "missing_edges": [f"{a}<->{b}" for a, b in missing_union],
                "covered_by_existing_supplement_count": len(reused_existing_sup),
                "reused_existing_supplement_case_ids": reused_existing_sup,
                "brand_new_missing_count": len(brand_new_missing),
                "brand_new_missing_edges": [f"{a}<->{b}" for a, b in brand_new_missing],
                "missing_by_method": missing_by_method,
                "uncovered_by_stage0_plus_existing_sup_by_method": uncovered_all_by_method,
            }
            audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

            if not missing_union:
                print(
                    f"[stage1:check-blind-gap] All {len(union_edges)} union predicted Test edges are covered by "
                    f"Stage 0 48-case blind review pool (missing_count=0). Zero supplement created."
                )
                return

            if not brand_new_missing:
                print(
                    f"[stage1:check-blind-gap] All {len(missing_union)} missing-vs-Stage0 edges are already covered by "
                    f"existing supplemental review cases (IDs preserved verbatim: {sorted(reused_existing_sup.values())}); "
                    f"brand_new_missing_count=0. Round-1 supplement files left untouched."
                )
                return

            # Build isolated supplemental head-blurred blind review package ONLY for brand-new missing pairs
            if safe_subdir is None:
                root_protected = [
                    sup_dir / "supplement_review_sheet.csv",
                    sup_dir / "PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW" / "supplement_key_mapping.json",
                ]
                existing_root = [p for p in root_protected if p.exists()]
                if existing_root:
                    raise FileExistsError(
                        "Refusing to overwrite existing supplement review files without --out-subdir: "
                        + ", ".join(str(p) for p in existing_root)
                    )
                target_sup_dir = sup_dir
            else:
                target_sup_dir = _safe_child_dir(sup_dir, safe_subdir)
                if target_sup_dir.exists():
                    raise FileExistsError(f"Refusing to overwrite existing supplemental subdir: {target_sup_dir}")
                target_sup_dir.mkdir(parents=True, exist_ok=False)

            rng = random.Random(20261228)
            shuffled_missing = list(brand_new_missing)
            rng.shuffle(shuffled_missing)

            stitched, _, mem_map, _ = _load_test_stitched_tracklets(assoc_cfg=frozen_payload["association"])
            trk_map = {t.tracklet_key: t for t in stitched}
            all_boxes: dict[str, dict[int, list[tuple[float, float, float, float]]]] = {
                "cam_23": defaultdict(list),
                "cam_24": defaultdict(list),
            }
            for cam in ("cam_23", "cam_24"):
                td = json.loads((HIST_B5_DIR / "phase1_tracking" / f"tracks_{cam}.json").read_text(encoding="utf-8"))
                for trk in td["tracklets"]:
                    for o in trk["observations"]:
                        sf = int(o.get("source_frame", -1))
                        if sf >= 0:
                            all_boxes[cam][sf].append(tuple(float(x) for x in o["bbox_xyxy"]))

            panels_dir = target_sup_dir / "panels"
            priv_dir = target_sup_dir / "PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW"
            panels_dir.mkdir(parents=True, exist_ok=True)
            priv_dir.mkdir(parents=True, exist_ok=True)

            sheet_rows = []
            mapping_rows = []
            sup_ids = []
            font = ImageFont.load_default()
            start_idx = max_sup_num + 1
            for offset, (k23, k24) in enumerate(shuffled_missing):
                sid = f"SUP_{start_idx + offset:03d}"
                sup_ids.append(sid)
                t23, t24 = trk_map[k23], trk_map[k24]
                o23 = sorted(t23.observations, key=lambda o: o.timestamp_sec)
                o24 = sorted(t24.observations, key=lambda o: o.timestamp_sec)
                ts24 = np.array([o.timestamp_sec for o in o24], dtype=np.float64)
                pairs = []
                for oa in o23:
                    pos = int(np.searchsorted(ts24, oa.timestamp_sec))
                    best_j, best_dt = None, float("inf")
                    for cj in (pos - 1, pos):
                        if 0 <= cj < len(o24):
                            dt = abs(oa.timestamp_sec - float(ts24[cj]))
                            if dt < best_dt:
                                best_dt, best_j = dt, cj
                    if best_j is not None and best_dt <= 0.15:
                        pairs.append((oa, o24[best_j]))
                sync_ok = bool(pairs)
                if sync_ok:
                    pick = sorted(set(np.linspace(0, len(pairs) - 1, num=min(4, len(pairs)), dtype=int).tolist()))
                    sampled = [pairs[i] for i in pick]
                else:
                    n_s = min(4, len(o23), len(o24))
                    i23 = np.linspace(0, len(o23) - 1, num=n_s, dtype=int)
                    i24 = np.linspace(0, len(o24) - 1, num=n_s, dtype=int)
                    sampled = [(o23[int(a)], o24[int(b)]) for a, b in zip(i23, i24)]

                view_w, row_h, pad, gap_mid, header_h = 402, 290, 18, 30, 46
                canvas = Image.new("RGB", (pad * 2 + view_w * 2 + gap_mid, header_h + max(1, len(sampled)) * row_h + pad), (15, 19, 26))
                draw = ImageDraw.Draw(canvas)
                note = "Synchronized frames (<=0.15s)" if sync_ok else "No synchronized frame within 0.15s"
                draw.text((pad, 15), f"Case {sid}  |  View A (left) vs View B (right)  |  {note}", fill=(241, 245, 249), font=font)
                for r_i, (oa, ob) in enumerate(sampled):
                    im_a = cv2.imread(str(IMG_DIR / "cam_23" / f"image_{int(oa.source_frame)}.jpg"))
                    im_b = cv2.imread(str(IMG_DIR / "cam_24" / f"image_{int(ob.source_frame)}.jpg"))
                    if im_a is None or im_b is None:
                        continue
                    ta_img = _make_blurred_crop_pair(im_a, all_boxes["cam_23"].get(int(oa.source_frame), [oa.bbox_xyxy]), oa.bbox_xyxy)
                    tb_img = _make_blurred_crop_pair(im_b, all_boxes["cam_24"].get(int(ob.source_frame), [ob.bbox_xyxy]), ob.bbox_xyxy)
                    y0 = header_h + r_i * row_h
                    draw.text((pad, y0 + 6), f"Pair {r_i+1}/{len(sampled)}   View A  tA={oa.timestamp_sec:.2f}s", fill=(186, 230, 253), font=font)
                    draw.text((pad + view_w + gap_mid, y0 + 6), f"View B  tB={ob.timestamp_sec:.2f}s", fill=(186, 230, 253), font=font)
                    canvas.paste(ta_img, (pad, y0 + 24))
                    canvas.paste(tb_img, (pad + view_w + gap_mid, y0 + 24))
                canvas.save(panels_dir / f"{sid}.png")

                sheet_rows.append({"case_id": sid, "judgment": "", "confidence": "", "notes": ""})
                mapping_rows.append(
                    {
                        "case_id": sid,
                        "cam23_key": k23,
                        "cam24_key": k24,
                        "cam23_members": mem_map.get(k23, [k23]),
                        "cam24_members": mem_map.get(k24, [k24]),
                        "sync_available": sync_ok,
                    }
                )

            with (target_sup_dir / "supplement_review_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["case_id", "judgment", "confidence", "notes"])
                w.writeheader()
                w.writerows(sheet_rows)
            (target_sup_dir / "README_REVIEWER.md").write_text(
                "# 补充盲审说明（本地离线）\n\n仅包含先前未覆盖的补充案例（`SUP_XXX`）。标注方法与主盲审表相同：`same_person` / `diff_person` / `uncertain`。\n请勿打开 `PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW/`。\n",
                encoding="utf-8",
            )
            (priv_dir / "supplement_key_mapping.json").write_text(json.dumps(mapping_rows, indent=2, ensure_ascii=False), encoding="utf-8")
            with (priv_dir / "supplement_key_mapping.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["case_id", "cam23_key", "cam24_key", "cam23_members", "cam24_members", "sync_available"])
                w.writeheader()
                for mr in mapping_rows:
                    flat = dict(mr)
                    flat["cam23_members"] = ";".join(mr["cam23_members"])
                    flat["cam24_members"] = ";".join(mr["cam24_members"])
                    w.writerow(flat)

            # Minimal offline HTML viewer for supplement
            viewer_html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><title>Supplement Blind Review (Offline)</title></head>
<body style="background:#0f131a;color:#e5e7eb;font-family:system-ui,sans-serif;padding:16px;">
<div><strong id="t"></strong> <button onclick="i=Math.max(0,i-1);r()">Prev</button> <button onclick="i=Math.min(C.length-1,i+1);r()">Next</button></div>
<img id="im" style="max-width:100%;margin-top:12px;">
<script>const C={json.dumps(sup_ids)};let i=0;function r(){{document.getElementById('t').textContent=C[i]+` (${{i+1}}/${{C.length}})`;document.getElementById('im').src='panels/'+C[i]+'.png';}}r();</script>
</body></html>"""
            (target_sup_dir / "supplement_viewer.html").write_text(viewer_html, encoding="utf-8")

            # Spoiler leak check
            forbidden = ["cam_23", "cam_24", "cos_sim", "d_slp", "d_ray", "proxy_TP", "proxy_FP", "gt23", "gt24", "stratum"]
            leaks = []
            for fn in ("supplement_review_sheet.csv", "README_REVIEWER.md", "supplement_viewer.html"):
                txt = (target_sup_dir / fn).read_text(encoding="utf-8")
                for tok in forbidden:
                    if tok in txt:
                        leaks.append((fn, tok))
            assert not leaks, f"Spoiler leak in supplement: {leaks}"
            print(f"[stage1:check-blind-gap] Built {len(sup_ids)} new supplemental blind review cases in {target_sup_dir}; spoiler_leaks=0")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Plaza Stage 1 runner (A0-A3 & sub-ablations)")
    parser.add_argument(
        "--step",
        choices=["calibrate-val", "run-val", "run-test", "check-blind-gap", "all"],
        required=True,
    )
    parser.add_argument("--out-subdir", default=None, help="Optional subdirectory tag to prevent overwriting prior runs")
    args = parser.parse_args()
    _validate_out_subdir(args.out_subdir)

    if args.step in ("calibrate-val", "all"):
        step_calibrate_val()
    if args.step in ("run-val", "all"):
        step_run_val(out_subdir=args.out_subdir)
    if args.step in ("run-test", "all"):
        step_run_test(out_subdir=args.out_subdir)
    if args.step in ("check-blind-gap", "all"):
        step_check_blind_gap(out_subdir=args.out_subdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
