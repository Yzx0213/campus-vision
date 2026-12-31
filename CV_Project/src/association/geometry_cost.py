"""3D geometry cost evaluator for overlapping cross-camera tracklet association (A0-A3)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.data_manager.schemas import CameraStreamSpec, Tracklet
from src.geometry.calibration import (
    CameraCalibration,
    SlantedPlane,
    backproject_pixel_to_plane,
    compute_foot_vertical_jacobian,
    load_calibration,
    skew_ray_closest_distance,
    undistort_pixel_rays_world,
)
from src.utils.paths import resolve_path_token

VALID_GEOMETRY_MODES: frozenset[str] = frozenset(
    {
        "none",          # A0: bypass (no geometry)
        "hard_gate",     # A1: loose persistent-contradiction hard gate (nearest_ts)
        "soft_fixed",    # A2: A1 gate + fixed-scale dual-mode soft cost (nearest_ts)
        "soft_interp",   # A3_interp: A1 gate + fixed-scale soft cost + bounded linear interp
        "soft_dynamic",  # A3_dyn: A1 gate + dynamic uncertainty & reliability weighting (nearest_ts)
        "soft_full",     # A3: A1 gate + bounded linear interp + dynamic uncertainty & reliability
    }
)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        return float(np.median(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else float("nan")
    v = v[mask]
    w = w[mask]
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / float(np.sum(w_s))
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


@dataclass
class GeometryCostConfig:
    """Configuration for overlapping-camera 3D geometry gating and soft fusion."""

    mode: str = "none"
    sync_max_dt_sec: float = 0.15
    dup_ts_eps_sec: float = 1e-4
    max_interp_span_sec: float = 0.35
    max_interp_foot_speed_px_per_sec: float = 600.0
    min_support_frames: int = 3
    full_support_frames: int = 8
    beta_slp: float = 0.5
    lambda_g: float = 0.35
    sigma_slp_fixed: float = 1.0579
    sigma_ray_fixed: float = 0.3421
    tau_slp_hard: float = 3.1737
    tau_ray_hard: float = 1.0263
    hard_contradiction_frac: float = 0.75
    single_modality_hard_scale: float = 1.25
    trunc_relax_factor: float = 1.5
    trunc_ratio_relax_thresh: float = 0.5
    far_jv_thresh_m_per_px: float = 0.04
    sigma_px_v: float = 5.95
    sigma_trunc_m: float = 0.28
    sigma_floor_m: float = 0.15
    v_ped_mps: float = 1.4
    min_r_unc: float = 0.35
    img_wh: tuple[int, int] = (1920, 1080)
    border_trunc_pad_px: float = 5.0
    max_range_m: float = 500.0
    min_ray_sin_angle: float = 1e-3
    use_distortion: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_GEOMETRY_MODES:
            raise ValueError(
                f"Invalid geometry mode '{self.mode}'; expected one of {sorted(VALID_GEOMETRY_MODES)}"
            )
        if not (0.0 <= float(self.beta_slp) <= 1.0):
            raise ValueError(f"beta_slp must be in [0, 1], got {self.beta_slp}")
        if int(self.min_support_frames) < 1:
            raise ValueError(f"min_support_frames must be >= 1, got {self.min_support_frames}")

    @property
    def alignment_mode(self) -> str:
        if self.mode in ("soft_interp", "soft_full"):
            return "linear_interp"
        return "nearest_ts"

    @property
    def uncertainty_mode(self) -> str:
        if self.mode in ("soft_dynamic", "soft_full"):
            return "dynamic"
        return "fixed"

    @property
    def soft_enabled(self) -> bool:
        return self.mode in ("soft_fixed", "soft_interp", "soft_dynamic", "soft_full")

    @property
    def hard_gate_enabled(self) -> bool:
        return self.mode != "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "alignment_mode": self.alignment_mode,
            "uncertainty_mode": self.uncertainty_mode,
            "sync_max_dt_sec": float(self.sync_max_dt_sec),
            "dup_ts_eps_sec": float(self.dup_ts_eps_sec),
            "max_interp_span_sec": float(self.max_interp_span_sec),
            "max_interp_foot_speed_px_per_sec": float(self.max_interp_foot_speed_px_per_sec),
            "min_support_frames": int(self.min_support_frames),
            "full_support_frames": int(self.full_support_frames),
            "beta_slp": float(self.beta_slp),
            "lambda_g": float(self.lambda_g),
            "sigma_slp_fixed": float(self.sigma_slp_fixed),
            "sigma_ray_fixed": float(self.sigma_ray_fixed),
            "tau_slp_hard": float(self.tau_slp_hard),
            "tau_ray_hard": float(self.tau_ray_hard),
            "hard_contradiction_frac": float(self.hard_contradiction_frac),
            "single_modality_hard_scale": float(self.single_modality_hard_scale),
            "trunc_relax_factor": float(self.trunc_relax_factor),
            "trunc_ratio_relax_thresh": float(self.trunc_ratio_relax_thresh),
            "far_jv_thresh_m_per_px": float(self.far_jv_thresh_m_per_px),
            "sigma_px_v": float(self.sigma_px_v),
            "sigma_trunc_m": float(self.sigma_trunc_m),
            "sigma_floor_m": float(self.sigma_floor_m),
            "v_ped_mps": float(self.v_ped_mps),
            "min_r_unc": float(self.min_r_unc),
            "img_wh": [int(self.img_wh[0]), int(self.img_wh[1])],
            "border_trunc_pad_px": float(self.border_trunc_pad_px),
            "max_range_m": float(self.max_range_m),
            "min_ray_sin_angle": float(self.min_ray_sin_angle),
            "use_distortion": bool(self.use_distortion),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GeometryCostConfig":
        allowed = {
            "mode", "sync_max_dt_sec", "dup_ts_eps_sec", "max_interp_span_sec",
            "max_interp_foot_speed_px_per_sec", "min_support_frames", "full_support_frames",
            "beta_slp", "lambda_g", "sigma_slp_fixed", "sigma_ray_fixed",
            "tau_slp_hard", "tau_ray_hard", "hard_contradiction_frac",
            "single_modality_hard_scale", "trunc_relax_factor", "trunc_ratio_relax_thresh",
            "far_jv_thresh_m_per_px", "sigma_px_v", "sigma_trunc_m", "sigma_floor_m",
            "v_ped_mps", "min_r_unc", "img_wh", "border_trunc_pad_px", "max_range_m",
            "min_ray_sin_angle", "use_distortion",
        }
        kwargs: dict[str, Any] = {}
        for k, v in raw.items():
            if k in allowed:
                if k == "img_wh":
                    kwargs[k] = (int(v[0]), int(v[1]))
                else:
                    kwargs[k] = v
        return cls(**kwargs)


@dataclass
class PairGeometryEvaluation:
    """Detailed, auditable geometry evaluation for one candidate cross-camera tracklet pair."""

    mode: str
    alignment_mode: str
    uncertainty_mode: str
    status: str
    hard_reject: bool = False
    reject_reason: str | None = None
    fallback_to_a0: bool = False
    geo_cost: float = 0.0
    s_geo: float | None = None
    s_slp: float | None = None
    s_ray: float | None = None
    eff_beta_slp: float | None = None
    w_rel: float = 0.0
    r_supp: float | None = None
    r_unc: float | None = None
    r_trunc: float | None = None
    n_aligned: int = 0
    n_slp: int = 0
    n_ray: int = 0
    n_anchors_slp_a: int = 0
    n_anchors_slp_b: int = 0
    n_eff_slp: int = 0
    n_anchors_ray_a: int = 0
    n_anchors_ray_b: int = 0
    n_eff_ray: int = 0
    dup_ts_collapsed_a: int = 0
    dup_ts_collapsed_b: int = 0
    invalid_obs_dropped_a: int = 0
    invalid_obs_dropped_b: int = 0
    reused_targets_dropped: int = 0
    interp_skipped_extrap: int = 0
    interp_skipped_large_span: int = 0
    interp_skipped_fast_jump: int = 0
    d_slp_med_m: float | None = None
    d_ray_med_m: float | None = None
    slp_contradiction_frac: float | None = None
    ray_contradiction_frac: float | None = None
    eff_tau_slp_m: float | None = None
    eff_tau_ray_m: float | None = None
    relax_factor: float = 1.0
    trunc_ratio: float | None = None
    jv_max_med_m_per_px: float | None = None
    sigma_slp_med_m: float | None = None
    sigma_ray_med_m: float | None = None
    dt_eff_med_sec: float | None = None
    z_slp_weighted_med: float | None = None
    z_ray_weighted_med: float | None = None

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None, n: int = 5) -> float | None:
            return round(float(val), n) if val is not None and math.isfinite(float(val)) else None

        return {
            "geo_mode": self.mode,
            "geo_alignment_mode": self.alignment_mode,
            "geo_uncertainty_mode": self.uncertainty_mode,
            "geo_status": self.status,
            "geo_hard_reject": bool(self.hard_reject),
            "geo_reject_reason": self.reject_reason,
            "geo_fallback_to_a0": bool(self.fallback_to_a0),
            "geo_cost": round(float(self.geo_cost), 6),
            "s_geo": _r(self.s_geo, 5),
            "s_slp": _r(self.s_slp, 5),
            "s_ray": _r(self.s_ray, 5),
            "eff_beta_slp": _r(self.eff_beta_slp, 3),
            "w_rel": round(float(self.w_rel), 5),
            "r_supp": _r(self.r_supp, 4),
            "r_unc": _r(self.r_unc, 4),
            "r_trunc": _r(self.r_trunc, 4),
            "n_aligned": int(self.n_aligned),
            "n_slp": int(self.n_slp),
            "n_ray": int(self.n_ray),
            "n_anchors_slp_a": int(self.n_anchors_slp_a),
            "n_anchors_slp_b": int(self.n_anchors_slp_b),
            "n_eff_slp": int(self.n_eff_slp),
            "n_anchors_ray_a": int(self.n_anchors_ray_a),
            "n_anchors_ray_b": int(self.n_anchors_ray_b),
            "n_eff_ray": int(self.n_eff_ray),
            "dup_ts_collapsed_a": int(self.dup_ts_collapsed_a),
            "dup_ts_collapsed_b": int(self.dup_ts_collapsed_b),
            "invalid_obs_dropped_a": int(self.invalid_obs_dropped_a),
            "invalid_obs_dropped_b": int(self.invalid_obs_dropped_b),
            "reused_targets_dropped": int(self.reused_targets_dropped),
            "interp_skipped_extrap": int(self.interp_skipped_extrap),
            "interp_skipped_large_span": int(self.interp_skipped_large_span),
            "interp_skipped_fast_jump": int(self.interp_skipped_fast_jump),
            "d_slp_med_m": _r(self.d_slp_med_m, 4),
            "d_ray_med_m": _r(self.d_ray_med_m, 4),
            "slp_contradiction_frac": _r(self.slp_contradiction_frac, 4),
            "ray_contradiction_frac": _r(self.ray_contradiction_frac, 4),
            "eff_tau_slp_m": _r(self.eff_tau_slp_m, 4),
            "eff_tau_ray_m": _r(self.eff_tau_ray_m, 4),
            "relax_factor": round(float(self.relax_factor), 3),
            "trunc_ratio": _r(self.trunc_ratio, 4),
            "jv_max_med_m_per_px": _r(self.jv_max_med_m_per_px, 5),
            "sigma_slp_med_m": _r(self.sigma_slp_med_m, 4),
            "sigma_ray_med_m": _r(self.sigma_ray_med_m, 4),
            "dt_eff_med_sec": _r(self.dt_eff_med_sec, 4),
            "z_slp_weighted_med": _r(self.z_slp_weighted_med, 4),
            "z_ray_weighted_med": _r(self.z_ray_weighted_med, 4),
        }


@dataclass
class _CleanObs:
    ts: float
    bbox: tuple[float, float, float, float]
    conf: float
    is_trunc: bool

    @property
    def foot(self) -> tuple[float, float]:
        return (0.5 * (self.bbox[0] + self.bbox[2]), self.bbox[3])


@dataclass
class _AlignedSample:
    ts_ref: float
    uv_a: tuple[float, float]
    uv_b: tuple[float, float]
    trunc_a: bool
    trunc_b: bool
    dt_eff: float
    anchor_idx_a: tuple[int, ...] = ()
    anchor_idx_b: tuple[int, ...] = ()


class GeometryCostEvaluator:
    """Computes hard-gating and soft 3D geometry costs for overlapping calibrated camera pairs."""

    def __init__(
        self,
        calibrations: dict[str, CameraCalibration],
        plane: SlantedPlane,
        config: GeometryCostConfig,
    ) -> None:
        self.calibrations = dict(calibrations)
        self.plane = plane
        self.config = config

    @classmethod
    def from_config(
        cls,
        geom_cfg: dict[str, Any],
        specs: list[CameraStreamSpec] | None = None,
        project_root: Path | None = None,
    ) -> "GeometryCostEvaluator":
        cfg_obj = GeometryCostConfig.from_dict(geom_cfg.get("params", geom_cfg))
        plane_dict: dict[str, Any] | None = None
        if isinstance(geom_cfg.get("plane"), dict):
            plane_dict = geom_cfg["plane"]
        elif geom_cfg.get("plane_params_json"):
            p_path = resolve_path_token(geom_cfg["plane_params_json"], project_root=project_root)
            plane_dict = json.loads(p_path.read_text(encoding="utf-8"))
        if plane_dict is None:
            raise ValueError("geometry config requires 'plane' dict or 'plane_params_json' path")
        plane = SlantedPlane.from_dict(plane_dict)

        allowed_cams = {str(c) for c in geom_cfg["cameras"]} if geom_cfg.get("cameras") else None
        calibs: dict[str, CameraCalibration] = {}
        cal_paths = geom_cfg.get("calibration_paths")
        if isinstance(cal_paths, dict):
            for cid, p_tok in cal_paths.items():
                if allowed_cams is not None and str(cid) not in allowed_cams:
                    continue
                cal_p = resolve_path_token(p_tok, project_root=project_root)
                calibs[str(cid)] = load_calibration(cal_p, camera_id=str(cid))
        elif specs is not None:
            for spec in specs:
                if allowed_cams is not None and spec.camera_id not in allowed_cams:
                    continue
                if spec.calibration_yaml:
                    cal_p = resolve_path_token(spec.calibration_yaml, project_root=project_root)
                    calibs[spec.camera_id] = load_calibration(cal_p, camera_id=spec.camera_id)

        if len(calibs) < 2:
            raise ValueError(f"GeometryCostEvaluator requires >=2 calibrated cameras, got {list(calibs.keys())}")
        return cls(calibrations=calibs, plane=plane, config=cfg_obj)

    def _is_truncated(self, bbox: tuple[float, float, float, float]) -> bool:
        w_img, h_img = self.config.img_wh
        pad = float(self.config.border_trunc_pad_px)
        x1, _, x2, y2 = bbox
        return bool(y2 >= float(h_img) - pad or x1 <= pad or x2 >= float(w_img) - pad)

    def _clean_and_dedup_obs(self, trk: Tracklet) -> tuple[list[_CleanObs], int, int]:
        valid: list[_CleanObs] = []
        invalid_dropped = 0
        for o in trk.observations:
            if not bool(getattr(o, "timestamp_valid", True)):
                invalid_dropped += 1
                continue
            ts = float(o.timestamp_sec)
            b = tuple(float(x) for x in o.bbox_xyxy)
            conf = float(o.conf)
            if (
                not math.isfinite(ts)
                or len(b) != 4
                or not all(math.isfinite(v) for v in b)
                or b[2] <= b[0]
                or b[3] <= b[1]
            ):
                invalid_dropped += 1
                continue
            valid.append(_CleanObs(ts=ts, bbox=(b[0], b[1], b[2], b[3]), conf=conf if math.isfinite(conf) else 0.0, is_trunc=self._is_truncated((b[0], b[1], b[2], b[3]))))

        valid.sort(key=lambda x: (x.ts, -x.conf))
        eps = float(self.config.dup_ts_eps_sec)
        dedup: list[_CleanObs] = []
        dup_collapsed = 0
        for item in valid:
            if dedup and abs(item.ts - dedup[-1].ts) <= eps:
                dup_collapsed += 1
                if item.conf > dedup[-1].conf:
                    dedup[-1] = item
                continue
            dedup.append(item)
        return dedup, invalid_dropped, dup_collapsed

    def _align_nearest_unique(
        self,
        obs_a: list[_CleanObs],
        obs_b: list[_CleanObs],
    ) -> tuple[list[_AlignedSample], int]:
        if not obs_a or not obs_b:
            return [], 0
        ts_b = np.array([o.ts for o in obs_b], dtype=np.float64)
        max_dt = float(self.config.sync_max_dt_sec)

        # Pick best candidate per B index so repeated/stalled target timestamps never inflate support
        best_for_b: dict[int, tuple[float, int]] = {}
        reused_dropped = 0
        for ia, oa in enumerate(obs_a):
            pos = int(np.searchsorted(ts_b, oa.ts))
            best_j, best_dt = None, float("inf")
            for cj in (pos - 1, pos):
                if 0 <= cj < len(obs_b):
                    dt = abs(oa.ts - float(ts_b[cj]))
                    if dt < best_dt:
                        best_dt = dt
                        best_j = cj
            if best_j is None or best_dt > max_dt:
                continue
            prev = best_for_b.get(best_j)
            if prev is None:
                best_for_b[best_j] = (best_dt, ia)
            else:
                reused_dropped += 1
                if best_dt < prev[0] - 1e-12:
                    best_for_b[best_j] = (best_dt, ia)

        samples: list[_AlignedSample] = []
        for jb, (dt, ia) in sorted(best_for_b.items(), key=lambda kv: obs_a[kv[1][1]].ts):
            oa = obs_a[ia]
            ob = obs_b[jb]
            samples.append(
                _AlignedSample(
                    ts_ref=oa.ts,
                    uv_a=oa.foot,
                    uv_b=ob.foot,
                    trunc_a=oa.is_trunc,
                    trunc_b=ob.is_trunc,
                    dt_eff=float(dt),
                    anchor_idx_a=(ia,),
                    anchor_idx_b=(jb,),
                )
            )
        return samples, reused_dropped

    def _align_linear_interp(
        self,
        obs_a: list[_CleanObs],
        obs_b: list[_CleanObs],
    ) -> tuple[list[_AlignedSample], int, int, int]:
        if not obs_a or not obs_b:
            return [], 0, 0, 0
        ts_b = np.array([o.ts for o in obs_b], dtype=np.float64)
        b_min, b_max = float(ts_b[0]), float(ts_b[-1])
        eps = float(self.config.dup_ts_eps_sec)
        max_span = float(self.config.max_interp_span_sec)
        max_speed = float(self.config.max_interp_foot_speed_px_per_sec)

        samples: list[_AlignedSample] = []
        skip_extrap = 0
        skip_span = 0
        skip_speed = 0

        for ia, oa in enumerate(obs_a):
            tq = oa.ts
            if tq < b_min - eps or tq > b_max + eps:
                skip_extrap += 1
                continue
            pos = int(np.searchsorted(ts_b, tq))
            # Exact coincidence check against neighbors
            if pos < len(obs_b) and abs(float(ts_b[pos]) - tq) <= eps:
                ob = obs_b[pos]
                samples.append(
                    _AlignedSample(
                        ts_ref=tq,
                        uv_a=oa.foot,
                        uv_b=ob.foot,
                        trunc_a=oa.is_trunc,
                        trunc_b=ob.is_trunc,
                        dt_eff=0.0,
                        anchor_idx_a=(ia,),
                        anchor_idx_b=(pos,),
                    )
                )
                continue
            if pos > 0 and abs(float(ts_b[pos - 1]) - tq) <= eps:
                ob = obs_b[pos - 1]
                samples.append(
                    _AlignedSample(
                        ts_ref=tq,
                        uv_a=oa.foot,
                        uv_b=ob.foot,
                        trunc_a=oa.is_trunc,
                        trunc_b=ob.is_trunc,
                        dt_eff=0.0,
                        anchor_idx_a=(ia,),
                        anchor_idx_b=(pos - 1,),
                    )
                )
                continue
            if pos <= 0 or pos >= len(obs_b):
                skip_extrap += 1
                continue
            ol = obs_b[pos - 1]
            or_ = obs_b[pos]
            span = float(or_.ts - ol.ts)
            if span <= eps or span > max_span:
                skip_span += 1
                continue
            ul, vl = ol.foot
            ur, vr = or_.foot
            foot_speed = math.hypot(ur - ul, vr - vl) / span
            if foot_speed > max_speed:
                skip_speed += 1
                continue
            alpha = (tq - ol.ts) / span
            interp_uv = (ul + alpha * (ur - ul), vl + alpha * (vr - vl))
            dt_eff = float(min(tq - ol.ts, or_.ts - tq))
            samples.append(
                _AlignedSample(
                    ts_ref=tq,
                    uv_a=oa.foot,
                    uv_b=interp_uv,
                    trunc_a=oa.is_trunc,
                    trunc_b=bool(ol.is_trunc or or_.is_trunc),
                    dt_eff=dt_eff,
                    anchor_idx_a=(ia,),
                    anchor_idx_b=(pos - 1, pos),
                )
            )
        return samples, skip_extrap, skip_span, skip_speed

    def evaluate_pair(
        self,
        t_u: Tracklet,
        t_v: Tracklet,
        overlap: bool,
    ) -> PairGeometryEvaluation:
        cfg = self.config
        if cfg.mode == "none":
            return PairGeometryEvaluation(
                mode=cfg.mode,
                alignment_mode=cfg.alignment_mode,
                uncertainty_mode=cfg.uncertainty_mode,
                status="disabled_a0",
                fallback_to_a0=False,
                geo_cost=0.0,
            )

        if (
            not overlap
            or t_u.camera_id not in self.calibrations
            or t_v.camera_id not in self.calibrations
        ):
            return PairGeometryEvaluation(
                mode=cfg.mode,
                alignment_mode=cfg.alignment_mode,
                uncertainty_mode=cfg.uncertainty_mode,
                status="non_overlap_passthrough",
                fallback_to_a0=False,
                geo_cost=0.0,
            )

        # Canonical ordering guarantees symmetry evaluate_pair(u, v) == evaluate_pair(v, u)
        if t_u.camera_id <= t_v.camera_id:
            ta, tb = t_u, t_v
        else:
            ta, tb = t_v, t_u
        ca = self.calibrations[ta.camera_id]
        cb = self.calibrations[tb.camera_id]

        obs_a, inv_a, dup_a = self._clean_and_dedup_obs(ta)
        obs_b, inv_b, dup_b = self._clean_and_dedup_obs(tb)

        reused_dropped = 0
        skip_extrap = 0
        skip_span = 0
        skip_speed = 0
        if cfg.alignment_mode == "linear_interp":
            samples, skip_extrap, skip_span, skip_speed = self._align_linear_interp(obs_a, obs_b)
        else:
            samples, reused_dropped = self._align_nearest_unique(obs_a, obs_b)

        common_kwargs: dict[str, Any] = {
            "mode": cfg.mode,
            "alignment_mode": cfg.alignment_mode,
            "uncertainty_mode": cfg.uncertainty_mode,
            "dup_ts_collapsed_a": dup_a,
            "dup_ts_collapsed_b": dup_b,
            "invalid_obs_dropped_a": inv_a,
            "invalid_obs_dropped_b": inv_b,
            "reused_targets_dropped": reused_dropped,
            "interp_skipped_extrap": skip_extrap,
            "interp_skipped_large_span": skip_span,
            "interp_skipped_fast_jump": skip_speed,
            "n_aligned": len(samples),
        }

        if not samples:
            return PairGeometryEvaluation(
                **common_kwargs,
                status="fallback_no_sync",
                fallback_to_a0=True,
                geo_cost=0.0,
            )

        uv_a = np.asarray([s.uv_a for s in samples], dtype=np.float64)
        uv_b = np.asarray([s.uv_b for s in samples], dtype=np.float64)
        trunc_a = np.asarray([1.0 if s.trunc_a else 0.0 for s in samples], dtype=np.float64)
        trunc_b = np.asarray([1.0 if s.trunc_b else 0.0 for s in samples], dtype=np.float64)
        any_trunc = (trunc_a + trunc_b) > 0.0
        dt_eff = np.asarray([s.dt_eff for s in samples], dtype=np.float64)

        # Slanted-plane distances & vertical foot Jacobians
        pa, ok_pa = backproject_pixel_to_plane(
            uv_a, ca, self.plane, max_range_m=cfg.max_range_m, use_distortion=cfg.use_distortion
        )
        pb, ok_pb = backproject_pixel_to_plane(
            uv_b, cb, self.plane, max_range_m=cfg.max_range_m, use_distortion=cfg.use_distortion
        )
        slp_mask = ok_pa & ok_pb
        d_slp = np.linalg.norm(pa[slp_mask, :2] - pb[slp_mask, :2], axis=1)

        jv_a, ok_ja = compute_foot_vertical_jacobian(
            uv_a, ca, self.plane, dv_px=1.0, max_range_m=cfg.max_range_m, use_distortion=cfg.use_distortion
        )
        jv_b, ok_jb = compute_foot_vertical_jacobian(
            uv_b, cb, self.plane, dv_px=1.0, max_range_m=cfg.max_range_m, use_distortion=cfg.use_distortion
        )
        jv_ok = ok_ja & ok_jb
        jv_max_arr = np.maximum(jv_a[jv_ok], jv_b[jv_ok]) if np.any(jv_ok) else np.empty((0,), dtype=np.float64)
        jv_max_med = float(np.median(jv_max_arr)) if jv_max_arr.size else None

        # Skew-ray distances (ground-plane-free)
        ua, ok_ua = undistort_pixel_rays_world(uv_a, ca, use_distortion=cfg.use_distortion)
        ub, ok_ub = undistort_pixel_rays_world(uv_b, cb, use_distortion=cfg.use_distortion)
        ray_vals: list[float] = []
        ray_mask = np.zeros(len(samples), dtype=bool)
        for k in range(len(samples)):
            if not (ok_ua[k] and ok_ub[k]):
                continue
            dr, r_ok, _, _ = skew_ray_closest_distance(
                ca.camera_center,
                ua[k],
                cb.camera_center,
                ub[k],
                min_sin_angle=cfg.min_ray_sin_angle,
                max_range_m=cfg.max_range_m,
            )
            if r_ok:
                ray_mask[k] = True
                ray_vals.append(dr)
        d_ray = np.asarray(ray_vals, dtype=np.float64)

        n_slp = int(slp_mask.sum())
        n_ray = int(ray_mask.sum())
        anchors_slp_a = {i for k in np.flatnonzero(slp_mask) for i in samples[int(k)].anchor_idx_a}
        anchors_slp_b = {j for k in np.flatnonzero(slp_mask) for j in samples[int(k)].anchor_idx_b}
        n_anchors_slp_a = len(anchors_slp_a)
        n_anchors_slp_b = len(anchors_slp_b)
        n_eff_slp = min(n_slp, n_anchors_slp_a, n_anchors_slp_b)

        anchors_ray_a = {i for k in np.flatnonzero(ray_mask) for i in samples[int(k)].anchor_idx_a}
        anchors_ray_b = {j for k in np.flatnonzero(ray_mask) for j in samples[int(k)].anchor_idx_b}
        n_anchors_ray_a = len(anchors_ray_a)
        n_anchors_ray_b = len(anchors_ray_b)
        n_eff_ray = min(n_ray, n_anchors_ray_a, n_anchors_ray_b)

        trunc_ratio = float(any_trunc.mean())
        dt_eff_med = float(np.median(dt_eff))

        min_sup = int(cfg.min_support_frames)
        slp_valid = (n_anchors_slp_a >= min_sup) and (n_anchors_slp_b >= min_sup) and (n_eff_slp >= min_sup)
        ray_valid = (n_anchors_ray_a >= min_sup) and (n_anchors_ray_b >= min_sup) and (n_eff_ray >= min_sup)

        common_kwargs.update(
            {
                "n_slp": n_slp,
                "n_ray": n_ray,
                "n_anchors_slp_a": n_anchors_slp_a,
                "n_anchors_slp_b": n_anchors_slp_b,
                "n_eff_slp": n_eff_slp,
                "n_anchors_ray_a": n_anchors_ray_a,
                "n_anchors_ray_b": n_anchors_ray_b,
                "n_eff_ray": n_eff_ray,
                "trunc_ratio": trunc_ratio,
                "jv_max_med_m_per_px": jv_max_med,
                "dt_eff_med_sec": dt_eff_med,
                "d_slp_med_m": float(np.median(d_slp)) if n_slp > 0 else None,
                "d_ray_med_m": float(np.median(d_ray)) if n_ray > 0 else None,
            }
        )

        if not slp_valid and not ray_valid:
            reason = "fallback_invalid_geometry" if (n_slp == 0 and n_ray == 0) else "fallback_insufficient_support"
            return PairGeometryEvaluation(
                **common_kwargs,
                status=reason,
                fallback_to_a0=True,
                geo_cost=0.0,
            )

        if slp_valid and ray_valid:
            eff_beta = float(cfg.beta_slp)
            status_base = "ok_dual_mode"
        elif slp_valid:
            eff_beta = 1.0
            status_base = "used_slp_only_ray_degraded"
        else:
            eff_beta = 0.0
            status_base = "used_ray_only_slp_degraded"

        # A1 loose persistent-contradiction hard gate (runs BEFORE Hungarian!)
        far_view = jv_max_med is not None and jv_max_med > float(cfg.far_jv_thresh_m_per_px)
        relax = float(cfg.trunc_relax_factor) if (trunc_ratio > float(cfg.trunc_ratio_relax_thresh) or far_view) else 1.0
        eff_tau_slp = float(cfg.tau_slp_hard) * relax
        eff_tau_ray = float(cfg.tau_ray_hard) * relax

        slp_frac = float(np.mean(d_slp > eff_tau_slp)) if slp_valid else None
        ray_frac = float(np.mean(d_ray > eff_tau_ray)) if ray_valid else None
        req_frac = float(cfg.hard_contradiction_frac)

        hard_reject = False
        reject_reason: str | None = None
        if slp_valid and ray_valid:
            slp_bad = (float(np.median(d_slp)) > eff_tau_slp) and (slp_frac is not None and slp_frac >= req_frac)
            ray_bad = (float(np.median(d_ray)) > eff_tau_ray) and (ray_frac is not None and ray_frac >= req_frac)
            if slp_bad and ray_bad:
                hard_reject = True
                reject_reason = "geometry_hard_reject_dual"
        elif slp_valid:
            s_tau = eff_tau_slp * float(cfg.single_modality_hard_scale)
            s_frac = float(np.mean(d_slp > s_tau))
            slp_frac = s_frac
            eff_tau_slp = s_tau
            if (float(np.median(d_slp)) > s_tau) and (s_frac >= req_frac):
                hard_reject = True
                reject_reason = "geometry_hard_reject_slp_only"
        else:
            r_tau = eff_tau_ray * float(cfg.single_modality_hard_scale)
            r_frac = float(np.mean(d_ray > r_tau))
            ray_frac = r_frac
            eff_tau_ray = r_tau
            if (float(np.median(d_ray)) > r_tau) and (r_frac >= req_frac):
                hard_reject = True
                reject_reason = "geometry_hard_reject_ray_only"

        common_kwargs.update(
            {
                "eff_beta_slp": eff_beta,
                "slp_contradiction_frac": slp_frac,
                "ray_contradiction_frac": ray_frac,
                "eff_tau_slp_m": eff_tau_slp if slp_valid else None,
                "eff_tau_ray_m": eff_tau_ray if ray_valid else None,
                "relax_factor": relax,
            }
        )

        if hard_reject:
            return PairGeometryEvaluation(
                **common_kwargs,
                status=reject_reason or "geometry_hard_reject",
                hard_reject=True,
                reject_reason=reject_reason,
                fallback_to_a0=False,
                geo_cost=0.0,
            )

        if not cfg.soft_enabled:
            return PairGeometryEvaluation(
                **common_kwargs,
                status=f"{status_base}_pass_hard_gate",
                hard_reject=False,
                fallback_to_a0=False,
                geo_cost=0.0,
                w_rel=0.0,
            )

        # Soft cost calculation (fixed vs dynamic uncertainty)
        if cfg.uncertainty_mode == "fixed":
            s_slp = math.exp(-0.5 * (float(np.median(d_slp)) / max(1e-6, float(cfg.sigma_slp_fixed))) ** 2) if slp_valid else None
            s_ray = math.exp(-0.5 * (float(np.median(d_ray)) / max(1e-6, float(cfg.sigma_ray_fixed))) ** 2) if ray_valid else None
            s_geo = (
                eff_beta * (s_slp if s_slp is not None else 0.0)
                + (1.0 - eff_beta) * (s_ray if s_ray is not None else 0.0)
            )
            geo_cost = float(cfg.lambda_g) * (1.0 - s_geo)
            return PairGeometryEvaluation(
                **common_kwargs,
                status=status_base,
                hard_reject=False,
                fallback_to_a0=False,
                geo_cost=geo_cost,
                s_geo=s_geo,
                s_slp=s_slp,
                s_ray=s_ray,
                w_rel=1.0,
                r_supp=1.0,
                r_unc=1.0,
                r_trunc=1.0,
                sigma_slp_med_m=float(cfg.sigma_slp_fixed) if slp_valid else None,
                sigma_ray_med_m=float(cfg.sigma_ray_fixed) if ray_valid else None,
            )

        # Dynamic uncertainty & reliability weighting
        s_slp = None
        z_slp_med = None
        sigma_slp_med = None
        if slp_valid:
            jv_a_s = np.where(ok_ja[slp_mask], jv_a[slp_mask], float(cfg.far_jv_thresh_m_per_px))
            jv_b_s = np.where(ok_jb[slp_mask], jv_b[slp_mask], float(cfg.far_jv_thresh_m_per_px))
            sig_slp = np.sqrt(
                (jv_a_s * float(cfg.sigma_px_v)) ** 2
                + (jv_b_s * float(cfg.sigma_px_v)) ** 2
                + (float(cfg.sigma_trunc_m) ** 2) * (trunc_a[slp_mask] + trunc_b[slp_mask])
                + (float(cfg.v_ped_mps) * dt_eff[slp_mask]) ** 2
                + float(cfg.sigma_floor_m) ** 2
            )
            sig_slp = np.clip(sig_slp, 1e-3, None)
            w_slp = 1.0 / (sig_slp ** 2)
            z_slp_med = _weighted_median(d_slp / sig_slp, w_slp)
            s_slp = math.exp(-0.5 * (z_slp_med ** 2))
            sigma_slp_med = float(np.median(sig_slp))

        s_ray = None
        z_ray_med = None
        sigma_ray_med = None
        if ray_valid:
            sig_ray = np.sqrt(
                float(cfg.sigma_ray_fixed) ** 2
                + ((0.5 * float(cfg.sigma_trunc_m)) ** 2) * (trunc_a[ray_mask] + trunc_b[ray_mask])
                + (float(cfg.v_ped_mps) * dt_eff[ray_mask]) ** 2
            )
            sig_ray = np.clip(sig_ray, 1e-3, None)
            w_ray = 1.0 / (sig_ray ** 2)
            z_ray_med = _weighted_median(d_ray / sig_ray, w_ray)
            s_ray = math.exp(-0.5 * (z_ray_med ** 2))
            sigma_ray_med = float(np.median(sig_ray))

        s_geo = (
            eff_beta * (s_slp if s_slp is not None else 0.0)
            + (1.0 - eff_beta) * (s_ray if s_ray is not None else 0.0)
        )
        n_eff = min(n_eff_slp, n_eff_ray) if (slp_valid and ray_valid) else (n_eff_slp if slp_valid else n_eff_ray)
        r_supp = min(1.0, float(n_eff) / max(1.0, float(cfg.full_support_frames)))
        if slp_valid and sigma_slp_med is not None:
            r_unc = float(np.clip(float(cfg.sigma_slp_fixed) / max(1e-6, sigma_slp_med), float(cfg.min_r_unc), 1.0))
        elif ray_valid and sigma_ray_med is not None:
            r_unc = float(np.clip(float(cfg.sigma_ray_fixed) / max(1e-6, sigma_ray_med), float(cfg.min_r_unc), 1.0))
        else:
            r_unc = float(cfg.min_r_unc)
        r_trunc = max(0.0, 1.0 - 0.5 * trunc_ratio)
        w_rel = r_supp * r_unc * r_trunc
        geo_cost = w_rel * float(cfg.lambda_g) * (1.0 - s_geo)

        return PairGeometryEvaluation(
            **common_kwargs,
            status=status_base,
            hard_reject=False,
            fallback_to_a0=False,
            geo_cost=geo_cost,
            s_geo=s_geo,
            s_slp=s_slp,
            s_ray=s_ray,
            w_rel=w_rel,
            r_supp=r_supp,
            r_unc=r_unc,
            r_trunc=r_trunc,
            sigma_slp_med_m=sigma_slp_med,
            sigma_ray_med_m=sigma_ray_med,
            z_slp_weighted_med=z_slp_med,
            z_ray_weighted_med=z_ray_med,
        )
