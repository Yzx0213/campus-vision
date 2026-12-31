"""3D camera calibration validation, world<->image projection, and SCOUT geometry audit."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

VALID_DIST_LENGTHS = {4, 5, 8, 12, 14}
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-9)


@dataclass
class CameraCalibration:
    """Validated pinhole + OpenCV rational distortion camera model (``X_c = R X_w + T``)."""

    camera_id: str
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray
    dist: np.ndarray
    view_id: str | None = None
    camera_center: np.ndarray = field(init=False)
    rvec: np.ndarray = field(init=False)
    ortho_error: float = field(init=False)
    det_r: float = field(init=False)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.R = np.asarray(self.R, dtype=np.float64)
        self.T = np.asarray(self.T, dtype=np.float64)
        self.dist = np.asarray(self.dist, dtype=np.float64).ravel()

        if self.K.shape != (3, 3) or not np.isfinite(self.K).all():
            raise ValueError(f"[{self.camera_id}] Invalid intrinsic matrix K shape/values: {self.K.shape}")
        if self.K[0, 0] <= 0.0 or self.K[1, 1] <= 0.0:
            raise ValueError(
                f"[{self.camera_id}] Focal lengths must be positive: fx={self.K[0, 0]}, fy={self.K[1, 1]}"
            )

        if self.R.shape != (3, 3) or not np.isfinite(self.R).all():
            raise ValueError(f"[{self.camera_id}] Invalid rotation matrix R shape/values: {self.R.shape}")
        self.ortho_error = float(np.max(np.abs(self.R @ self.R.T - np.eye(3))))
        self.det_r = float(np.linalg.det(self.R))
        if self.ortho_error >= 1e-4:
            raise ValueError(
                f"[{self.camera_id}] Rotation matrix R is not orthogonal (||R@R.T - I||_inf = {self.ortho_error:.3e})"
            )
        if abs(self.det_r - 1.0) >= 1e-4:
            raise ValueError(
                f"[{self.camera_id}] Rotation matrix R determinant != +1 (det(R) = {self.det_r:.6f})"
            )

        if self.T.size != 3 or not np.isfinite(self.T).all():
            raise ValueError(f"[{self.camera_id}] Invalid translation vector T shape/values: {self.T.shape}")
        self.T = self.T.reshape(3, 1)

        if self.dist.ndim != 1 or len(self.dist) not in VALID_DIST_LENGTHS or not np.isfinite(self.dist).all():
            raise ValueError(
                f"[{self.camera_id}] Distortion vector must be finite with length in {sorted(VALID_DIST_LENGTHS)}; "
                f"got len={len(self.dist)}"
            )

        self.camera_center = (-self.R.T @ self.T).reshape(3)
        rvec, _ = cv2.Rodrigues(self.R)
        self.rvec = rvec.reshape(3, 1)

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "view_id": self.view_id,
            "camera_center": [round(float(x), 4) for x in self.camera_center],
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist_len": int(len(self.dist)),
            "ortho_error": self.ortho_error,
            "det_r": self.det_r,
        }


def load_calibration(path: str | Path, camera_id: str | None = None) -> CameraCalibration:
    """Load and validate a JSON or YAML camera calibration file (case-insensitive keys)."""
    cal_path = Path(path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {cal_path}")

    text = cal_path.read_text(encoding="utf-8")
    if cal_path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Calibration file must contain a mapping: {cal_path}")

    lowered = {str(k).lower(): v for k, v in raw.items()}
    K_raw = lowered.get("k")
    R_raw = lowered.get("r")
    T_raw = lowered.get("t") if "t" in lowered else lowered.get("tvec")
    dist_raw = lowered.get("dist")
    view_id = lowered.get("view_id")

    if K_raw is None or R_raw is None or T_raw is None or dist_raw is None:
        missing = [
            name
            for name, val in [("K", K_raw), ("R", R_raw), ("T", T_raw), ("dist", dist_raw)]
            if val is None
        ]
        raise ValueError(f"Calibration file {cal_path} missing required keys: {missing}")

    return CameraCalibration(
        camera_id=camera_id or cal_path.stem,
        K=np.asarray(K_raw, dtype=np.float64),
        R=np.asarray(R_raw, dtype=np.float64),
        T=np.asarray(T_raw, dtype=np.float64),
        dist=np.asarray(dist_raw, dtype=np.float64),
        view_id=str(view_id) if view_id is not None else None,
    )


def project_world_to_image(
    pts_world_nx3: np.ndarray,
    calib: CameraCalibration,
    img_wh: tuple[int, int] = (1920, 1080),
    max_norm_radius: float = 2.5,
    margin_px: float = 0.0,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points ``(N, 3)`` to pixel coords ``(N, 2)`` with FOV/distortion guards."""
    pts = np.asarray(pts_world_nx3, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected pts_world_nx3 shape (N, 3), got {pts.shape}")

    X_c = (calib.R @ pts.T + calib.T).T
    finite_mask = np.isfinite(X_c).all(axis=1)
    in_front = finite_mask & (X_c[:, 2] > 0.1)

    pre_valid = np.zeros(pts.shape[0], dtype=bool)
    if np.any(in_front):
        xn = X_c[in_front, 0] / X_c[in_front, 2]
        yn = X_c[in_front, 1] / X_c[in_front, 2]
        r = np.hypot(xn, yn)
        pre_valid[in_front] = r <= float(max_norm_radius)

    uv = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)

    if np.any(pre_valid):
        dist_coeffs = calib.dist if use_distortion else None
        proj, _ = cv2.projectPoints(
            pts[pre_valid].reshape(-1, 1, 3),
            calib.rvec,
            calib.T,
            calib.K,
            dist_coeffs,
        )
        proj_xy = proj.reshape(-1, 2)
        W, H = float(img_wh[0]), float(img_wh[1])
        m = float(margin_px)
        in_bounds = (
            np.isfinite(proj_xy).all(axis=1)
            & (proj_xy[:, 0] >= -m)
            & (proj_xy[:, 0] < W + m)
            & (proj_xy[:, 1] >= -m)
            & (proj_xy[:, 1] < H + m)
        )
        uv[pre_valid] = proj_xy
        valid[pre_valid] = in_bounds

    return uv, valid


def backproject_pixel_to_ground(
    pts_uv_nx2: np.ndarray,
    calib: CameraCalibration,
    z_plane: float | np.ndarray = 0.0,
    max_range_m: float = 500.0,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject pixel coordinates ``(N, 2)`` onto horizontal plane(s) ``Z = z_plane``."""
    pts = np.asarray(pts_uv_nx2, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected pts_uv_nx2 shape (N, 2), got {pts.shape}")

    z_arr = np.broadcast_to(np.asarray(z_plane, dtype=np.float64), (pts.shape[0],)).copy()
    finite_mask = np.isfinite(pts).all(axis=1) & np.isfinite(z_arr)

    world = np.full((pts.shape[0], 3), np.nan, dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)

    if np.any(finite_mask):
        dist_coeffs = calib.dist if use_distortion else None
        undist = cv2.undistortPoints(
            pts[finite_mask].reshape(-1, 1, 2),
            calib.K,
            dist_coeffs,
            None,
            None,
            None,
            UNDISTORT_CRITERIA,
        ).reshape(-1, 2)
        rays_cam = np.column_stack([undist[:, 0], undist[:, 1], np.ones(len(undist), dtype=np.float64)])
        d_w = (calib.R.T @ rays_cam.T).T
        dz = d_w[:, 2]
        non_parallel = np.abs(dz) > 1e-5

        lam = np.full(len(undist), np.nan, dtype=np.float64)
        z_sub = z_arr[finite_mask]
        lam[non_parallel] = (z_sub[non_parallel] - calib.camera_center[2]) / dz[non_parallel]
        forward = non_parallel & np.isfinite(lam) & (lam > 0.0)

        cand_w = np.full((len(undist), 3), np.nan, dtype=np.float64)
        cand_w[forward] = calib.camera_center[None, :] + lam[forward, None] * d_w[forward]
        dist_cam = np.full(len(undist), np.inf, dtype=np.float64)
        dist_cam[forward] = np.linalg.norm(cand_w[forward] - calib.camera_center[None, :], axis=1)
        ok = forward & np.isfinite(cand_w).all(axis=1) & (dist_cam <= float(max_range_m))

        world[finite_mask] = cand_w
        valid[finite_mask] = ok

    return world, valid


@dataclass
class SlantedPlane:
    """3D ground plane ``normal^T X + d = 0`` with unit normal (never assumes ``Z = 0``)."""

    normal: np.ndarray
    d: float
    a: float | None = None
    b: float | None = None
    c: float | None = None
    slope_deg: float | None = None

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=np.float64).reshape(-1)
        if n.shape != (3,) or not np.isfinite(n).all():
            raise ValueError(f"SlantedPlane normal must be finite 3-vector, got {n}")
        norm = float(np.linalg.norm(n))
        if norm < 1e-9:
            raise ValueError("SlantedPlane normal cannot be degenerate zero vector")
        d_val = float(self.d)
        if not math.isfinite(d_val):
            raise ValueError(f"SlantedPlane offset d must be finite, got {d_val}")
        self.normal = (n / norm).astype(np.float64)
        self.d = d_val / norm
        if self.slope_deg is None:
            cos_tilt = min(1.0, max(-1.0, abs(float(self.normal[2]))))
            self.slope_deg = round(math.degrees(math.acos(cos_tilt)), 4)

    @classmethod
    def from_abc(cls, a: float, b: float, c: float) -> "SlantedPlane":
        """Build plane ``Z = a*X + b*Y + c`` -> ``a*X + b*Y - Z + c = 0``."""
        a_f, b_f, c_f = float(a), float(b), float(c)
        if not (math.isfinite(a_f) and math.isfinite(b_f) and math.isfinite(c_f)):
            raise ValueError(f"Non-finite plane coefficients: a={a}, b={b}, c={c}")
        raw_n = np.array([a_f, b_f, -1.0], dtype=np.float64)
        norm = float(np.linalg.norm(raw_n))
        return cls(
            normal=raw_n / norm,
            d=c_f / norm,
            a=a_f,
            b=b_f,
            c=c_f,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SlantedPlane":
        """Parse from ``val_geometry_params.json`` or direct ``{normal, d}`` / ``{a, b, c}`` dict."""
        src = payload.get("slanted_plane_val", payload)
        if not isinstance(src, dict):
            raise ValueError("Invalid slanted plane payload; expected dict")
        if "normal" in src and "d" in src:
            a_val = float(src["a_exact"]) if "a_exact" in src else (float(src["a"]) if src.get("a") is not None else None)
            b_val = float(src["b_exact"]) if "b_exact" in src else (float(src["b"]) if src.get("b") is not None else None)
            c_val = float(src["c_exact"]) if "c_exact" in src else (float(src["c"]) if src.get("c") is not None else None)
            return cls(
                normal=np.asarray(src["normal"], dtype=np.float64),
                d=float(src["d"]),
                a=a_val,
                b=b_val,
                c=c_val,
                slope_deg=float(src["slope_deg"]) if src.get("slope_deg") is not None else None,
            )
        if all(k in src for k in ("a_exact", "b_exact", "c_exact")):
            return cls.from_abc(float(src["a_exact"]), float(src["b_exact"]), float(src["c_exact"]))
        if all(k in src for k in ("a", "b", "c")):
            return cls.from_abc(float(src["a"]), float(src["b"]), float(src["c"]))
        raise ValueError(f"SlantedPlane dict missing (normal, d) or (a, b, c): keys={list(src.keys())}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "normal": [float(x) for x in self.normal],
            "d": float(self.d),
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "slope_deg": self.slope_deg,
        }


def undistort_pixel_rays_world(
    pts_uv_nx2: np.ndarray,
    calib: CameraCalibration,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unit_rays_world (N, 3), valid (N,))`` using explicit ``UNDISTORT_CRITERIA``."""
    pts = np.asarray(pts_uv_nx2, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected pts_uv_nx2 shape (N, 2), got {pts.shape}")

    rays_out = np.full((pts.shape[0], 3), np.nan, dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)
    finite_mask = np.isfinite(pts).all(axis=1)
    if not np.any(finite_mask):
        return rays_out, valid

    dist_coeffs = calib.dist if use_distortion else None
    undist = cv2.undistortPoints(
        pts[finite_mask].reshape(-1, 1, 2),
        calib.K,
        dist_coeffs,
        None,
        None,
        None,
        UNDISTORT_CRITERIA,
    ).reshape(-1, 2)
    rays_cam = np.column_stack([undist[:, 0], undist[:, 1], np.ones(len(undist), dtype=np.float64)])
    d_w = (calib.R.T @ rays_cam.T).T
    norms = np.linalg.norm(d_w, axis=1)
    good = np.isfinite(d_w).all(axis=1) & np.isfinite(norms) & (norms > 1e-12)
    unit_w = np.full_like(d_w, np.nan)
    unit_w[good] = d_w[good] / norms[good, None]
    rays_out[finite_mask] = unit_w
    valid[finite_mask] = good
    return rays_out, valid


def backproject_pixel_to_plane(
    pts_uv_nx2: np.ndarray,
    calib: CameraCalibration,
    plane: SlantedPlane,
    max_range_m: float = 500.0,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect undistorted rays with ``plane`` (``n^T X + d = 0``). Never falls back to ``Z=0``."""
    pts = np.asarray(pts_uv_nx2, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected pts_uv_nx2 shape (N, 2), got {pts.shape}")

    world = np.full((pts.shape[0], 3), np.nan, dtype=np.float64)
    valid = np.zeros(pts.shape[0], dtype=bool)

    unit_w, ray_ok = undistort_pixel_rays_world(pts, calib, use_distortion=use_distortion)
    if not np.any(ray_ok):
        return world, valid

    d_sub = unit_w[ray_ok]
    denom = d_sub @ plane.normal
    numer = -(float(np.dot(plane.normal, calib.camera_center)) + float(plane.d))
    non_par = np.abs(denom) > 1e-6

    lam = np.full(len(d_sub), np.nan, dtype=np.float64)
    lam[non_par] = numer / denom[non_par]
    fwd = non_par & np.isfinite(lam) & (lam > 0.0) & (lam <= float(max_range_m))

    cand = np.full((len(d_sub), 3), np.nan, dtype=np.float64)
    cand[fwd] = calib.camera_center[None, :] + lam[fwd, None] * d_sub[fwd]
    ok = fwd & np.isfinite(cand).all(axis=1)

    world[ray_ok] = cand
    valid[ray_ok] = ok
    return world, valid


def compute_foot_vertical_jacobian(
    pts_uv_nx2: np.ndarray,
    calib: CameraCalibration,
    plane: SlantedPlane,
    dv_px: float = 1.0,
    max_range_m: float = 500.0,
    use_distortion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference vertical pixel sensitivity ``||dp_plane/dv||_xy`` (m/px)."""
    pts = np.asarray(pts_uv_nx2, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=bool)
    dv = float(dv_px)
    if dv <= 0.0 or not math.isfinite(dv):
        raise ValueError(f"dv_px must be positive finite, got {dv_px}")

    pts_plus = pts.copy()
    pts_plus[:, 1] += dv
    p0, ok0 = backproject_pixel_to_plane(pts, calib, plane, max_range_m=max_range_m, use_distortion=use_distortion)
    p1, ok1 = backproject_pixel_to_plane(pts_plus, calib, plane, max_range_m=max_range_m, use_distortion=use_distortion)
    both = ok0 & ok1
    jv = np.full((pts.shape[0],), np.nan, dtype=np.float64)
    if np.any(both):
        jv[both] = np.linalg.norm(p1[both, :2] - p0[both, :2], axis=1) / dv
    return jv, both & np.isfinite(jv)


def skew_ray_closest_distance(
    c1: np.ndarray,
    u1: np.ndarray,
    c2: np.ndarray,
    u2: np.ndarray,
    min_sin_angle: float = 1e-3,
    max_range_m: float = 500.0,
) -> tuple[float, bool, float, float]:
    """Closest distance between 3D rays ``c1 + s*u1`` and ``c2 + t*u2``.

    Rejects parallel/near-parallel rays (``||u1 x u2|| < min_sin_angle``),
    behind-camera intersections (``s <= 0`` or ``t <= 0``), non-finite inputs,
    and intersections beyond ``max_range_m``.
    """
    c1_a = np.asarray(c1, dtype=np.float64).reshape(3)
    c2_a = np.asarray(c2, dtype=np.float64).reshape(3)
    d1_a = np.asarray(u1, dtype=np.float64).reshape(3)
    d2_a = np.asarray(u2, dtype=np.float64).reshape(3)
    if not (
        np.isfinite(c1_a).all()
        and np.isfinite(c2_a).all()
        and np.isfinite(d1_a).all()
        and np.isfinite(d2_a).all()
    ):
        return float("nan"), False, float("nan"), float("nan")
    n1 = float(np.linalg.norm(d1_a))
    n2 = float(np.linalg.norm(d2_a))
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan"), False, float("nan"), float("nan")
    d1 = d1_a / n1
    d2 = d2_a / n2
    sin_ang = float(np.linalg.norm(np.cross(d1, d2)))
    if sin_ang < float(min_sin_angle):
        return float("inf"), False, float("nan"), float("nan")

    w0 = c1_a - c2_a
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < float(min_sin_angle) ** 2:
        return float("inf"), False, float("nan"), float("nan")
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    if not (math.isfinite(s) and math.isfinite(t)):
        return float("nan"), False, float("nan"), float("nan")
    if s <= 0.0 or t <= 0.0 or s > float(max_range_m) or t > float(max_range_m):
        return float("nan"), False, float(s), float(t)
    dist = float(np.linalg.norm((c1_a + s * d1) - (c2_a + t * d2)))
    if not math.isfinite(dist):
        return float("nan"), False, float(s), float(t)
    return dist, True, float(s), float(t)


def _err_summary(errs: np.ndarray) -> dict[str, Any]:
    if errs.size == 0:
        return {"count": 0, "median": None, "mean": None, "p90": None, "max": None}
    return {
        "count": int(errs.size),
        "median": round(float(np.median(errs)), 3),
        "mean": round(float(np.mean(errs)), 3),
        "p90": round(float(np.percentile(errs, 90)), 3),
        "max": round(float(np.max(errs)), 3),
    }


def evaluate_scout_geometry(
    scout_root: str | Path,
    cameras: tuple[str, ...] = ("cam_12", "cam_15", "cam_19", "cam_23", "cam_24"),
    max_samples: int | None = 5000,
    img_wh: tuple[int, int] = (1920, 1080),
) -> dict[str, Any]:
    """Audit SCOUT 3D->2D reprojection and 2D->3D ground-plane backprojection accuracy."""
    root = Path(scout_root)
    cal_dir = root / "calibrations"
    mot_dir = root / "annotations" / "mot_format" / "sequence_2"
    W, H = img_wh

    per_cam: dict[str, Any] = {}
    for cam in cameras:
        cal_path = cal_dir / f"{cam}.json"
        mot_path = mot_dir / f"{cam}.txt"
        if not cal_path.is_file() or not mot_path.is_file():
            per_cam[cam] = {"error": f"Missing calibration or MOT GT ({cal_path}, {mot_path})"}
            continue

        calib = load_calibration(cal_path, camera_id=cam)
        rows = np.loadtxt(mot_path, delimiter=",", dtype=np.float64)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        total_rows = int(rows.shape[0])
        if max_samples is not None and max_samples > 0 and rows.shape[0] > max_samples:
            idxs = np.linspace(0, rows.shape[0] - 1, num=max_samples, dtype=int)
            rows = rows[idxs]

        # MOT format: frame, pid, x, y, w, h, -1, x_w, y_w, z_w
        foot_uv = np.column_stack([rows[:, 2] + rows[:, 4] / 2.0, rows[:, 3] + rows[:, 5]])
        world_xyz = rows[:, 7:10]
        gt_in_frame = (
            (foot_uv[:, 0] >= 0.0)
            & (foot_uv[:, 0] < float(W))
            & (foot_uv[:, 1] >= 0.0)
            & (foot_uv[:, 1] < float(H))
        )

        # 3D -> 2D with 14-param rational distortion
        uv_dist, valid_dist = project_world_to_image(
            world_xyz, calib, img_wh=img_wh, max_norm_radius=2.5, margin_px=0.0, use_distortion=True
        )
        # 3D -> 2D without distortion (pinhole baseline)
        uv_nodist, valid_nodist = project_world_to_image(
            world_xyz, calib, img_wh=img_wh, max_norm_radius=2.5, margin_px=0.0, use_distortion=False
        )
        # Raw unguarded OpenCV projection for failure-mode comparison
        uv_raw, _ = cv2.projectPoints(
            world_xyz.reshape(-1, 1, 3), calib.rvec, calib.T, calib.K, calib.dist
        )
        uv_raw = uv_raw.reshape(-1, 2)

        err_raw = np.linalg.norm(uv_raw - foot_uv, axis=1)
        fov_dist_mask = valid_dist & gt_in_frame
        fov_nodist_mask = valid_nodist & gt_in_frame
        out_fov_mask = ~fov_dist_mask

        err_fov_dist = np.linalg.norm(uv_dist[fov_dist_mask] - foot_uv[fov_dist_mask], axis=1)
        err_fov_nodist = np.linalg.norm(uv_nodist[fov_nodist_mask] - foot_uv[fov_nodist_mask], axis=1)
        err_out_fov = err_raw[out_fov_mask]

        # 2D -> 3D backprojection (Z=0.0 vs Z=world_z) on in-frame GT foot points
        bp_z0, valid_z0 = backproject_pixel_to_ground(
            foot_uv, calib, z_plane=0.0, max_range_m=500.0, use_distortion=True
        )
        bp_zw, valid_zw = backproject_pixel_to_ground(
            foot_uv, calib, z_plane=world_xyz[:, 2], max_range_m=500.0, use_distortion=True
        )

        mask_z0 = valid_z0 & gt_in_frame
        mask_zw = valid_zw & gt_in_frame
        err_bp_z0_3d = np.linalg.norm(bp_z0[mask_z0] - world_xyz[mask_z0], axis=1)
        err_bp_z0_xy = np.linalg.norm(bp_z0[mask_z0, :2] - world_xyz[mask_z0, :2], axis=1)
        err_bp_zw_3d = np.linalg.norm(bp_zw[mask_zw] - world_xyz[mask_zw], axis=1)
        err_bp_zw_xy = np.linalg.norm(bp_zw[mask_zw, :2] - world_xyz[mask_zw, :2], axis=1)

        z_vals = world_xyz[:, 2]
        per_cam[cam] = {
            "calibration": calib.to_dict(),
            "total_mot_rows": total_rows,
            "sampled_rows": int(rows.shape[0]),
            "gt_in_frame_count": int(gt_in_frame.sum()),
            "world_z_stats": {
                "min_m": round(float(z_vals.min()), 4),
                "median_m": round(float(np.median(z_vals)), 4),
                "mean_m": round(float(z_vals.mean()), 4),
                "max_m": round(float(z_vals.max()), 4),
            },
            "reproj_3d_to_2d": {
                "with_dist_valid_fov_px": _err_summary(err_fov_dist),
                "no_dist_valid_fov_px": _err_summary(err_fov_nodist),
                "unguarded_all_samples_px": _err_summary(err_raw),
                "out_of_fov_or_rejected_px": _err_summary(err_out_fov),
                "valid_fov_count": int(fov_dist_mask.sum()),
                "rejected_or_out_of_fov_count": int(out_fov_mask.sum()),
            },
            "backproj_2d_to_3d": {
                "z_zero_3d_m": _err_summary(err_bp_z0_3d),
                "z_zero_xy_m": _err_summary(err_bp_z0_xy),
                "z_world_3d_m": _err_summary(err_bp_zw_3d),
                "z_world_xy_m": _err_summary(err_bp_zw_xy),
                "z_zero_invalid_in_frame": int((gt_in_frame & ~valid_z0).sum()),
                "z_world_invalid_in_frame": int((gt_in_frame & ~valid_zw).sum()),
            },
        }

    # Recommend whether scout/meshes/ is needed based on Z=0 vs Z=world_z error
    z0_medians = [
        v["backproj_2d_to_3d"]["z_zero_xy_m"]["median"]
        for v in per_cam.values()
        if isinstance(v, dict) and "backproj_2d_to_3d" in v and v["backproj_2d_to_3d"]["z_zero_xy_m"]["median"] is not None
    ]
    zw_medians = [
        v["backproj_2d_to_3d"]["z_world_xy_m"]["median"]
        for v in per_cam.values()
        if isinstance(v, dict) and "backproj_2d_to_3d" in v and v["backproj_2d_to_3d"]["z_world_xy_m"]["median"] is not None
    ]
    return {
        "scout_root": str(root),
        "img_wh": list(img_wh),
        "cameras": per_cam,
        "summary": {
            "median_xy_err_z0_across_cams_m": round(float(np.median(z0_medians)), 3) if z0_medians else None,
            "median_xy_err_zworld_across_cams_m": round(float(np.median(zw_medians)), 3) if zw_medians else None,
        },
    }
