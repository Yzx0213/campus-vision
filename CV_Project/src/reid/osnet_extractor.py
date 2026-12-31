"""OSNet tracklet feature extraction, crop quality scoring, pooling, and privacy controls."""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.data_manager.schemas import CameraStreamSpec, Tracklet  # noqa: E402
from src.data_manager.video_loader import FrameSource  # noqa: E402
from src.privacy.anonymizer import blur_pedestrian_heads  # noqa: E402
from src.reid.osnet_arch import load_osnet_feature_extractor  # noqa: E402

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
VALID_POOLING_MODES: frozenset[str] = frozenset({"mean", "confidence_weighted", "quality_weighted"})


def _l2_normalize_np(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < eps or not math.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = arr / safe_norms
    zero_mask = (norms <= eps).reshape(-1)
    if np.any(zero_mask):
        out[zero_mask] = 0.0
    return out.astype(np.float32, copy=False)


def compute_crop_quality(
    crop_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    frame_wh: Sequence[float],
    det_conf: float,
) -> float:
    """Deterministic finite positive crop quality score in ``[1e-4, 1.0]`` per SPEC §4.5."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 1e-4

    q_conf = float(np.clip(float(det_conf) if math.isfinite(float(det_conf)) else 0.05, 0.05, 1.0))

    if crop_bgr.ndim == 3 and crop_bgr.shape[2] >= 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    elif crop_bgr.ndim == 2:
        gray = crop_bgr
    else:
        gray = crop_bgr[..., 0]

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    v_lap = float(lap.var()) if lap.size > 0 else 0.0
    if not math.isfinite(v_lap) or v_lap < 0.0:
        v_lap = 0.0
    q_sharp = v_lap / (v_lap + 120.0)

    x1, y1, x2, y2 = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
    fw = max(1.0, float(frame_wh[0]))
    fh = max(1.0, float(frame_wh[1]))

    ch, cw = crop_bgr.shape[:2]
    w = max(1.0, x2 - x1) if x2 > x1 else max(1.0, float(cw))
    h = max(1.0, y2 - y1) if y2 > y1 else max(1.0, float(ch))

    n_touch = (
        int(x1 <= 2.0)
        + int(y1 <= 2.0)
        + int((fw - x2) <= 2.0)
        + int((fh - y2) <= 2.0)
    )
    q_border = 1.0 if n_touch == 0 else max(0.35, 1.0 - 0.325 * n_touch)

    ar = max(1e-4, h / w)
    q_ar = math.exp(-((math.log(ar) - math.log(2.4)) ** 2) / (2.0 * (0.65 ** 2)))
    q_size = min(1.0, math.sqrt((w * h) / (48.0 * 96.0)))

    q = q_conf * (0.35 + 0.65 * q_sharp) * q_border * q_ar * q_size
    if not math.isfinite(q):
        return 1e-4
    return float(np.clip(q, 1e-4, 1.0))


def pool_tracklet_embeddings(
    feats: np.ndarray,
    qualities: Sequence[float] | np.ndarray | None = None,
    confs: Sequence[float] | np.ndarray | str | None = None,
    mode: str = "quality_weighted",
) -> np.ndarray:
    """L2-normalize rows, pool per ``mode``, and L2-normalize the resulting ``(D,)`` vector.

    Supports both ``(feats, qualities, confs, mode)`` and 3-arg ``(feats, qualities, mode)``.
    """
    if isinstance(confs, str):
        mode = confs
        confs = None

    if mode not in VALID_POOLING_MODES:
        raise ValueError(f"Unsupported pooling mode: {mode}")

    arr = np.asarray(feats, dtype=np.float32)
    if arr.ndim == 1:
        return _l2_normalize_np(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D feature array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((arr.shape[1],), dtype=np.float32)

    normed = _l2_normalize_rows(arr)

    weights_src: Sequence[float] | np.ndarray | None = None
    if mode == "quality_weighted":
        weights_src = qualities if qualities is not None else confs
    elif mode == "confidence_weighted":
        weights_src = confs if confs is not None else qualities

    if mode == "mean" or weights_src is None:
        pooled = normed.mean(axis=0)
    else:
        w = np.asarray(weights_src, dtype=np.float32).reshape(-1)
        w = np.where(np.isfinite(w), np.clip(w, 0.0, None), 0.0)
        if w.shape[0] == normed.shape[0] and float(w.sum()) > 1e-8:
            w = w / float(w.sum())
            pooled = (normed * w[:, None]).sum(axis=0)
        else:
            pooled = normed.mean(axis=0)

    return _l2_normalize_np(pooled)


class OSNetExtractor:
    """Extracts L2-normalized 512-d person appearance embeddings via OSNet."""

    def __init__(
        self,
        weights_path: str | Path,
        arch: str = "osnet_x1_0",
        input_size: tuple[int, int] = (256, 128),
        batch_size: int = 64,
        device: str = "cuda:0",
    ) -> None:
        self.weights_path = resolve_path_token(weights_path, project_root=PROJECT_ROOT)
        self.arch = arch
        self.input_h, self.input_w = int(input_size[0]), int(input_size[1])
        self.batch_size = max(1, int(batch_size))
        self.device = str(device)

        self.model, self.load_report = load_osnet_feature_extractor(
            weights_path=self.weights_path,
            arch=self.arch,
            device=self.device,
        )
        missing = self.load_report["missing_backbone_keys"]
        unexpected = self.load_report["unexpected_backbone_keys"]
        mismatches = self.load_report["shape_mismatches"]
        if missing or unexpected or mismatches:
            raise RuntimeError(
                f"OSNet backbone mismatch: missing={len(missing)}, "
                f"unexpected={len(unexpected)}, shape_mismatches={len(mismatches)}"
            )

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(arr, (2, 0, 1))  # CHW

    def _forward_tensors(self, tensors: list[np.ndarray]) -> np.ndarray:
        feats_list: list[np.ndarray] = []
        for start in range(0, len(tensors), self.batch_size):
            batch_np = np.stack(tensors[start : start + self.batch_size], axis=0)
            batch_t = torch.from_numpy(batch_np).to(self.device, non_blocking=False)
            out = self.model(batch_t)
            out = F.normalize(out, p=2, dim=1)
            feats_list.append(out.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(feats_list, axis=0)

    @torch.no_grad()
    def extract_crops(self, crops_bgr: list[np.ndarray], flip_tta: bool = False) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape ``(N, feature_dim)``."""
        if not crops_bgr:
            return np.empty((0, int(self.model.feature_dim)), dtype=np.float32)

        tensors = [self._preprocess_crop(c) for c in crops_bgr]
        orig_feats = self._forward_tensors(tensors)
        if not flip_tta:
            return orig_feats

        flip_tensors = [self._preprocess_crop(cv2.flip(c, 1)) for c in crops_bgr]
        flip_feats = self._forward_tensors(flip_tensors)
        return _l2_normalize_rows(orig_feats + flip_feats)


def _sample_observation_indices(num_obs: int, max_samples: int) -> list[int]:
    if num_obs <= max_samples:
        return list(range(num_obs))
    idxs = np.linspace(0, num_obs - 1, num=max_samples)
    return sorted({int(round(i)) for i in idxs})


def extract_tracklet_features(
    spec: CameraStreamSpec,
    tracklets: list[Tracklet],
    extractor: OSNetExtractor,
    crops_out_dir: str | Path | None = None,
    max_crops_per_tracklet: int = 16,
    min_box_w: int = 16,
    min_box_h: int = 32,
    pooling: str = "quality_weighted",
    flip_tta: bool = False,
    blur_head: bool = False,
    blur_kernel_size: int = 25,
    retain_raw_crops: bool = False,
    use_real_timestamps: bool = True,
) -> dict[str, np.ndarray]:
    """Single sequential pass extracting tracklet embeddings with optional raw-crop retention."""
    if pooling not in VALID_POOLING_MODES:
        raise ValueError(f"Unsupported pooling mode: {pooling}")

    crops_dir: Path | None = None
    if retain_raw_crops:
        if crops_out_dir is None:
            raise ValueError("crops_out_dir must be provided when retain_raw_crops=True")
        crops_dir = resolve_path_token(crops_out_dir, project_root=PROJECT_ROOT)
        crops_dir.mkdir(parents=True, exist_ok=True)

    for trk in tracklets:
        trk.best_crop_path = None

    if not tracklets:
        return {}

    # Build schedule: frame_idx -> list of (tracklet_idx, obs)
    schedule: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    for t_idx, trk in enumerate(tracklets):
        sample_idxs = _sample_observation_indices(len(trk.observations), max_crops_per_tracklet)
        for oi in sample_idxs:
            obs = trk.observations[oi]
            schedule[obs.frame_idx].append((t_idx, obs))

    needed_frames = set(schedule.keys())
    max_needed = max(needed_frames) if needed_frames else 0

    crops_by_trk: dict[int, list[np.ndarray]] = defaultdict(list)
    qualities_by_trk: dict[int, list[float]] = defaultdict(list)
    confs_by_trk: dict[int, list[float]] = defaultdict(list)
    best_crop_by_trk: dict[int, tuple[float, np.ndarray]] = {}

    with FrameSource.from_spec(spec, use_real_timestamps=use_real_timestamps) as src:
        limit = min(spec.max_frames, max_needed + 1) if spec.max_frames is not None else max_needed + 1
        for frame_idx, _, frame in src.iter_frames(max_frames=limit):
            if frame_idx not in needed_frames:
                continue
            fh, fw = frame.shape[:2]
            for t_idx, obs in schedule[frame_idx]:
                x1, y1, x2, y2 = obs.bbox_xyxy
                bx1 = max(0, min(fw - 1, int(round(x1))))
                by1 = max(0, min(fh - 1, int(round(y1))))
                bx2 = max(bx1 + 1, min(fw, int(round(x2))))
                by2 = max(by1 + 1, min(fh, int(round(y2))))
                bw = bx2 - bx1
                bh = by2 - by1
                if bw < min_box_w or bh < min_box_h:
                    continue
                crop = frame[by1:by2, bx1:bx2].copy()
                if crop.size == 0:
                    continue

                quality = compute_crop_quality(
                    crop_bgr=crop,
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    frame_wh=(fw, fh),
                    det_conf=float(obs.conf),
                )
                crops_by_trk[t_idx].append(crop)
                qualities_by_trk[t_idx].append(quality)
                confs_by_trk[t_idx].append(float(obs.conf))
                if retain_raw_crops and (t_idx not in best_crop_by_trk or quality > best_crop_by_trk[t_idx][0]):
                    best_crop_by_trk[t_idx] = (quality, crop)

    embeddings_map: dict[str, np.ndarray] = {}
    all_crops: list[np.ndarray] = []
    slices: list[tuple[int, int, int]] = []
    cursor = 0
    for t_idx in sorted(crops_by_trk):
        c_list = crops_by_trk[t_idx]
        if not c_list:
            continue
        all_crops.extend(c_list)
        slices.append((t_idx, cursor, cursor + len(c_list)))
        cursor += len(c_list)

    if not all_crops:
        crops_by_trk.clear()
        best_crop_by_trk.clear()
        return {}

    try:
        all_feats = extractor.extract_crops(all_crops, flip_tta=flip_tta)
    finally:
        all_crops.clear()
        crops_by_trk.clear()

    for t_idx, start, end in slices:
        trk = tracklets[t_idx]
        feats = all_feats[start:end]
        quals = np.asarray(qualities_by_trk[t_idx], dtype=np.float32)
        confs = np.asarray(confs_by_trk[t_idx], dtype=np.float32)

        emb = pool_tracklet_embeddings(feats, qualities=quals, confs=confs, mode=pooling)
        trk.embedding = emb
        trk.quality_score = float(quals.mean()) if quals.size > 0 else 0.0
        embeddings_map[trk.tracklet_key] = emb

        if retain_raw_crops and crops_dir is not None and t_idx in best_crop_by_trk:
            _, best_crop = best_crop_by_trk[t_idx]
            if blur_head:
                ch, cw = best_crop.shape[:2]
                best_crop = blur_pedestrian_heads(
                    best_crop,
                    [(0.0, 0.0, float(cw), float(ch))],
                    kernel_size=blur_kernel_size,
                )
            crop_file = crops_dir / f"{trk.camera_id}_T{trk.local_track_id}.png"
            ok, encoded = cv2.imencode(".png", best_crop)
            if ok:
                encoded.tofile(str(crop_file))
                trk.best_crop_path = str(crop_file)
        else:
            trk.best_crop_path = None

    best_crop_by_trk.clear()
    return embeddings_map
