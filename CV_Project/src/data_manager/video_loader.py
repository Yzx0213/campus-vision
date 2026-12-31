"""Unified video file, SCOUT image frame directory loader, and real timestamp resolver."""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.association.topology import TopologyEdge
from src.data_manager.schemas import CameraStreamSpec

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_NUM_RE = re.compile(r"(\d+)(?=\.[^.]+$)")

_TS_JSON_CACHE: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
_LEGACY_PREFIX_RE = re.compile(r"^F:[/\\]CV_Project(?:[/\\]|$)", re.IGNORECASE)


def _fallback_resolve_project_root(explicit_root: str | Path | None = None) -> Path:
    if explicit_root is not None:
        return Path(explicit_root).resolve()
    env_root = os.environ.get("CAMPUS_MTMCT_ROOT") or os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "configs" / "base_config.yaml").is_file() or (cand / "pyproject.toml").is_file():
            return cand
    cwd = Path.cwd()
    if (cwd / "configs" / "base_config.yaml").is_file():
        return cwd.resolve()
    return here.parents[2]


def _resolve_project_root(explicit_root: str | Path | None = None) -> Path:
    try:
        from src.utils.paths import resolve_project_root  # type: ignore

        return Path(resolve_project_root(explicit_root)).resolve()
    except Exception:
        return _fallback_resolve_project_root(explicit_root)


def _resolve_path_token(raw_path: str | Path, project_root: Path | None = None) -> Path:
    root = _resolve_project_root(project_root)
    try:
        from src.utils.paths import resolve_path_token  # type: ignore

        return Path(resolve_path_token(raw_path, project_root=root))
    except Exception:
        pass

    text = str(raw_path).strip()
    if "${PROJECT_ROOT}" in text or "$PROJECT_ROOT" in text:
        text = text.replace("${PROJECT_ROOT}", str(root)).replace("$PROJECT_ROOT", str(root))
        return Path(text).resolve()

    if _LEGACY_PREFIX_RE.match(text):
        rel = _LEGACY_PREFIX_RE.sub("", text).lstrip("/\\")
        candidate = (root / Path(rel)) if rel else root
        return candidate.resolve()

    p = Path(text)
    if not p.is_absolute():
        return (root / p).resolve()
    return p


def parse_frame_number(path: Path) -> int | None:
    """Extract trailing integer frame index from filenames like ``image_118.jpg``."""
    m = FRAME_NUM_RE.search(path.name)
    return int(m.group(1)) if m else None


def _natural_sort_key(path: Path) -> tuple[Any, ...]:
    num = parse_frame_number(path)
    if num is not None:
        return (0, num, path.name.lower())
    parts = re.split(r"(\d+)", path.name.lower())
    return (1, tuple(int(p) if p.isdigit() else p for p in parts))


class DataSourceError(RuntimeError):
    """Raised when a video file or frame directory is missing, empty, or unreadable."""


def discover_timestamps_json(
    source_path: str | Path,
    dataset_meta: dict[str, Any] | None = None,
) -> Path | None:
    """Auto-discover SCOUT-style ``timestamps_sequence_*.json`` near ``source_path``."""
    if dataset_meta:
        ds_ts = dataset_meta.get("timestamps_json")
        if ds_ts:
            cand = _resolve_path_token(ds_ts)
            if cand.is_file():
                return cand
        ds_root = dataset_meta.get("root")
        ds_seq = dataset_meta.get("sequence")
        if ds_root and ds_seq:
            cand = _resolve_path_token(ds_root) / "timestamps" / f"timestamps_{ds_seq}.json"
            if cand.is_file():
                return cand

    src = Path(source_path)
    candidates: list[Path] = []
    if src.is_dir():
        seq_dir = src.parent
        seq_name = seq_dir.name
        if seq_dir.parent.name == "images":
            scout_root = seq_dir.parent.parent
            candidates.append(scout_root / "timestamps" / f"timestamps_{seq_name}.json")
        candidates.append(seq_dir / "timestamps.json")
        candidates.append(seq_dir.parent / "timestamps.json")
    else:
        candidates.append(src.parent / f"timestamps_{src.stem}.json")
        candidates.append(src.parent / "timestamps.json")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class TimestampResolver:
    """Resolves real per-frame timestamps from SCOUT ``timestamps_sequence_*.json``."""

    def __init__(self, source: str | Path | dict[str, dict[str, Any]]) -> None:
        if isinstance(source, dict):
            self.source_path: Path | None = None
            self.data: dict[str, dict[str, Any]] = source
        else:
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"Timestamps JSON file not found: {path}")
            self.source_path = path.resolve()
            mtime_ns = path.stat().st_mtime_ns
            cache_key = (str(self.source_path), mtime_ns)
            cached = _TS_JSON_CACHE.get(cache_key)
            if cached is None:
                loaded = json.loads(self.source_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError(f"Invalid timestamps JSON root object in {self.source_path}")
                # Evict old entries if cache grows large
                if len(_TS_JSON_CACHE) > 8:
                    _TS_JSON_CACHE.clear()
                _TS_JSON_CACHE[cache_key] = loaded
                cached = loaded
            self.data = cached

        keys: set[str] = set()
        for entry in self.data.values():
            if isinstance(entry, dict):
                keys.update(str(k) for k in entry.keys())
                if len(keys) >= 64:
                    break
        if not keys:
            for entry in self.data.values():
                if isinstance(entry, dict):
                    keys.update(str(k) for k in entry.keys())
        self.available_cam_keys: set[str] = keys

    @staticmethod
    def resolve_cam_key(
        camera_id: str,
        explicit_key: str | None = None,
        available_keys: set[str] | None = None,
    ) -> str:
        """Resolve ``cam_12`` -> ``cam12`` (or match explicit/available keys)."""
        if explicit_key:
            return str(explicit_key).strip()
        cid = str(camera_id).strip()
        stripped = cid.replace("_", "")
        if available_keys:
            if cid in available_keys:
                return cid
            if stripped in available_keys:
                return stripped
            cid_low = cid.lower()
            stripped_low = stripped.lower()
            for k in sorted(available_keys):
                if k.lower() in {cid_low, stripped_low}:
                    return k
        return stripped

    def get_raw_timestamp(self, source_frame: int, cam_key: str) -> float | None:
        """Look up timestamp strictly by ``str(source_frame)``; return ``None`` if missing/non-finite."""
        entry = self.data.get(str(int(source_frame)))
        if not isinstance(entry, dict):
            return None
        val = entry.get(cam_key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        return fval

    def compute_shared_t0(self, source_frames_by_cam: dict[str, list[int]]) -> float | None:
        """Compute shared sequence reference ``t0_sec`` (minimum first valid raw timestamp)."""
        first_valids: list[float] = []
        for cam_id, frames in source_frames_by_cam.items():
            cam_key = self.resolve_cam_key(cam_id, available_keys=self.available_cam_keys)
            for sf in frames:
                val = self.get_raw_timestamp(sf, cam_key)
                if val is not None:
                    first_valids.append(val)
                    break
        return min(first_valids) if first_valids else None

    def compute_sync_skew(
        self,
        cam_key_a: str,
        cam_key_b: str,
        source_frames: list[int],
    ) -> dict[str, Any]:
        """Compute inter-camera clock offset stats ``ts[cam_key_a] - ts[cam_key_b]``."""
        diffs: list[float] = []
        for sf in source_frames:
            va = self.get_raw_timestamp(sf, cam_key_a)
            vb = self.get_raw_timestamp(sf, cam_key_b)
            if va is not None and vb is not None:
                diffs.append(va - vb)
        if not diffs:
            return {
                "cam_a": cam_key_a,
                "cam_b": cam_key_b,
                "count": 0,
                "min_sec": 0.0,
                "max_sec": 0.0,
                "mean_sec": 0.0,
                "std_sec": 0.0,
                "abs_max_sec": 0.0,
            }
        arr = np.asarray(diffs, dtype=np.float64)
        return {
            "cam_a": cam_key_a,
            "cam_b": cam_key_b,
            "count": int(arr.size),
            "min_sec": round(float(arr.min()), 6),
            "max_sec": round(float(arr.max()), 6),
            "mean_sec": round(float(arr.mean()), 6),
            "std_sec": round(float(arr.std()), 6),
            "abs_max_sec": round(float(np.abs(arr).max()), 6),
        }

    def resolve_timeline(
        self,
        camera_id: str,
        source_frames: list[int],
        fps: float = 10.0,
        start_time_sec: float = 0.0,
        explicit_cam_key: str | None = None,
        t0_sec: float | None = None,
        peer_cam_keys: list[str] | None = None,
    ) -> tuple[list[float], list[bool], dict[str, Any]]:
        """Resolve per-frame relative timestamps and validity flags for ``source_frames``."""
        eff_fps = float(fps) if fps and fps > 0.0 else 10.0
        cam_key = self.resolve_cam_key(
            camera_id=camera_id,
            explicit_key=explicit_cam_key,
            available_keys=self.available_cam_keys,
        )

        raw_vals: list[float | None] = []
        valid_flags: list[bool] = []
        prev_valid: float | None = None
        first_valid: float | None = None

        valid_count = 0
        invalid_count = 0
        missing_count = 0
        duplicate_count = 0
        non_monotonic_count = 0
        jump_count = 0
        dts: list[float] = []
        max_dt_sec = 0.0
        jump_threshold = 2.5 / eff_fps

        for sf in source_frames:
            val = self.get_raw_timestamp(sf, cam_key)
            if val is None:
                raw_vals.append(None)
                valid_flags.append(False)
                missing_count += 1
                invalid_count += 1
                continue

            if prev_valid is not None and val < prev_valid:
                raw_vals.append(None)
                valid_flags.append(False)
                non_monotonic_count += 1
                invalid_count += 1
                continue

            raw_vals.append(val)
            valid_flags.append(True)
            valid_count += 1

            if first_valid is None:
                first_valid = val
            if prev_valid is not None:
                dt = val - prev_valid
                dts.append(dt)
                if dt == 0.0:
                    duplicate_count += 1
                if dt > jump_threshold:
                    jump_count += 1
                if dt > max_dt_sec:
                    max_dt_sec = dt
            prev_valid = val

        ref_t0 = float(t0_sec) if t0_sec is not None else (float(first_valid) if first_valid is not None else 0.0)
        timeline: list[float] = []
        for clip_idx, (rval, is_valid) in enumerate(zip(raw_vals, valid_flags)):
            if is_valid and rval is not None:
                ts = float(start_time_sec) + (rval - ref_t0)
            else:
                ts = float(start_time_sec) + clip_idx / eff_fps
            timeline.append(ts)

        sync_skew: dict[str, Any] = {}
        if peer_cam_keys:
            for peer in peer_cam_keys:
                pkey = self.resolve_cam_key(peer, available_keys=self.available_cam_keys)
                if pkey != cam_key:
                    sync_skew[pkey] = self.compute_sync_skew(cam_key, pkey, source_frames)

        stats: dict[str, Any] = {
            "total_frames": len(source_frames),
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "missing_count": missing_count,
            "duplicate_count": duplicate_count,
            "non_monotonic_count": non_monotonic_count,
            "jump_count": jump_count,
            "max_dt_sec": round(float(max_dt_sec), 6) if dts else 0.0,
            "mean_dt_sec": round(float(sum(dts) / len(dts)), 6) if dts else 0.0,
            "sync_skew_stats": sync_skew,
            "use_real_timestamps": True,
            "has_timestamps_json": True,
            "cam_key": cam_key,
            "t0_sec": ref_t0,
            "first_raw_ts_sec": float(first_valid) if first_valid is not None else None,
            "timestamps_json": str(self.source_path) if self.source_path else None,
        }
        return timeline, valid_flags, stats


def compute_shared_t0(
    specs: list[CameraStreamSpec],
    use_real_timestamps: bool = True,
) -> float | None:
    """Compute a shared sequence ``t0_sec`` across participating ``CameraStreamSpec``s."""
    if not use_real_timestamps or not specs:
        return None
    first_valids: list[float] = []
    for spec in specs:
        ts_path = spec.timestamps_json
        if not ts_path:
            discovered = discover_timestamps_json(spec.source_path)
            ts_path = str(discovered) if discovered else None
        if not ts_path:
            continue
        p = _resolve_path_token(ts_path)
        if not p.is_file():
            continue
        resolver = TimestampResolver(p)
        cam_key = resolver.resolve_cam_key(
            spec.camera_id,
            explicit_key=spec.timestamp_cam_key,
            available_keys=resolver.available_cam_keys,
        )
        src_path = _resolve_path_token(spec.source_path)
        sf = spec.start_frame
        if sf is None and src_path.is_dir():
            files = sorted(
                (f for f in src_path.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS),
                key=_natural_sort_key,
            )
            if files:
                parsed = parse_frame_number(files[0])
                sf = parsed if parsed is not None else 0
        if sf is None:
            sf = 0
        ef = spec.end_frame if spec.end_frame is not None else (sf + 1000)
        for probe in range(sf, min(ef + 1, sf + 2000)):
            val = resolver.get_raw_timestamp(probe, cam_key)
            if val is not None:
                first_valids.append(val)
                break
    return min(first_valids) if first_valids else None


class FrameSource:
    """Sequential reader supporting both video files and sorted image frame folders."""

    def __init__(
        self,
        source_path: str | Path,
        fallback_fps: float = 10.0,
        start_time_sec: float = 0.0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        timestamps_json: str | Path | dict[str, dict[str, Any]] | None = None,
        timestamp_cam_key: str | None = None,
        camera_id: str | None = None,
        use_real_timestamps: bool = True,
        t0_sec: float | None = None,
        peer_cam_keys: list[str] | None = None,
    ) -> None:
        self.source_path = _resolve_path_token(source_path)
        self.start_time_sec = float(start_time_sec)
        self.start_frame = int(start_frame) if start_frame is not None else None
        self.end_frame = int(end_frame) if end_frame is not None else None
        self.source_frame_offset = int(self.start_frame or 0)
        self.source_frame_ids: list[int] = []
        self.corrupt_frames_skipped = 0
        self.use_real_timestamps = bool(use_real_timestamps)
        self.timestamp_cam_key = timestamp_cam_key
        self.t0_sec = float(t0_sec) if t0_sec is not None else None
        self.peer_cam_keys = list(peer_cam_keys) if peer_cam_keys else None
        self.camera_id = camera_id or (
            self.source_path.name if self.source_path.is_dir() else self.source_path.stem
        )

        self._cap: cv2.VideoCapture | None = None
        self._frame_files: list[Path] = []
        self._width = 0
        self._height = 0
        self._fps = float(fallback_fps) if fallback_fps and fallback_fps > 0 else 10.0
        self._total_frames = 0

        self._resolver: TimestampResolver | None = None
        self._timestamps_json_path: Path | None = None
        self._frame_timestamps_sec: list[float] = []
        self._frame_timestamp_valid: list[bool] = []
        self._timestamp_stats: dict[str, Any] = {}
        self._iter_visited_count: int | None = None

        self.last_source_frame: int = -1
        self.last_timestamp_valid: bool = True
        self.last_timestamp_sec: float = 0.0

        if not self.source_path.exists():
            raise DataSourceError(f"Data source does not exist: {self.source_path}")

        if self.source_path.is_dir():
            self.mode = "frames_dir"
            self._init_frames_dir()
        elif self.source_path.is_file():
            if self.source_path.suffix.lower() not in VIDEO_EXTS:
                raise DataSourceError(
                    f"Unsupported video extension '{self.source_path.suffix}' for {self.source_path}"
                )
            self.mode = "video"
            self._init_video()
        else:
            raise DataSourceError(f"Unsupported data source path: {self.source_path}")

        self._init_timestamps(timestamps_json)

    @classmethod
    def from_spec(
        cls,
        spec: CameraStreamSpec,
        use_real_timestamps: bool = True,
        t0_sec: float | None = None,
        peer_cam_keys: list[str] | None = None,
    ) -> FrameSource:
        return cls(
            source_path=spec.source_path,
            fallback_fps=spec.fps,
            start_time_sec=spec.start_time_sec,
            start_frame=spec.start_frame,
            end_frame=spec.end_frame,
            timestamps_json=spec.timestamps_json,
            timestamp_cam_key=spec.timestamp_cam_key,
            camera_id=spec.camera_id,
            use_real_timestamps=use_real_timestamps,
            t0_sec=t0_sec,
            peer_cam_keys=peer_cam_keys,
        )

    def _init_timestamps(
        self,
        timestamps_json: str | Path | dict[str, dict[str, Any]] | None,
    ) -> None:
        if self.use_real_timestamps:
            if isinstance(timestamps_json, dict):
                self._resolver = TimestampResolver(timestamps_json)
            else:
                if timestamps_json is not None:
                    ts_path = _resolve_path_token(timestamps_json)
                    if ts_path.is_file():
                        self._timestamps_json_path = ts_path
                        self._resolver = TimestampResolver(ts_path)
                    else:
                        warnings.warn(
                            f"Configured timestamps_json not found: {ts_path}; using synthetic FPS timeline.",
                            RuntimeWarning,
                            stacklevel=3,
                        )
                else:
                    discovered = discover_timestamps_json(self.source_path)
                    if discovered is not None:
                        self._timestamps_json_path = discovered
                        self._resolver = TimestampResolver(discovered)

        self._resolve_for_source_frames(self.source_frame_ids)

    def _resolve_for_source_frames(self, frame_ids: list[int]) -> None:
        if self._resolver is not None and self.use_real_timestamps and frame_ids:
            ts_list, valid_list, stats = self._resolver.resolve_timeline(
                camera_id=self.camera_id,
                source_frames=frame_ids,
                fps=self._fps,
                start_time_sec=self.start_time_sec,
                explicit_cam_key=self.timestamp_cam_key,
                t0_sec=self.t0_sec,
                peer_cam_keys=self.peer_cam_keys,
            )
            self._frame_timestamps_sec = ts_list
            self._frame_timestamp_valid = valid_list
            self._timestamp_stats = stats
            return

        n = len(frame_ids)
        ts_list = [self.start_time_sec + i / self._fps for i in range(n)]
        valid_list = [True] * n
        dts = [1.0 / self._fps] * max(0, n - 1)
        self._frame_timestamps_sec = ts_list
        self._frame_timestamp_valid = valid_list
        self._timestamp_stats = {
            "total_frames": n,
            "valid_count": n,
            "invalid_count": 0,
            "missing_count": 0,
            "duplicate_count": 0,
            "non_monotonic_count": 0,
            "jump_count": 0,
            "max_dt_sec": round(dts[0], 6) if dts else 0.0,
            "mean_dt_sec": round(dts[0], 6) if dts else 0.0,
            "sync_skew_stats": {},
            "use_real_timestamps": False,
            "has_timestamps_json": self._resolver is not None,
            "cam_key": self.timestamp_cam_key or self.camera_id.replace("_", ""),
            "t0_sec": None,
            "first_raw_ts_sec": None,
            "timestamps_json": str(self._timestamps_json_path) if self._timestamps_json_path else None,
        }

    def _init_frames_dir(self) -> None:
        files = sorted(
            (p for p in self.source_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=_natural_sort_key,
        )
        if not files:
            raise DataSourceError(f"Frame directory contains no supported images: {self.source_path}")

        parsed_nums = [parse_frame_number(p) for p in files]
        all_numeric = all(n is not None for n in parsed_nums)

        if self.start_frame is not None or self.end_frame is not None:
            s_f = self.start_frame if self.start_frame is not None else 0
            e_f = self.end_frame if self.end_frame is not None else 10**12
            if all_numeric:
                filtered = [(p, int(n)) for p, n in zip(files, parsed_nums) if s_f <= int(n) <= e_f]
                files = [p for p, _ in filtered]
                self.source_frame_ids = [n for _, n in filtered]
            else:
                sliced = files[s_f : (e_f + 1 if self.end_frame is not None else None)]
                files = sliced
                self.source_frame_ids = list(range(s_f, s_f + len(sliced)))
        else:
            self.source_frame_ids = [int(n) if n is not None else i for i, n in enumerate(parsed_nums)]

        if not files:
            raise DataSourceError(
                f"Frame directory has no frames in window [{self.start_frame}, {self.end_frame}]: {self.source_path}"
            )

        first = self._read_image_safe(files[0])
        if first is None:
            raise DataSourceError(f"First image frame is unreadable or corrupt: {files[0]}")
        self._frame_files = files
        self._height, self._width = first.shape[:2]
        self._total_frames = len(files)
        if self.source_frame_ids:
            self.source_frame_offset = self.source_frame_ids[0]

    def _init_video(self) -> None:
        cap = cv2.VideoCapture(str(self.source_path))
        if not cap.isOpened():
            cap.release()
            raise DataSourceError(f"Failed to open video file: {self.source_path}")

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if reported_fps > 0.0 and np.isfinite(reported_fps):
            self._fps = reported_fps
        else:
            warnings.warn(
                f"Invalid FPS ({reported_fps}) in {self.source_path}; falling back to {self._fps:.2f} FPS.",
                RuntimeWarning,
                stacklevel=2,
            )

        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if reported_frames <= 0 or w <= 0 or h <= 0:
            ok, probe = cap.read()
            if not ok or probe is None or probe.size == 0:
                cap.release()
                raise DataSourceError(f"Video file contains no decodable frames: {self.source_path}")
            h, w = probe.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if reported_frames <= 0:
                reported_frames = -1

        self._width = w
        self._height = h
        self._total_frames = reported_frames
        self._cap = cap

        v_start = int(self.start_frame or 0)
        if reported_frames > 0:
            avail = max(0, reported_frames - v_start)
            if self.end_frame is not None and self.end_frame >= v_start:
                avail = min(avail, self.end_frame - v_start + 1)
            self.source_frame_ids = [v_start + i for i in range(avail)]

    @staticmethod
    def _read_image_safe(path: Path) -> np.ndarray | None:
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            if data.size == 0:
                return None
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return None
            return img
        except Exception:
            return None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def get_frame_timeline(self) -> tuple[list[float], list[bool]]:
        """Return ``(frame_timestamps_sec, frame_timestamp_valid)`` for the active/processed frames."""
        if self._iter_visited_count is not None:
            n = self._iter_visited_count
            return list(self._frame_timestamps_sec[:n]), list(self._frame_timestamp_valid[:n])
        return list(self._frame_timestamps_sec), list(self._frame_timestamp_valid)

    def get_timestamp_stats(self) -> dict[str, Any]:
        """Return timestamp resolution statistics for the active/processed frames."""
        if (
            self._iter_visited_count is not None
            and self._iter_visited_count < len(self.source_frame_ids)
        ):
            sub_ids = self.source_frame_ids[: self._iter_visited_count]
            if self._resolver is not None and self.use_real_timestamps:
                _, _, stats = self._resolver.resolve_timeline(
                    camera_id=self.camera_id,
                    source_frames=sub_ids,
                    fps=self._fps,
                    start_time_sec=self.start_time_sec,
                    explicit_cam_key=self.timestamp_cam_key,
                    t0_sec=self.t0_sec,
                    peer_cam_keys=self.peer_cam_keys,
                )
                return stats
            stats = dict(self._timestamp_stats)
            n = len(sub_ids)
            stats["total_frames"] = n
            stats["valid_count"] = n
            return stats
        return dict(self._timestamp_stats)

    def iter_frames(self, max_frames: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield ``(frame_idx, timestamp_sec, bgr_frame)`` sequentially."""
        limit = int(max_frames) if max_frames is not None and max_frames > 0 else None
        self.corrupt_frames_skipped = 0
        self._iter_visited_count = 0

        if self.mode == "frames_dir":
            count = len(self._frame_files) if limit is None else min(len(self._frame_files), limit)
            for idx in range(count):
                frame = self._read_image_safe(self._frame_files[idx])
                sf = self.source_frame_ids[idx] if idx < len(self.source_frame_ids) else (self.source_frame_offset + idx)
                ts = (
                    self._frame_timestamps_sec[idx]
                    if idx < len(self._frame_timestamps_sec)
                    else self.start_time_sec + idx / self._fps
                )
                ts_valid = (
                    self._frame_timestamp_valid[idx]
                    if idx < len(self._frame_timestamp_valid)
                    else True
                )
                self._iter_visited_count = idx + 1
                if frame is None:
                    self.corrupt_frames_skipped += 1
                    continue
                self.last_source_frame = int(sf)
                self.last_timestamp_valid = bool(ts_valid)
                self.last_timestamp_sec = float(ts)
                yield idx, ts, frame
            return

        if self._cap is None:
            raise DataSourceError(f"Video source already closed: {self.source_path}")
        v_start = int(self.start_frame or 0)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, v_start)

        max_by_window = (
            int(self.end_frame - v_start + 1)
            if self.end_frame is not None and self.end_frame >= v_start
            else None
        )
        eff_limit = limit
        if max_by_window is not None:
            eff_limit = max_by_window if eff_limit is None else min(eff_limit, max_by_window)

        idx = 0
        yielded = 0
        dynamic_ids: list[int] = []
        while True:
            if eff_limit is not None and idx >= eff_limit:
                break
            ok, frame = self._cap.read()
            if not ok:
                break
            sf = v_start + idx
            dynamic_ids.append(sf)
            if idx < len(self._frame_timestamps_sec):
                ts = self._frame_timestamps_sec[idx]
                ts_valid = self._frame_timestamp_valid[idx]
            else:
                ts = self.start_time_sec + idx / self._fps
                ts_valid = True
                self._frame_timestamps_sec.append(ts)
                self._frame_timestamp_valid.append(ts_valid)

            self._iter_visited_count = idx + 1
            if frame is None or frame.size == 0:
                self.corrupt_frames_skipped += 1
                idx += 1
                continue

            self.last_source_frame = int(sf)
            self.last_timestamp_valid = bool(ts_valid)
            self.last_timestamp_sec = float(ts)
            yield idx, ts, frame
            idx += 1
            yielded += 1

        if not self.source_frame_ids and dynamic_ids:
            self.source_frame_ids = dynamic_ids
            self._resolve_for_source_frames(dynamic_ids)

        if yielded == 0 and self.corrupt_frames_skipped == 0:
            raise DataSourceError(f"No readable frames yielded from video: {self.source_path}")

    def iter_frame_packets(
        self, max_frames: int | None = None
    ) -> Iterator[tuple[int, int, float, bool, np.ndarray]]:
        """Yield ``(frame_idx, source_frame, timestamp_sec, timestamp_valid, bgr_frame)``."""
        for frame_idx, ts_sec, frame in self.iter_frames(max_frames=max_frames):
            yield frame_idx, self.last_source_frame, ts_sec, self.last_timestamp_valid, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def load_cameras_config(
    config_path: str | Path,
) -> tuple[dict[str, Any], list[CameraStreamSpec], list[TopologyEdge]]:
    """Parse a multi-camera YAML config into dataset metadata, camera specs, and topology edges."""
    path = Path(config_path)
    if not path.exists():
        raise DataSourceError(f"Camera config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    dataset_meta = dict(raw.get("dataset") or {})
    if dataset_meta.get("root"):
        dataset_meta["root"] = str(_resolve_path_token(dataset_meta["root"]))
    if dataset_meta.get("timestamps_json"):
        dataset_meta["timestamps_json"] = str(_resolve_path_token(dataset_meta["timestamps_json"]))

    default_fps = float(dataset_meta.get("fps", 10.0))
    use_real_ts = bool(dataset_meta.get("use_real_timestamps", True))

    specs: list[CameraStreamSpec] = []
    for cam in raw.get("cameras") or []:
        cam_id = str(cam["id"])
        raw_src = cam.get("video_path") or cam.get("frames_dir") or cam.get("source_path")
        if not raw_src:
            raise DataSourceError(f"Camera '{cam_id}' has no video_path/frames_dir/source_path configured.")
        resolved_src = str(_resolve_path_token(raw_src))

        raw_cal = cam.get("calibration_yaml")
        resolved_cal = str(_resolve_path_token(raw_cal)) if raw_cal else None

        raw_ts_json = cam.get("timestamps_json") or dataset_meta.get("timestamps_json")
        if raw_ts_json:
            resolved_ts_json: str | None = str(_resolve_path_token(raw_ts_json))
        else:
            discovered = discover_timestamps_json(resolved_src, dataset_meta=dataset_meta)
            resolved_ts_json = str(discovered) if discovered else None

        specs.append(
            CameraStreamSpec(
                camera_id=cam_id,
                label=str(cam.get("label", cam_id)),
                source_path=resolved_src,
                fps=float(cam.get("fps", default_fps)),
                start_time_sec=float(cam.get("start_time_sec", 0.0)),
                start_frame=int(cam["start_frame"]) if cam.get("start_frame") is not None else None,
                end_frame=int(cam["end_frame"]) if cam.get("end_frame") is not None else None,
                max_frames=int(cam["max_frames"]) if cam.get("max_frames") is not None else None,
                rois=list(cam.get("rois") or []),
                calibration_yaml=resolved_cal,
                timestamps_json=resolved_ts_json,
                timestamp_cam_key=str(cam["timestamp_cam_key"]) if cam.get("timestamp_cam_key") else None,
            )
        )

    if use_real_ts and "shared_t0_sec" not in dataset_meta:
        shared_t0 = compute_shared_t0(specs, use_real_timestamps=True)
        if shared_t0 is not None:
            dataset_meta["shared_t0_sec"] = float(shared_t0)

    edges: list[TopologyEdge] = []
    for e in raw.get("topology") or []:
        edges.append(
            TopologyEdge(
                src_cam=str(e["from"]),
                dst_cam=str(e["to"]),
                overlap=bool(e.get("overlap", False)),
                t_min_sec=float(e.get("t_min_sec", 0.0)),
                t_max_sec=float(e.get("t_max_sec", 60.0)),
                bidirectional=bool(e.get("bidirectional", True)),
            )
        )

    return dataset_meta, specs, edges
