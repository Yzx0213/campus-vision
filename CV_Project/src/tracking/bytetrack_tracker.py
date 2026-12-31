"""ByteTrack single-camera multi-object tracking wrapper and stream runner."""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: E402

from src.data_manager.schemas import CameraStreamSpec, Detection, Tracklet, TrackObservation  # noqa: E402
from src.data_manager.video_loader import FrameSource  # noqa: E402
from src.detection.yolo_detector import YOLODetector, get_peak_vram_mb, reset_peak_vram  # noqa: E402
from src.tracking.annotations import FrameAnnotator  # noqa: E402


class _DetResultsAdapter:
    """Minimal NumPy-backed adapter exposing .xywh (center), .conf, .cls and boolean indexing."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh.astype(np.float32, copy=False)
        self.conf = conf.astype(np.float32, copy=False)
        self.cls = cls.astype(np.float32, copy=False)

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, item: Any) -> _DetResultsAdapter:
        return _DetResultsAdapter(self.xywh[item], self.conf[item], self.cls[item])


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    palette = [
        (66, 133, 244),
        (52, 168, 83),
        (251, 188, 5),
        (234, 67, 53),
        (171, 71, 188),
        (0, 172, 193),
        (255, 112, 67),
        (124, 179, 66),
        (92, 107, 192),
        (236, 64, 122),
    ]
    b, g, r = palette[int(track_id) % len(palette)]
    return (b, g, r)


class ByteTrackTracker:
    """Wraps Ultralytics ``BYTETracker`` with Stage-1 / Stage-2 ``row[7]`` instrumentation."""

    def __init__(
        self,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.60,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        fuse_score: bool = True,
        min_track_frames: int = 3,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.fuse_score = bool(fuse_score)
        self.min_track_frames = max(1, int(min_track_frames))

        assert self.new_track_thresh >= self.track_high_thresh, (
            f"new_track_thresh ({self.new_track_thresh}) must be >= "
            f"track_high_thresh ({self.track_high_thresh})"
        )

        self.args = SimpleNamespace(
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            fuse_score=self.fuse_score,
        )
        self._tracker = BYTETracker(self.args)
        self._init_stage_counters()

    def _init_stage_counters(self) -> None:
        self._stage1_high_candidates = 0
        self._stage2_low_candidates = 0
        self._stage1_matched_count = 0
        self._stage2_matched_count = 0
        self._stage2_track_ids: set[int] = set()

    def reset(self) -> None:
        self._tracker = BYTETracker(self.args)
        self._init_stage_counters()

    def get_stage_stats(self) -> dict[str, Any]:
        return {
            "stage1_high_candidates": int(self._stage1_high_candidates),
            "stage2_low_candidates": int(self._stage2_low_candidates),
            "stage1_matched_count": int(self._stage1_matched_count),
            "stage2_matched_count": int(self._stage2_matched_count),
            "stage2_track_ids": sorted(self._stage2_track_ids),
        }

    @staticmethod
    def _detections_to_adapter(detections: list[Detection]) -> _DetResultsAdapter:
        if not detections:
            return _DetResultsAdapter(
                xywh=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        xywh_list = []
        conf_list = []
        cls_list = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox_xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            xc = (x1 + x2) / 2.0
            yc = (y1 + y2) / 2.0
            xywh_list.append([xc, yc, w, h])
            conf_list.append(d.conf)
            cls_list.append(d.cls_id)
        return _DetResultsAdapter(
            xywh=np.asarray(xywh_list, dtype=np.float32),
            conf=np.asarray(conf_list, dtype=np.float32),
            cls=np.asarray(cls_list, dtype=np.float32),
        )

    def update(
        self,
        detections: list[Detection],
        frame_bgr: np.ndarray | None = None,
    ) -> list[tuple[int, tuple[float, float, float, float], float]]:
        high_indices = {
            i for i, d in enumerate(detections)
            if float(d.conf) >= self.track_high_thresh
        }
        low_indices = {
            i for i, d in enumerate(detections)
            if self.track_low_thresh < float(d.conf) < self.track_high_thresh
        }
        self._stage1_high_candidates += len(high_indices)
        self._stage2_low_candidates += len(low_indices)

        adapter = self._detections_to_adapter(detections)
        outputs = self._tracker.update(adapter, img=frame_bgr)
        if outputs is None or len(outputs) == 0:
            return []

        tracked: list[tuple[int, tuple[float, float, float, float], float]] = []
        for row in outputs:
            x1, y1, x2, y2, track_id, score = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
            )
            if len(row) >= 8:
                matched_idx = int(round(float(row[7])))
                if matched_idx in high_indices:
                    self._stage1_matched_count += 1
                elif matched_idx in low_indices:
                    self._stage2_matched_count += 1
                    self._stage2_track_ids.add(track_id)
            tracked.append((track_id, (x1, y1, x2, y2), score))
        return tracked


def track_camera_stream(
    spec: CameraStreamSpec,
    detector: YOLODetector,
    tracker_cfg: dict[str, Any],
    out_dir: str | Path,
    min_track_frames: int = 3,
    save_video: bool = True,
    blur_head: bool = False,
    blur_kernel_size: int = 25,
    trail_length: int | None = None,
    use_real_timestamps: bool = True,
    t0_sec: float | None = None,
    peer_cam_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Run single-camera YOLO + ByteTrack on a video file or frame directory."""
    out_path = resolve_path_token(out_dir, project_root=PROJECT_ROOT)
    out_path.mkdir(parents=True, exist_ok=True)

    eff_min_track_frames = int(tracker_cfg.get("min_track_frames", min_track_frames))
    tracker = ByteTrackTracker(
        track_high_thresh=tracker_cfg.get("track_high_thresh", 0.50),
        track_low_thresh=tracker_cfg.get("track_low_thresh", 0.10),
        new_track_thresh=tracker_cfg.get("new_track_thresh", 0.60),
        track_buffer=tracker_cfg.get("track_buffer", 30),
        match_thresh=tracker_cfg.get("match_thresh", 0.80),
        fuse_score=tracker_cfg.get("fuse_score", True),
        min_track_frames=eff_min_track_frames,
    )

    raw_tracks: dict[int, list[TrackObservation]] = defaultdict(list)
    painter = FrameAnnotator(
        spec.camera_id, _color_for_id, global_ids=False, blur_head=blur_head,
        blur_kernel_size=blur_kernel_size, trail_length=trail_length,
    )
    writer: cv2.VideoWriter | None = None
    video_out_path = out_path / f"tracked_{spec.camera_id}.mp4"

    det_device = getattr(detector, "device", None)
    reset_peak_vram(det_device)

    total_detections = 0
    processed_frames = 0
    t0 = time.perf_counter()

    with FrameSource.from_spec(
        spec,
        use_real_timestamps=use_real_timestamps,
        t0_sec=t0_sec,
        peer_cam_keys=peer_cam_keys,
    ) as src:
        effective_fps = src.fps
        width, height = src.width, src.height
        source_mode = src.mode
        source_frame_offset = src.source_frame_offset
        source_frame_ids = list(src.source_frame_ids)

        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_out_path), fourcc, effective_fps, (width, height))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Failed to create video writer: {video_out_path}")

        try:
            for frame_idx, ts_sec, frame in src.iter_frames(max_frames=spec.max_frames):
                obs_source_frame = int(src.last_source_frame)
                obs_ts_valid = bool(src.last_timestamp_valid)
                obs_ts_sec = float(src.last_timestamp_sec if obs_source_frame >= 0 else ts_sec)

                dets = detector.detect_frame(frame)
                total_detections += len(dets)
                tracked = tracker.update(dets, frame_bgr=frame)

                for tid, bbox, score in tracked:
                    x1, y1, x2, y2 = bbox
                    cx1 = max(0.0, min(float(width - 1), x1))
                    cy1 = max(0.0, min(float(height - 1), y1))
                    cx2 = max(cx1 + 1.0, min(float(width), x2))
                    cy2 = max(cy1 + 1.0, min(float(height), y2))
                    raw_tracks[tid].append(
                        TrackObservation(
                            frame_idx=frame_idx,
                            timestamp_sec=obs_ts_sec,
                            bbox_xyxy=(cx1, cy1, cx2, cy2),
                            conf=score,
                            source_frame=obs_source_frame,
                            timestamp_valid=obs_ts_valid,
                        )
                    )

                if writer is not None:
                    writer.write(painter.render(frame, frame_idx, obs_ts_sec, tracked))

                processed_frames += 1
        finally:
            if writer is not None:
                writer.release()

        corrupt_skipped = src.corrupt_frames_skipped
        frame_timestamps_sec, frame_timestamp_valid = src.get_frame_timeline()
        timestamp_stats = src.get_timestamp_stats()

    elapsed = max(1e-6, time.perf_counter() - t0)
    peak_vram_mb = get_peak_vram_mb(det_device)
    stage_stats = tracker.get_stage_stats()

    tracklets: list[Tracklet] = []
    dropped_short = 0
    for tid in sorted(raw_tracks):
        obs = raw_tracks[tid]
        if len(obs) < eff_min_track_frames:
            dropped_short += 1
            continue
        tracklets.append(Tracklet(camera_id=spec.camera_id, local_track_id=tid, observations=obs))

    json_path = out_path / f"tracks_{spec.camera_id}.json"
    csv_path = out_path / f"tracks_{spec.camera_id}.csv"

    stats = {
        "camera_id": spec.camera_id,
        "label": spec.label,
        "source_path": spec.source_path,
        "source_mode": source_mode,
        "width": width,
        "height": height,
        "fps": round(effective_fps, 4),
        "start_frame": spec.start_frame,
        "end_frame": spec.end_frame,
        "source_frame_offset": source_frame_offset,
        "source_frame_ids": source_frame_ids[:processed_frames] if source_frame_ids else [],
        "processed_frames": processed_frames,
        "corrupt_frames_skipped": corrupt_skipped,
        "total_detections": total_detections,
        "raw_tracks_count": len(raw_tracks),
        "dropped_short_tracks": dropped_short,
        "tracklets_count": len(tracklets),
        "elapsed_sec": round(elapsed, 4),
        "processing_fps": round(processed_frames / elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
        "stage_stats": stage_stats,
        "frame_timestamps_sec": [round(float(t), 6) for t in frame_timestamps_sec[:processed_frames]],
        "frame_timestamp_valid": [bool(v) for v in frame_timestamp_valid[:processed_frames]],
        "timestamp_stats": timestamp_stats,
        "video_path": str(video_out_path) if save_video else None,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }

    payload = {
        "stats": stats,
        "tracklets": [t.to_dict(include_observations=True) for t in tracklets],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["camera_id", "frame_idx", "timestamp_sec", "local_track_id", "x1", "y1", "x2", "y2", "conf"])
        for t in tracklets:
            for obs in t.observations:
                x1, y1, x2, y2 = obs.bbox_xyxy
                w.writerow(
                    [
                        spec.camera_id,
                        obs.frame_idx,
                        f"{obs.timestamp_sec:.4f}",
                        t.local_track_id,
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                        f"{obs.conf:.4f}",
                    ]
                )

    return {"camera_id": spec.camera_id, "stats": stats, "tracklets": tracklets}
