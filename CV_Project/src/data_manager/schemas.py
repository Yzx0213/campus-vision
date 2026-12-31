"""Core data schemas for single-camera tracking and cross-camera association."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CameraStreamSpec:
    camera_id: str
    label: str
    source_path: str
    fps: float = 10.0
    start_time_sec: float = 0.0
    start_frame: int | None = None
    end_frame: int | None = None
    max_frames: int | None = None
    rois: list[dict[str, Any]] = field(default_factory=list)
    calibration_yaml: str | None = None
    timestamps_json: str | None = None
    timestamp_cam_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "label": self.label,
            "source_path": self.source_path,
            "fps": self.fps,
            "start_time_sec": self.start_time_sec,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "max_frames": self.max_frames,
            "rois": self.rois,
            "calibration_yaml": self.calibration_yaml,
            "timestamps_json": self.timestamps_json,
            "timestamp_cam_key": self.timestamp_cam_key,
        }


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": [round(float(x), 2) for x in self.bbox_xyxy],
            "conf": round(float(self.conf), 4),
            "cls_id": int(self.cls_id),
        }


@dataclass
class TrackObservation:
    frame_idx: int
    timestamp_sec: float
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    source_frame: int = -1
    timestamp_valid: bool = True

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def foot_xy(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, y2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": int(self.frame_idx),
            "timestamp_sec": round(float(self.timestamp_sec), 4),
            "bbox_xyxy": [round(float(x), 2) for x in self.bbox_xyxy],
            "conf": round(float(self.conf), 4),
            "source_frame": int(self.source_frame),
            "timestamp_valid": bool(self.timestamp_valid),
        }


@dataclass
class Tracklet:
    camera_id: str
    local_track_id: int
    observations: list[TrackObservation] = field(default_factory=list)
    embedding: np.ndarray | None = None
    best_crop_path: str | None = None
    quality_score: float = 0.0

    @property
    def tracklet_key(self) -> str:
        return f"{self.camera_id}:T{self.local_track_id}"

    @property
    def start_frame(self) -> int:
        return self.observations[0].frame_idx if self.observations else -1

    @property
    def end_frame(self) -> int:
        return self.observations[-1].frame_idx if self.observations else -1

    @property
    def start_time_sec(self) -> float:
        return self.observations[0].timestamp_sec if self.observations else 0.0

    @property
    def end_time_sec(self) -> float:
        return self.observations[-1].timestamp_sec if self.observations else 0.0

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_time_sec - self.start_time_sec) if self.observations else 0.0

    @property
    def num_obs(self) -> int:
        return len(self.observations)

    def to_dict(self, include_observations: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "tracklet_key": self.tracklet_key,
            "camera_id": self.camera_id,
            "local_track_id": int(self.local_track_id),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time_sec": round(self.start_time_sec, 4),
            "end_time_sec": round(self.end_time_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
            "num_obs": self.num_obs,
            "has_embedding": self.embedding is not None,
            "best_crop_path": self.best_crop_path,
            "quality_score": round(float(self.quality_score), 4),
        }
        if include_observations:
            data["observations"] = [obs.to_dict() for obs in self.observations]
        return data


@dataclass
class CrossCameraLink:
    src_key: str
    dst_key: str
    src_cam: str
    dst_cam: str
    src_track_id: int
    dst_track_id: int
    cosine_sim: float
    dt_sec: float
    overlap: bool
    direction: str
    temporal_prior: float = 1.0
    joint_cost: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_key": self.src_key,
            "dst_key": self.dst_key,
            "src_cam": self.src_cam,
            "dst_cam": self.dst_cam,
            "src_track_id": int(self.src_track_id),
            "dst_track_id": int(self.dst_track_id),
            "cosine_sim": round(float(self.cosine_sim), 5),
            "dt_sec": round(float(self.dt_sec), 4),
            "overlap": bool(self.overlap),
            "direction": self.direction,
            "temporal_prior": round(float(self.temporal_prior), 5),
            "joint_cost": round(float(self.joint_cost), 5) if self.joint_cost is not None else None,
        }


@dataclass
class GlobalIdentity:
    anon_id: str
    tracklet_keys: list[str]
    cameras: list[str]
    links: list[CrossCameraLink]
    first_seen_sec: float
    last_seen_sec: float
    match_status: str = "single_camera_unmatched"

    def to_dict(self) -> dict[str, Any]:
        return {
            "anon_id": self.anon_id,
            "tracklet_keys": list(self.tracklet_keys),
            "cameras": list(self.cameras),
            "is_cross_camera": len(self.cameras) > 1,
            "match_status": self.match_status,
            "first_seen_sec": round(float(self.first_seen_sec), 4),
            "last_seen_sec": round(float(self.last_seen_sec), 4),
            "links": [lnk.to_dict() for lnk in self.links],
        }
