"""Camera-local motion trails for the two annotated replay modes."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from typing import TypeAlias

import cv2
import numpy as np

from src.privacy.anonymizer import blur_pedestrian_heads

TrackId: TypeAlias = int | str
Point: TypeAlias = tuple[int, int]
Color: TypeAlias = tuple[int, int, int]
Item: TypeAlias = tuple[TrackId, tuple[float, float, float, float], float]


class VisibleTrails:
    """Keep one uninterrupted path per visible ID in a single camera.

    Advance once per frame, even when empty. Dropping missing IDs prevents
    re-entry from drawing a line across an unobserved part of the scene.
    """

    def __init__(self, trail_length: int | None = None) -> None:
        self._limit = trail_length  # Optional explicit cap for legacy callers.
        self._paths: dict[TrackId, deque[Point]] = {}
        self._last_frame: int | None = None

    def advance(self, frame_idx: int, feet: dict[TrackId, Point]) -> dict[TrackId, deque[Point]]:
        if self._last_frame is None or frame_idx != self._last_frame + 1:
            self._paths.clear()
        self._last_frame = frame_idx
        active: dict[TrackId, deque[Point]] = {}
        for key, point in feet.items():
            path = self._paths.get(key)
            if path is None:
                path = deque(maxlen=self._limit)
            # A stationary foot needs only one point unless a caller counts frames.
            if self._limit is not None or not path or point != path[-1]:
                path.append(point)
            active[key] = path
        self._paths = active
        return active


class FrameAnnotator:
    """Draw trails under boxes and labels, with optional head masking."""

    def __init__(
        self,
        camera_id: str,
        color_for: Callable,
        *,
        global_ids: bool,
        blur_head: bool,
        blur_kernel_size: int = 25,
        trail_length: int | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.color_for = color_for
        self.global_ids = global_ids
        self.blur_head = blur_head
        self.blur_kernel_size = blur_kernel_size
        self.trails = VisibleTrails(trail_length)

    def render(self, frame: np.ndarray, frame_idx: int, ts_sec: float, items: Sequence[Item]) -> np.ndarray:
        if self.blur_head and items:
            canvas = blur_pedestrian_heads(frame, [b for _, b, _ in items], kernel_size=self.blur_kernel_size)
        else:
            canvas = frame.copy()
        height, width = canvas.shape[:2]
        feet: dict[TrackId, Point] = {}
        for key, (x1, _, x2, y2), _score in items:
            x = min(width - 1, max(0, round((x1 + x2) / 2)))
            y = min(height - 1, max(0, round(y2)))
            feet[key] = (x, y)
        paths = self.trails.advance(frame_idx, feet)
        thickness = 3 if height >= 1000 else 2
        for key, path in paths.items():
            if len(path) < 2:
                continue
            points = [np.asarray(path, dtype=np.int32)]
            cv2.polylines(canvas, points, False, (25, 30, 38), thickness + 2, cv2.LINE_AA)
            cv2.polylines(canvas, points, False, self.color_for(key), thickness, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.56 if self.global_ids else 0.55
        for key, bbox, score in items:
            x1, y1, x2, y2 = (round(v) for v in bbox)
            color: Color = self.color_for(key)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{'' if self.global_ids else 'T'}{key} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
            ly = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 6, ly), color, -1)
            cv2.putText(canvas, label, (x1 + 3, ly - 4), font, scale, (255, 255, 255), 2, cv2.LINE_AA)

        title = self.camera_id + (" [Global AnonID]" if self.global_ids else "")
        hud = f"{title} | Frame {frame_idx} | t={ts_sec:.2f}s | Count={len(items)}"
        cv2.rectangle(canvas, (10, 10), (575 if self.global_ids else 490, 42), (18, 22, 30), -1)
        cv2.putText(canvas, hud, (18, 33), font, 0.60 if self.global_ids else 0.62,
                    (240, 244, 248), 2, cv2.LINE_AA)
        return canvas
