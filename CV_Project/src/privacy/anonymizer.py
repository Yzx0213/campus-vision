"""Privacy protection helpers: anonymous ID allocation and optional head blurring."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

VALID_MATCH_STATUSES: frozenset[str] = frozenset(
    {
        "matched_cross_camera",
        "single_camera_unmatched",
        "no_embedding_unmatched",
    }
)
_LOCAL_ID_LEAK_RE = re.compile(r"(?:^|:)T\d+\b")


class AnonymousIdManager:
    """Assigns ephemeral anonymous IDs (e.g. ``Anon-001``) with no real-world identity binding."""

    def __init__(
        self,
        prefix: str = "Anon-",
        pad_width: int = 3,
        use_hash: bool = False,
        salt: str = "",
    ) -> None:
        self.prefix = str(prefix)
        self.pad_width = max(1, int(pad_width))
        self.use_hash = bool(use_hash)
        self.salt = str(salt)
        self._counter = 0
        self._records: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _validate_anon_label(label: str) -> str:
        if _LOCAL_ID_LEAK_RE.search(label):
            raise ValueError(f"Anonymous label must not expose local track IDs: {label}")
        return label

    def next_id(
        self,
        seed: str | None = None,
        match_status: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if match_status is not None and match_status not in VALID_MATCH_STATUSES:
            raise ValueError(
                f"Invalid match_status '{match_status}'; expected one of {sorted(VALID_MATCH_STATUSES)}"
            )
        self._counter += 1
        if self.use_hash:
            token = f"{self.salt}:{seed or self._counter}:{self._counter}".encode("utf-8")
            digest = hashlib.sha256(token).hexdigest()[:8].upper()
            anon_id = f"{self.prefix}{digest}"
        else:
            anon_id = f"{self.prefix}{self._counter:0{self.pad_width}d}"

        self._validate_anon_label(anon_id)
        if match_status is not None or metadata is not None:
            self.record_identity(anon_id, match_status=match_status, metadata=metadata)
        return anon_id

    def record_identity(
        self,
        anon_id: str,
        match_status: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store match status and non-identifying metadata for an assigned anonymous ID."""
        self._validate_anon_label(anon_id)
        if match_status is not None and match_status not in VALID_MATCH_STATUSES:
            raise ValueError(
                f"Invalid match_status '{match_status}'; expected one of {sorted(VALID_MATCH_STATUSES)}"
            )
        entry = dict(self._records.get(anon_id, {}))
        entry["anon_id"] = anon_id
        if match_status is not None:
            entry["match_status"] = match_status
        if metadata:
            for key, val in metadata.items():
                if key in {"anon_id", "local_track_id", "tracklet_key"}:
                    continue
                entry[key] = val
        self._records[anon_id] = entry
        return dict(entry)

    def get_metadata(self, anon_id: str) -> dict[str, Any] | None:
        rec = self._records.get(anon_id)
        return dict(rec) if rec is not None else None

    @property
    def records(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._records.items()}

    def reset(self) -> None:
        self._counter = 0
        self._records.clear()


def _ensure_odd_kernel(kernel_size: int) -> int:
    k = max(3, int(kernel_size))
    return k if k % 2 == 1 else k + 1


def blur_pedestrian_heads(
    frame: np.ndarray,
    bboxes_xyxy: Sequence[tuple[float, float, float, float]],
    head_ratio: float = 0.22,
    kernel_size: int = 25,
) -> np.ndarray:
    """Return a copy of ``frame`` with Gaussian blur applied to the top head region of each box."""
    if frame is None or frame.size == 0 or not bboxes_xyxy:
        return frame

    out = frame.copy()
    h, w = out.shape[:2]
    k = _ensure_odd_kernel(kernel_size)
    ratio = float(np.clip(head_ratio, 0.05, 1.0))

    for x1, y1, x2, y2 in bboxes_xyxy:
        if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            continue
        bx1 = max(0, min(w - 1, int(round(x1))))
        by1 = max(0, min(h - 1, int(round(y1))))
        bx2 = max(bx1 + 1, min(w, int(round(x2))))
        by2 = max(by1 + 1, min(h, int(round(y2))))
        box_h = by2 - by1
        head_h = max(4, int(round(box_h * ratio)))
        hy2 = min(by2, by1 + head_h)
        roi = out[by1:hy2, bx1:bx2]
        if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
            continue
        out[by1:hy2, bx1:bx2] = cv2.GaussianBlur(roi, (k, k), sigmaX=0)

    return out
