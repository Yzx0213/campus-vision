"""Minimal geometry for selecting a saved trajectory in an annotated video."""
from __future__ import annotations

import math
from typing import Any


def playback_track(track: dict[str, Any], camera: dict[str, Any], identities: dict[str, Any]) -> dict | None:
    """Return frame and pixel rectangles only, without image data or feature vectors."""
    key = track.get("tracklet_key")
    mapping = identities.get("tracklet_to_anon") or {}
    if not key or not mapping.get(key) or not any((camera.get("media") or {}).values()):
        return None
    width, height = int(camera.get("width") or 0), int(camera.get("height") or 0)
    length = int(camera.get("processed_frames") or 0)
    if min(width, height, length) <= 0:
        return None
    boxes = {}
    for obs in track.get("observations") or []:
        if not isinstance(obs, dict):
            continue
        i = obs.get("frame_idx")
        rect = obs.get("bbox_xyxy")
        if type(i) is not int or not 0 <= i < length or not isinstance(rect, (list, tuple)) or len(rect) != 4:
            continue
        if not all(type(v) in (float, int) and math.isfinite(v) for v in rect):
            continue
        x1, y1, x2, y2 = (max(0, min(limit, round(v))) for v, limit in zip(rect, (width, height, width, height)))
        if x2 > x1 and y2 > y1:
            boxes[i] = [i, x1, y1, x2, y2]
    if not boxes:
        return None
    # Legacy synthetic runs predate stitching. Never combine unrelated anonymous IDs.
    group = (identities.get("raw_to_stitched") or {}).get(key, key)
    if not isinstance(group, str) or mapping.get(group) != mapping[key] or group.partition(":")[0] != key.partition(":")[0]:
        group = key
    return {"stitched_key": group, "boxes": [boxes[i] for i in sorted(boxes)]}
