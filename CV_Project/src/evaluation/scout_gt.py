"""SCOUT MOT-format ground truth loader with window slicing, ignore-zone split, and clipping stats."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any


def _build_raw_to_clip(source_frame_ids: list[int] | None) -> dict[int, int] | None:
    if not source_frame_ids:
        return None
    return {int(raw_id): clip_idx for clip_idx, raw_id in enumerate(source_frame_ids)}


def load_scout_mot_gt(
    mot_path: str | Path,
    start_frame: int = 0,
    end_frame: int = 10**9,
    img_w: int = 1920,
    img_h: int = 1080,
    min_box_h: float = 0.0,
    source_frame_ids: list[int] | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Load SCOUT MOT annotations indexed by 0-based clip ``frame_idx``.

    SCOUT MOT row layout:
        ``frame_id, person_id, bb_left, bb_top, bb_width, bb_height, -1, x_world, y_world, z_world``
    """
    path = Path(mot_path)
    if not path.is_file():
        raise FileNotFoundError(f"MOT GT file not found: {path}")

    raw_to_clip = _build_raw_to_clip(source_frame_ids)
    gt_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            raw_f = int(float(parts[0]))
            if raw_to_clip is not None:
                if raw_f not in raw_to_clip:
                    continue
                clip_f = raw_to_clip[raw_f]
            else:
                if raw_f < start_frame or raw_f > end_frame:
                    continue
                clip_f = raw_f - start_frame

            pid = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            if w <= 0.0 or h <= 0.0:
                continue

            x1 = max(0.0, min(float(img_w - 1), x))
            y1 = max(0.0, min(float(img_h - 1), y))
            x2 = max(x1, min(float(img_w), x + w))
            y2 = max(y1, min(float(img_h), y + h))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 2.0 or bh < max(2.0, min_box_h):
                continue

            world_xyz = (
                (float(parts[7]), float(parts[8]), float(parts[9]))
                if len(parts) >= 10
                else (0.0, 0.0, 0.0)
            )
            gt_by_frame[clip_f].append(
                {
                    "gt_id": pid,
                    "raw_frame": raw_f,
                    "bbox_xyxy": (x1, y1, x2, y2),
                    "world_xyz": world_xyz,
                }
            )
    return dict(gt_by_frame)


def load_scout_mot_gt_with_ignore(
    gt_path: str | Path,
    start_frame: int = 0,
    end_frame: int = 10**9,
    ignore_below_h: float | None = 50.0,
    img_wh: tuple[int, int] = (1920, 1080),
    source_frame_ids: list[int] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    """Load SCOUT MOT annotations split into ``(gt_by_frame, ignore_by_frame)``.

    Regular GT: ``bw >= 2.0`` and ``bh >= max(2.0, ignore_below_h)``.
    Ignore GT : ``bw >= 2.0`` and ``2.0 <= bh < ignore_below_h`` (when ``ignore_below_h > 2.0``).
    """
    path = Path(gt_path)
    if not path.is_file():
        raise FileNotFoundError(f"MOT GT file not found: {path}")

    img_w, img_h = int(img_wh[0]), int(img_wh[1])
    raw_to_clip = _build_raw_to_clip(source_frame_ids)
    eff_thresh = float(ignore_below_h) if ignore_below_h is not None and ignore_below_h > 0.0 else 0.0

    gt_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    ignore_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            raw_f = int(float(parts[0]))
            if raw_to_clip is not None:
                if raw_f not in raw_to_clip:
                    continue
                clip_f = raw_to_clip[raw_f]
            else:
                if raw_f < start_frame or raw_f > end_frame:
                    continue
                clip_f = raw_f - start_frame

            pid = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            if w <= 0.0 or h <= 0.0:
                continue

            x1 = max(0.0, min(float(img_w - 1), x))
            y1 = max(0.0, min(float(img_h - 1), y))
            x2 = max(x1, min(float(img_w), x + w))
            y2 = max(y1, min(float(img_h), y + h))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 2.0 or bh < 2.0:
                continue

            world_xyz = (
                (float(parts[7]), float(parts[8]), float(parts[9]))
                if len(parts) >= 10
                else (0.0, 0.0, 0.0)
            )
            item = {
                "gt_id": pid,
                "raw_frame": raw_f,
                "bbox_xyxy": (x1, y1, x2, y2),
                "world_xyz": world_xyz,
            }
            if eff_thresh > 2.0 and bh < eff_thresh:
                item["is_ignore"] = True
                ignore_by_frame[clip_f].append(item)
            else:
                item["is_ignore"] = False
                gt_by_frame[clip_f].append(item)

    return dict(gt_by_frame), dict(ignore_by_frame)


def summarize_gt_clipping_stats(
    mot_path: str | Path,
    start_frame: int = 0,
    end_frame: int = 10**9,
    img_wh: tuple[int, int] = (1920, 1080),
    source_frame_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Summarize raw GT off-screen / boundary clipping rates without altering GT."""
    path = Path(mot_path)
    if not path.is_file():
        raise FileNotFoundError(f"MOT GT file not found: {path}")

    img_w, img_h = int(img_wh[0]), int(img_wh[1])
    raw_to_clip = _build_raw_to_clip(source_frame_ids)

    total_rows = 0
    neg_x = 0
    neg_y = 0
    oob_right = 0
    oob_bottom = 0
    any_clipped = 0
    fully_offscreen = 0
    dropped_tiny_after_clip = 0
    below_h50_after_clip = 0

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            raw_f = int(float(parts[0]))
            if raw_to_clip is not None:
                if raw_f not in raw_to_clip:
                    continue
            elif raw_f < start_frame or raw_f > end_frame:
                continue

            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            if w <= 0.0 or h <= 0.0:
                continue

            total_rows += 1
            c_nx = x < 0.0
            c_ny = y < 0.0
            c_rx = (x + w) > float(img_w)
            c_by = (y + h) > float(img_h)
            if c_nx:
                neg_x += 1
            if c_ny:
                neg_y += 1
            if c_rx:
                oob_right += 1
            if c_by:
                oob_bottom += 1
            if c_nx or c_ny or c_rx or c_by:
                any_clipped += 1

            x1 = max(0.0, min(float(img_w - 1), x))
            y1 = max(0.0, min(float(img_h - 1), y))
            x2 = max(x1, min(float(img_w), x + w))
            y2 = max(y1, min(float(img_h), y + h))
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0.0 or bh <= 0.0:
                fully_offscreen += 1
            if bw < 2.0 or bh < 2.0:
                dropped_tiny_after_clip += 1
            elif bh < 50.0:
                below_h50_after_clip += 1

    denom = max(1, total_rows)
    return {
        "total_rows": total_rows,
        "neg_x_rows": neg_x,
        "neg_y_rows": neg_y,
        "neg_y_ratio": round(neg_y / denom, 4),
        "oob_right_rows": oob_right,
        "oob_bottom_rows": oob_bottom,
        "any_clipped_rows": any_clipped,
        "any_clipped_ratio": round(any_clipped / denom, 4),
        "fully_offscreen_rows": fully_offscreen,
        "dropped_tiny_after_clip": dropped_tiny_after_clip,
        "below_h50_after_clip": below_h50_after_clip,
    }


def compute_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0
