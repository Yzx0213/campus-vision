"""Single-camera MOT metrics via motmetrics (MOTA, IDF1, IDP, IDR, IDSW, FM, MT, ML)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# Compatibility shim for motmetrics 1.4.0 on NumPy 2.x
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # type: ignore[attr-defined]

import motmetrics as mm  # noqa: E402

from src.evaluation.scout_gt import compute_iou_xyxy  # noqa: E402


def _xyxy_to_tlwh(bbox: tuple[float, float, float, float]) -> list[float]:
    x1, y1, x2, y2 = bbox
    return [float(x1), float(y1), max(0.0, float(x2 - x1)), max(0.0, float(y2 - y1))]


def _filter_preds_against_ignore(
    gts: list[dict[str, Any]],
    preds: list[tuple[int, list[float], tuple[float, float, float, float]]],
    ignores: list[dict[str, Any]],
    iou_thresh: float,
) -> tuple[list[tuple[int, list[float], tuple[float, float, float, float]]], int]:
    """Match predictions to regular GT first; filter unmatched preds hitting ignore boxes."""
    if not preds or not ignores:
        return preds, 0

    matched_preds: set[int] = set()
    if gts:
        # Greedily pair highest-IoU (gt, pred) >= iou_thresh so valid tracks are protected
        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(gts):
            g_box = g["bbox_xyxy"]
            for pi, (_, _, p_box) in enumerate(preds):
                iou = compute_iou_xyxy(p_box, g_box)
                if iou >= iou_thresh:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda item: item[0], reverse=True)
        used_g: set[int] = set()
        for _, gi, pi in pairs:
            if gi in used_g or pi in matched_preds:
                continue
            used_g.add(gi)
            matched_preds.add(pi)

    kept: list[tuple[int, list[float], tuple[float, float, float, float]]] = []
    ignored_count = 0
    for pi, pred in enumerate(preds):
        if pi in matched_preds:
            kept.append(pred)
            continue
        p_box = pred[2]
        if any(compute_iou_xyxy(p_box, ig["bbox_xyxy"]) >= iou_thresh for ig in ignores):
            ignored_count += 1
            continue
        kept.append(pred)
    return kept, ignored_count


def evaluate_single_cam_mot(
    tracks_json_path: str | Path,
    gt_by_frame: dict[int, list[dict[str, Any]]],
    num_frames: int | None = None,
    iou_thresh: float = 0.50,
    ignore_by_frame: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate single-camera tracker JSON output against SCOUT MOT ground truth."""
    payload = json.loads(Path(tracks_json_path).read_text(encoding="utf-8"))
    tracklets = payload.get("tracklets") or []
    stats = payload.get("stats") or {}

    preds_by_frame: dict[int, list[tuple[int, list[float], tuple[float, float, float, float]]]] = defaultdict(list)
    for trk in tracklets:
        tid = int(trk["local_track_id"])
        for obs in trk.get("observations") or []:
            f_idx = int(obs["frame_idx"])
            xyxy = tuple(float(v) for v in obs["bbox_xyxy"])
            preds_by_frame[f_idx].append((tid, _xyxy_to_tlwh(xyxy), xyxy))  # type: ignore[arg-type]

    max_f = max(
        [int(num_frames) - 1] if num_frames is not None and num_frames > 0 else [0],
        default=0,
    )
    if preds_by_frame:
        max_f = max(max_f, max(preds_by_frame))
    if gt_by_frame:
        max_f = max(max_f, max(gt_by_frame))
    if num_frames is not None and num_frames > 0:
        frame_range = list(range(int(num_frames)))
    else:
        frame_range = list(range(max_f + 1))

    acc = mm.MOTAccumulator(auto_id=True)
    max_iou_dist = 1.0 - float(iou_thresh)
    ignored_obs = 0

    for f_idx in frame_range:
        gts = gt_by_frame.get(f_idx) or []
        preds = preds_by_frame.get(f_idx) or []
        if ignore_by_frame is not None:
            ignores = ignore_by_frame.get(f_idx) or []
            if ignores and preds:
                preds, ign = _filter_preds_against_ignore(gts, preds, ignores, iou_thresh)
                ignored_obs += ign

        gt_ids = [int(g["gt_id"]) for g in gts]
        pred_ids = [int(p[0]) for p in preds]

        # Always register every frame (including empty frames) so num_frames == exact clip length
        if not gt_ids and not pred_ids:
            acc.update([], [], np.empty((0, 0)))
            continue
        if not gt_ids:
            acc.update([], pred_ids, np.empty((0, len(pred_ids))))
            continue
        if not pred_ids:
            acc.update(gt_ids, [], np.empty((len(gt_ids), 0)))
            continue

        gt_boxes = np.asarray([_xyxy_to_tlwh(g["bbox_xyxy"]) for g in gts], dtype=np.float64)
        pred_boxes = np.asarray([p[1] for p in preds], dtype=np.float64)
        dist = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=max_iou_dist)
        acc.update(gt_ids, pred_ids, dist)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames",
            "mota",
            "motp",
            "idf1",
            "idp",
            "idr",
            "precision",
            "recall",
            "num_false_positives",
            "num_misses",
            "num_switches",
            "num_fragmentations",
            "mostly_tracked",
            "mostly_lost",
            "num_unique_objects",
        ],
        name=str(stats.get("camera_id", "cam")),
    )
    row = summary.iloc[0]

    def _safe_float(val: Any) -> float:
        f = float(val)
        return 0.0 if np.isnan(f) or np.isinf(f) else f

    return {
        "camera_id": stats.get("camera_id", "cam"),
        "num_frames": int(_safe_float(row["num_frames"])),
        "num_gt_ids": int(_safe_float(row["num_unique_objects"])),
        "num_pred_tracks": len(tracklets),
        "MOTA": round(_safe_float(row["mota"]), 4),
        "MOTP": round(_safe_float(row["motp"]), 4),
        "IDF1": round(_safe_float(row["idf1"]), 4),
        "IDP": round(_safe_float(row["idp"]), 4),
        "IDR": round(_safe_float(row["idr"]), 4),
        "precision": round(_safe_float(row["precision"]), 4),
        "recall": round(_safe_float(row["recall"]), 4),
        "FP": int(_safe_float(row["num_false_positives"])),
        "FN": int(_safe_float(row["num_misses"])),
        "IDSW": int(_safe_float(row["num_switches"])),
        "FM": int(_safe_float(row["num_fragmentations"])),
        "MT": int(_safe_float(row["mostly_tracked"])),
        "ML": int(_safe_float(row["mostly_lost"])),
        "ignored_obs": int(ignored_obs),
    }
