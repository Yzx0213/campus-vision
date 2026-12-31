"""COCO-style detection metrics: AP@0.5, mAP@0.5:0.95, Precision, Recall, and F1 with ignore-zone support."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.scout_gt import compute_iou_xyxy


def _compute_ap_at_iou(
    preds_sorted: list[tuple[int, float, tuple[float, float, float, float]]],
    gt_by_frame: dict[int, list[dict[str, Any]]],
    total_gt: int,
    iou_thresh: float,
    ignore_by_frame: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[float, int, int, int, int]:
    """Compute all-point interpolated AP at a single IoU threshold plus TP/FP/FN/Ignored.

    Per frame, each prediction (already sorted descending by confidence) first attempts
    to greedily match an unmatched regular GT box (``IoU >= iou_thresh``). If none matches,
    it is checked against ``ignore_by_frame[f_idx]``; any prediction with ``IoU >= iou_thresh``
    against an ignore box is skipped (neither TP nor FP) and excluded from PR & counts.
    """
    if total_gt == 0:
        fp_no_gt = 0
        ignored_no_gt = 0
        for f_idx, _, p_box in preds_sorted:
            ignores = ignore_by_frame.get(f_idx) if ignore_by_frame else None
            if ignores and any(compute_iou_xyxy(p_box, ig["bbox_xyxy"]) >= iou_thresh for ig in ignores):
                ignored_no_gt += 1
            else:
                fp_no_gt += 1
        return 0.0, 0, fp_no_gt, 0, ignored_no_gt

    if not preds_sorted:
        return 0.0, 0, 0, total_gt, 0

    matched: dict[int, set[int]] = {f: set() for f in gt_by_frame}
    tp_list: list[float] = []
    fp_list: list[float] = []
    ignored_count = 0

    for f_idx, _, p_box in preds_sorted:
        gts = gt_by_frame.get(f_idx)
        best_iou = 0.0
        best_j = -1
        if gts:
            for j, g in enumerate(gts):
                if j in matched[f_idx]:
                    continue
                iou = compute_iou_xyxy(p_box, g["bbox_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

        if best_j >= 0 and best_iou >= iou_thresh:
            matched[f_idx].add(best_j)
            tp_list.append(1.0)
            fp_list.append(0.0)
            continue

        ignores = ignore_by_frame.get(f_idx) if ignore_by_frame else None
        if ignores and any(compute_iou_xyxy(p_box, ig["bbox_xyxy"]) >= iou_thresh for ig in ignores):
            ignored_count += 1
            continue

        tp_list.append(0.0)
        fp_list.append(1.0)

    if not tp_list:
        return 0.0, 0, 0, total_gt, ignored_count

    tp = np.asarray(tp_list, dtype=np.float64)
    fp = np.asarray(fp_list, dtype=np.float64)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # All-point monotonic envelope interpolation (VOC2010+/COCO style)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(mpre.size - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))

    tp_total = int(tp.sum())
    fp_total = int(fp.sum())
    fn_total = max(0, total_gt - tp_total)
    return ap, tp_total, fp_total, fn_total, ignored_count


def evaluate_detection_map(
    preds_by_frame: dict[int, list[tuple[tuple[float, float, float, float], float]]],
    gt_by_frame: dict[int, list[dict[str, Any]]],
    op_conf_thresh: float = 0.35,
    iou_thresholds: list[float] | None = None,
    ignore_by_frame: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate single-class person detector predictions against MOT ground truth."""
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]

    total_gt = sum(len(v) for v in gt_by_frame.values())
    total_ignore = sum(len(v) for v in ignore_by_frame.values()) if ignore_by_frame else 0

    flat_preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for f_idx, items in preds_by_frame.items():
        for bbox, conf in items:
            flat_preds.append((int(f_idx), float(conf), bbox))
    flat_preds.sort(key=lambda x: x[1], reverse=True)

    ap_by_iou: dict[str, float] = {}
    ignored_at_50_curve = 0
    for thr in iou_thresholds:
        ap, _, _, _, ign = _compute_ap_at_iou(
            flat_preds,
            gt_by_frame,
            total_gt,
            thr,
            ignore_by_frame=ignore_by_frame,
        )
        ap_by_iou[f"{thr:.2f}"] = round(ap, 5)
        if abs(thr - 0.50) < 1e-6:
            ignored_at_50_curve = ign

    op_preds = [p for p in flat_preds if p[1] >= op_conf_thresh]
    _, tp50, fp50, fn50, ignored_op50 = _compute_ap_at_iou(
        op_preds,
        gt_by_frame,
        total_gt,
        0.50,
        ignore_by_frame=ignore_by_frame,
    )
    prec50 = tp50 / max(1, tp50 + fp50)
    rec50 = tp50 / max(1, tp50 + fn50)
    f1_50 = 2 * prec50 * rec50 / max(1e-12, prec50 + rec50)

    map50 = ap_by_iou.get("0.50", float(np.mean(list(ap_by_iou.values()))))
    map50_95 = float(np.mean(list(ap_by_iou.values()))) if ap_by_iou else 0.0

    return {
        "total_gt_boxes": total_gt,
        "total_ignore_boxes": total_ignore,
        "total_pred_boxes": len(flat_preds),
        "op_conf_thresh": op_conf_thresh,
        "mAP@0.5": round(map50, 4),
        "mAP@0.5:0.95": round(map50_95, 4),
        "precision@0.5": round(prec50, 4),
        "recall@0.5": round(rec50, 4),
        "f1@0.5": round(f1_50, 4),
        "tp@0.5": tp50,
        "fp@0.5": fp50,
        "fn@0.5": fn50,
        "ignored_preds_curve@0.5": ignored_at_50_curve,
        "ignored_preds_op@0.5": ignored_op50,
        "ap_by_iou": ap_by_iou,
    }
