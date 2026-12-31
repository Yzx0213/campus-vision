"""Class-0 detections only. Match across scales before single-class suppression."""
from src.data_manager.schemas import Detection
from src.evaluation.scout_gt import compute_iou_xyxy as iou


def fuse_people(low, high, threshold=0.50):
    """Pair each high-resolution box once. Limit the influence of lone coarse boxes."""
    unused = set(range(len(low)))
    pool = []
    for h in sorted(high, key=lambda d: -d.conf):
        overlap, idx = max(((iou(h.bbox_xyxy, low[i].bbox_xyxy), i)
                            for i in unused), default=(0., -1))
        if overlap < threshold:
            pool.append(h)
            continue
        unused.remove(idx)
        l = low[idx]
        # Extra weight on precise small-person localization at the higher resolution.
        a, b = 1.5 * h.conf, l.conf
        box = tuple((a*x+b*y)/max(a+b, 1e-9) for x, y in zip(h.bbox_xyxy, l.bbox_xyxy))
        score = 0.6 * max(h.conf, l.conf) + 0.4 * min(h.conf, l.conf)
        pool.append(Detection(box, score, 0))
    pool.extend(Detection(low[i].bbox_xyxy, .8 * low[i].conf, 0) for i in sorted(unused))
    kept = []
    for det in sorted(pool, key=lambda d: -d.conf):
        if all(iou(det.bbox_xyxy, k.bbox_xyxy) <= threshold for k in kept):
            kept.append(det)
    return kept
