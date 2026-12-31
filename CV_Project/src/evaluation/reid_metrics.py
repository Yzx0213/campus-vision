"""Cross-camera Person Re-ID retrieval metrics (Oracle GT-crop & End-to-End tracker tracklets)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from src.data_manager.schemas import CameraStreamSpec
from src.data_manager.video_loader import FrameSource
from src.evaluation.mtmct_metrics import map_tracklets_to_gt
from src.reid.osnet_extractor import (
    OSNetExtractor,
    VALID_POOLING_MODES,
    compute_crop_quality,
    pool_tracklet_embeddings,
)


def _sample_gt_crops(
    spec: CameraStreamSpec,
    gt_by_frame: dict[int, list[dict[str, Any]]],
    target_ids: set[int],
    max_crops_per_id: int = 8,
    min_box_h: float = 32.0,
    min_box_w: float = 16.0,
    use_real_timestamps: bool = True,
) -> dict[int, list[tuple[np.ndarray, float, float]]]:
    """Single sequential pass collecting evenly sampled GT crops + quality & conf per target ID."""
    frames_by_id: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] = defaultdict(list)
    for f_idx, items in gt_by_frame.items():
        for g in items:
            pid = int(g["gt_id"])
            if pid not in target_ids:
                continue
            x1, y1, x2, y2 = g["bbox_xyxy"]
            if (x2 - x1) >= min_box_w and (y2 - y1) >= min_box_h:
                conf = float(g.get("conf", 1.0))
                frames_by_id[pid].append((int(f_idx), (float(x1), float(y1), float(x2), float(y2)), conf))

    schedule: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] = defaultdict(list)
    for pid, records in frames_by_id.items():
        records.sort(key=lambda r: r[0])
        if len(records) <= max_crops_per_id:
            chosen = records
        else:
            idxs = np.linspace(0, len(records) - 1, num=max_crops_per_id)
            chosen = [records[i] for i in sorted({int(round(v)) for v in idxs})]
        for f_idx, bbox, conf in chosen:
            schedule[f_idx].append((pid, bbox, conf))

    if not schedule:
        return {}

    needed = set(schedule.keys())
    max_needed = max(needed)
    out: dict[int, list[tuple[np.ndarray, float, float]]] = defaultdict(list)

    with FrameSource.from_spec(spec, use_real_timestamps=use_real_timestamps) as src:
        limit = min(spec.max_frames, max_needed + 1) if spec.max_frames is not None else max_needed + 1
        for f_idx, _, frame in src.iter_frames(max_frames=limit):
            if f_idx not in needed:
                continue
            fh, fw = frame.shape[:2]
            for pid, (x1, y1, x2, y2), conf in schedule[f_idx]:
                bx1 = max(0, min(fw - 1, int(round(x1))))
                by1 = max(0, min(fh - 1, int(round(y1))))
                bx2 = max(bx1 + 1, min(fw, int(round(x2))))
                by2 = max(by1 + 1, min(fh, int(round(y2))))
                bw = bx2 - bx1
                bh = by2 - by1
                if bw < min_box_w or bh < min_box_h:
                    continue
                crop = frame[by1:by2, bx1:bx2].copy()
                if crop.size == 0:
                    continue
                quality = compute_crop_quality(
                    crop_bgr=crop,
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    frame_wh=(fw, fh),
                    det_conf=conf,
                )
                out[pid].append((crop, quality, conf))
    return dict(out)


def _compute_cmc_map(
    q_feats: np.ndarray,
    q_ids: np.ndarray,
    g_feats: np.ndarray,
    g_ids: np.ndarray,
) -> dict[str, Any]:
    if q_feats.size == 0 or g_feats.size == 0:
        return {"num_queries": 0, "num_gallery": int(g_feats.shape[0]) if g_feats.ndim == 2 else 0, "Rank-1": 0.0, "Rank-5": 0.0, "Rank-10": 0.0, "mAP": 0.0}

    sim = q_feats @ g_feats.T
    order = np.argsort(-sim, axis=1)
    n_q = q_feats.shape[0]
    r1 = r5 = r10 = 0
    aps: list[float] = []

    for i in range(n_q):
        ranked_ids = g_ids[order[i]]
        matches = (ranked_ids == q_ids[i]).astype(np.int32)
        n_pos = int(matches.sum())
        if n_pos == 0:
            continue
        if matches[:1].sum() > 0:
            r1 += 1
        if matches[:5].sum() > 0:
            r5 += 1
        if matches[:10].sum() > 0:
            r10 += 1
        cum = np.cumsum(matches)
        ranks = np.arange(1, len(matches) + 1)
        prec = cum / ranks
        ap = float((prec * matches).sum() / float(n_pos))
        aps.append(ap)

    denom = max(1, len(aps))
    return {
        "num_queries": len(aps),
        "num_gallery": int(g_feats.shape[0]),
        "Rank-1": round(r1 / denom, 4),
        "Rank-5": round(r5 / denom, 4),
        "Rank-10": round(r10 / denom, 4),
        "mAP": round(float(np.mean(aps)) if aps else 0.0, 4),
    }


def _aggregate_directional_cmc(a_to_b: dict[str, Any], b_to_a: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = ("Rank-1", "Rank-5", "Rank-10", "mAP")
    macro = {
        "num_queries": int(a_to_b.get("num_queries", 0) + b_to_a.get("num_queries", 0)),
        "num_gallery": round(0.5 * (a_to_b.get("num_gallery", 0) + b_to_a.get("num_gallery", 0)), 1),
    }
    qa = max(0, int(a_to_b.get("num_queries", 0)))
    qb = max(0, int(b_to_a.get("num_queries", 0)))
    q_tot = max(1, qa + qb)
    weighted = {
        "num_queries": qa + qb,
        "num_gallery": int(a_to_b.get("num_gallery", 0) + b_to_a.get("num_gallery", 0)),
    }
    for k in keys:
        va = float(a_to_b.get(k, 0.0))
        vb = float(b_to_a.get(k, 0.0))
        if qa > 0 and qb > 0:
            macro[k] = round(0.5 * (va + vb), 4)
        elif qa > 0:
            macro[k] = round(va, 4)
        else:
            macro[k] = round(vb, 4)
        weighted[k] = round((qa * va + qb * vb) / q_tot, 4)
    return macro, weighted


def evaluate_reid_retrieval(
    cam_a_spec: CameraStreamSpec,
    cam_b_spec: CameraStreamSpec,
    gt_a: dict[int, list[dict[str, Any]]],
    gt_b: dict[int, list[dict[str, Any]]],
    extractor: OSNetExtractor,
    max_crops_per_id: int = 8,
    min_box_h: float = 32.0,
    min_box_w: float = 16.0,
    pooling: str = "quality_weighted",
    flip_tta: bool = False,
    direction: str = "both",
    use_real_timestamps: bool = True,
) -> dict[str, Any]:
    """Evaluate Oracle GT-crop cross-camera OSNet Re-ID retrieval (A->B, B->A, and summary)."""
    assert cam_a_spec.camera_id != cam_b_spec.camera_id, (
        f"cam_query and cam_gallery must differ (got {cam_a_spec.camera_id})"
    )
    if pooling not in VALID_POOLING_MODES:
        raise ValueError(f"Unsupported pooling mode: {pooling}")
    if direction not in {"a_to_b", "b_to_a", "both"}:
        raise ValueError(f"Unsupported direction: {direction}")

    ids_a = {int(g["gt_id"]) for items in gt_a.values() for g in items}
    ids_b = {int(g["gt_id"]) for items in gt_b.values() for g in items}
    shared_ids = set(ids_a & ids_b)

    target_a = ids_a if direction in {"b_to_a", "both"} else shared_ids
    target_b = ids_b if direction in {"a_to_b", "both"} else shared_ids

    crops_a = _sample_gt_crops(
        cam_a_spec,
        gt_a,
        target_a,
        max_crops_per_id=max_crops_per_id,
        min_box_h=min_box_h,
        min_box_w=min_box_w,
        use_real_timestamps=use_real_timestamps,
    )
    crops_b = _sample_gt_crops(
        cam_b_spec,
        gt_b,
        target_b,
        max_crops_per_id=max_crops_per_id,
        min_box_h=min_box_h,
        min_box_w=min_box_w,
        use_real_timestamps=use_real_timestamps,
    )

    eval_ids = sorted(set(crops_a.keys()) & set(crops_b.keys()))
    if not eval_ids:
        return {
            "evaluation_type": "oracle_gt_crops",
            "cam_query": cam_a_spec.camera_id,
            "cam_gallery": cam_b_spec.camera_id,
            "direction": direction,
            "pooling": pooling,
            "flip_tta": bool(flip_tta),
            "shared_eval_ids": 0,
            "error": "No shared IDs with valid crops",
        }

    def _embed_dict(
        cd: dict[int, list[tuple[np.ndarray, float, float]]],
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        imgs: list[np.ndarray] = []
        quals: list[float] = []
        confs: list[float] = []
        slices: dict[int, tuple[int, int]] = {}
        cur = 0
        for pid in sorted(cd):
            items = cd[pid]
            if not items:
                continue
            for img, q, c in items:
                imgs.append(img)
                quals.append(q)
                confs.append(c)
            slices[pid] = (cur, cur + len(items))
            cur += len(items)
        feats = extractor.extract_crops(imgs, flip_tta=flip_tta)
        q_arr = np.asarray(quals, dtype=np.float32)
        c_arr = np.asarray(confs, dtype=np.float32)
        per_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pid, (s, e) in slices.items():
            per_id[pid] = (feats[s:e], q_arr[s:e], c_arr[s:e])
        return per_id

    by_id_a = _embed_dict(crops_a)
    by_id_b = _embed_dict(crops_b)

    def _eval_one_direction(
        q_cam: str,
        g_cam: str,
        q_dict: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
        g_dict: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        assert q_cam != g_cam, "Query and gallery cameras must be distinct"
        q_feats_sc = np.concatenate([q_dict[p][0] for p in eval_ids], axis=0)
        q_ids_sc = np.asarray([p for p in eval_ids for _ in range(q_dict[p][0].shape[0])], dtype=np.int32)

        g_all_ids = sorted(g_dict.keys())
        g_feats_sc = np.concatenate([g_dict[p][0] for p in g_all_ids], axis=0)
        g_ids_sc = np.asarray([p for p in g_all_ids for _ in range(g_dict[p][0].shape[0])], dtype=np.int32)
        single_crop = _compute_cmc_map(q_feats_sc, q_ids_sc, g_feats_sc, g_ids_sc)

        q_ids_arr = np.asarray(eval_ids, dtype=np.int32)
        g_ids_arr = np.asarray(g_all_ids, dtype=np.int32)

        def _pool_eval(mode: str) -> dict[str, Any]:
            q_mat = np.stack(
                [pool_tracklet_embeddings(q_dict[p][0], qualities=q_dict[p][1], confs=q_dict[p][2], mode=mode) for p in eval_ids],
                axis=0,
            )
            g_mat = np.stack(
                [pool_tracklet_embeddings(g_dict[p][0], qualities=g_dict[p][1], confs=g_dict[p][2], mode=mode) for p in g_all_ids],
                axis=0,
            )
            return _compute_cmc_map(q_mat, q_ids_arr, g_mat, g_ids_arr)

        tracklet_mean = _pool_eval("mean")
        tracklet_qw = _pool_eval("quality_weighted")
        tracklet_pooled = tracklet_mean if pooling == "mean" else (tracklet_qw if pooling == "quality_weighted" else _pool_eval(pooling))

        return {
            "cam_query": q_cam,
            "cam_gallery": g_cam,
            "shared_eval_ids": len(eval_ids),
            "gallery_total_ids": len(g_all_ids),
            "single_crop": single_crop,
            "tracklet_mean": tracklet_mean,
            "tracklet_quality_weighted": tracklet_qw,
            "tracklet_pooled": tracklet_pooled,
        }

    dir_ab = _eval_one_direction(cam_a_spec.camera_id, cam_b_spec.camera_id, by_id_a, by_id_b) if direction in {"a_to_b", "both"} else None
    dir_ba = _eval_one_direction(cam_b_spec.camera_id, cam_a_spec.camera_id, by_id_b, by_id_a) if direction in {"b_to_a", "both"} else None

    out: dict[str, Any] = {
        "evaluation_type": "oracle_gt_crops",
        "cam_query": cam_a_spec.camera_id,
        "cam_gallery": cam_b_spec.camera_id,
        "direction": direction,
        "pooling": pooling,
        "flip_tta": bool(flip_tta),
        "shared_eval_ids": len(eval_ids),
    }

    if direction == "both" and dir_ab is not None and dir_ba is not None:
        macro_avg: dict[str, Any] = {}
        weighted_avg: dict[str, Any] = {}
        for subkey in ("single_crop", "tracklet_mean", "tracklet_quality_weighted", "tracklet_pooled"):
            m, w = _aggregate_directional_cmc(dir_ab[subkey], dir_ba[subkey])
            macro_avg[subkey] = m
            weighted_avg[subkey] = w
        out["a_to_b"] = dir_ab
        out["b_to_a"] = dir_ba
        out["macro_avg"] = macro_avg
        out["weighted_avg"] = weighted_avg
        out["gallery_total_ids"] = dir_ab["gallery_total_ids"]
        for subkey in ("single_crop", "tracklet_mean", "tracklet_quality_weighted", "tracklet_pooled"):
            out[subkey] = macro_avg[subkey]
    else:
        chosen = dir_ab if dir_ab is not None else dir_ba
        assert chosen is not None
        out["gallery_total_ids"] = chosen["gallery_total_ids"]
        if dir_ab is not None:
            out["a_to_b"] = dir_ab
        if dir_ba is not None:
            out["b_to_a"] = dir_ba
        for subkey in ("single_crop", "tracklet_mean", "tracklet_quality_weighted", "tracklet_pooled"):
            out[subkey] = chosen[subkey]

    return out


def _get_trk_key_and_emb(trk: Any, embeddings_by_key: dict[str, np.ndarray] | None) -> tuple[str, np.ndarray | None]:
    if isinstance(trk, dict):
        tkey = str(trk["tracklet_key"])
        emb = embeddings_by_key.get(tkey) if embeddings_by_key is not None else trk.get("embedding")
    else:
        tkey = str(trk.tracklet_key)
        emb = embeddings_by_key.get(tkey) if (embeddings_by_key is not None and tkey in embeddings_by_key) else trk.embedding
    if emb is None:
        return tkey, None
    arr = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        return tkey, None
    return tkey, (arr / norm).astype(np.float32, copy=False)


def evaluate_e2e_reid_retrieval(
    tracklets_by_cam: dict[str, list[Any]],
    gt_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    embeddings_by_key: dict[str, np.ndarray] | None = None,
    cam_a: str | None = None,
    cam_b: str | None = None,
    direction: str = "both",
    iou_thresh: float = 0.50,
    min_match_ratio: float = 0.30,
) -> dict[str, Any]:
    """Evaluate End-to-End Re-ID retrieval on predicted tracker tracklets (separate from Oracle GT-crops)."""
    if direction not in {"a_to_b", "b_to_a", "both"}:
        raise ValueError(f"Unsupported direction: {direction}")

    cams = sorted(gt_by_cam.keys())
    ca = cam_a or (cams[0] if len(cams) >= 1 else "")
    cb = cam_b or (cams[1] if len(cams) >= 2 else "")
    assert ca and cb and ca != cb, f"Distinct cam_a and cam_b required (got {ca!r}, {cb!r})"

    sub_trks = {ca: list(tracklets_by_cam.get(ca) or []), cb: list(tracklets_by_cam.get(cb) or [])}
    sub_gt = {ca: gt_by_cam.get(ca, {}), cb: gt_by_cam.get(cb, {})}
    key_to_gt = map_tracklets_to_gt(sub_trks, sub_gt, iou_thresh=iou_thresh, min_match_ratio=min_match_ratio)

    emb_records_by_cam: dict[str, list[tuple[str, int | None, np.ndarray]]] = {}
    skipped_no_emb: dict[str, int] = {}
    for cid in (ca, cb):
        recs: list[tuple[str, int | None, np.ndarray]] = []
        miss = 0
        for trk in sub_trks[cid]:
            tkey, emb = _get_trk_key_and_emb(trk, embeddings_by_key)
            if emb is None:
                miss += 1
                continue
            recs.append((tkey, key_to_gt.get(tkey), emb))
        emb_records_by_cam[cid] = recs
        skipped_no_emb[cid] = miss

    ids_a = {gid for _, gid, _ in emb_records_by_cam[ca] if gid is not None}
    ids_b = {gid for _, gid, _ in emb_records_by_cam[cb] if gid is not None}
    shared_eval_ids = sorted(ids_a & ids_b)
    shared_set = set(shared_eval_ids)

    def _eval_dir(q_cam: str, g_cam: str) -> dict[str, Any]:
        assert q_cam != g_cam, "Query and gallery cameras must differ"
        q_recs = [(tk, gid, emb) for tk, gid, emb in emb_records_by_cam[q_cam] if gid is not None and gid in shared_set]
        g_recs = emb_records_by_cam[g_cam]

        if not q_recs or not g_recs:
            return {
                "cam_query": q_cam,
                "cam_gallery": g_cam,
                "shared_eval_ids": len(shared_eval_ids),
                "num_queries": 0,
                "num_gallery": len(g_recs),
                "num_distractors": sum(1 for _, gid, _ in g_recs if gid is None or gid not in shared_set),
                "num_unmapped_distractors": sum(1 for _, gid, _ in g_recs if gid is None),
                "Rank-1": 0.0,
                "Rank-5": 0.0,
                "Rank-10": 0.0,
                "mAP": 0.0,
            }

        q_feats = np.stack([emb for _, _, emb in q_recs], axis=0)
        q_ids = np.asarray([int(gid) for _, gid, _ in q_recs if gid is not None], dtype=np.int32)

        g_feats = np.stack([emb for _, _, emb in g_recs], axis=0)
        g_id_list: list[int] = []
        neg_id = -1
        unmapped_distractors = 0
        non_shared_distractors = 0
        for _, gid, _ in g_recs:
            if gid is None:
                g_id_list.append(neg_id)
                neg_id -= 1
                unmapped_distractors += 1
                non_shared_distractors += 1
            else:
                g_id_list.append(int(gid))
                if gid not in shared_set:
                    non_shared_distractors += 1
        g_ids = np.asarray(g_id_list, dtype=np.int32)

        cmc = _compute_cmc_map(q_feats, q_ids, g_feats, g_ids)
        return {
            "cam_query": q_cam,
            "cam_gallery": g_cam,
            "shared_eval_ids": len(shared_eval_ids),
            "num_queries": cmc["num_queries"],
            "num_gallery": cmc["num_gallery"],
            "num_distractors": non_shared_distractors,
            "num_unmapped_distractors": unmapped_distractors,
            "Rank-1": cmc["Rank-1"],
            "Rank-5": cmc["Rank-5"],
            "Rank-10": cmc["Rank-10"],
            "mAP": cmc["mAP"],
        }

    dir_ab = _eval_dir(ca, cb) if direction in {"a_to_b", "both"} else None
    dir_ba = _eval_dir(cb, ca) if direction in {"b_to_a", "both"} else None

    out: dict[str, Any] = {
        "evaluation_type": "end_to_end_tracker_tracklets",
        "cam_a": ca,
        "cam_b": cb,
        "direction": direction,
        "shared_eval_ids": len(shared_eval_ids),
        "skipped_no_embedding": skipped_no_emb,
    }
    if direction == "both" and dir_ab is not None and dir_ba is not None:
        macro, weighted = _aggregate_directional_cmc(dir_ab, dir_ba)
        out["a_to_b"] = dir_ab
        out["b_to_a"] = dir_ba
        out["macro_avg"] = macro
        out["weighted_avg"] = weighted
        out["num_queries"] = macro["num_queries"]
        out["num_gallery"] = macro["num_gallery"]
        out["num_distractors"] = int(dir_ab["num_distractors"] + dir_ba["num_distractors"])
        out["num_unmapped_distractors"] = int(dir_ab["num_unmapped_distractors"] + dir_ba["num_unmapped_distractors"])
        for k in ("Rank-1", "Rank-5", "Rank-10", "mAP"):
            out[k] = macro[k]
    else:
        chosen = dir_ab if dir_ab is not None else dir_ba
        assert chosen is not None
        if dir_ab is not None:
            out["a_to_b"] = dir_ab
        if dir_ba is not None:
            out["b_to_a"] = dir_ba
        for k in ("num_queries", "num_gallery", "num_distractors", "num_unmapped_distractors", "Rank-1", "Rank-5", "Rank-10", "mAP"):
            out[k] = chosen[k]
    return out
