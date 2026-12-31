"""Cross-camera MTMCT evaluation (edge-level Link P/R/F1, Global IDF1, error breakdown) & diagnostics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from src.evaluation.mot_metrics import _filter_preds_against_ignore, _xyxy_to_tlwh, evaluate_single_cam_mot
from src.evaluation.scout_gt import compute_iou_xyxy
from src.utils.paths import resolve_project_root


def load_gt_cross_cam_reliability(provenance_path: str | Path | None = None) -> bool:
    """Read ``gt_cross_cam_id_reliable`` from ``experiments/logs/scout_gt_provenance.json``."""
    if provenance_path is not None:
        path = Path(provenance_path)
    else:
        path = resolve_project_root() / "experiments" / "logs" / "scout_gt_provenance.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(payload.get("gt_cross_cam_id_reliable", False))
    except Exception:
        return False


def _get_trk_key(trk: Any) -> str:
    if isinstance(trk, dict):
        return str(trk["tracklet_key"])
    return str(trk.tracklet_key)


def _get_trk_observations(trk: Any) -> list[dict[str, Any]]:
    if isinstance(trk, dict):
        return list(trk.get("observations") or [])
    return [
        {
            "frame_idx": int(o.frame_idx),
            "bbox_xyxy": tuple(float(v) for v in o.bbox_xyxy),
            "conf": float(o.conf),
        }
        for o in (trk.observations or [])
    ]


def map_tracklets_to_gt(
    tracklets_by_cam: dict[str, list[Any]],
    gt_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    iou_thresh: float = 0.50,
    min_match_ratio: float = 0.30,
) -> dict[str, int | None]:
    """Assign each predicted tracklet to its dominant SCOUT global ``person_id``."""
    mapping: dict[str, int | None] = {}
    for cam_id, trks in tracklets_by_cam.items():
        gt_frames = gt_by_cam.get(cam_id, {})
        for trk in trks:
            tkey = _get_trk_key(trk)
            obs_list = _get_trk_observations(trk)
            if not obs_list:
                mapping[tkey] = None
                continue
            votes: Counter[int] = Counter()
            for obs in obs_list:
                f_idx = int(obs["frame_idx"])
                p_box = tuple(float(v) for v in obs["bbox_xyxy"])
                gts = gt_frames.get(f_idx) or []
                best_iou = 0.0
                best_pid = None
                for g in gts:
                    iou = compute_iou_xyxy(p_box, g["bbox_xyxy"])  # type: ignore[arg-type]
                    if iou > best_iou:
                        best_iou = iou
                        best_pid = int(g["gt_id"])
                if best_pid is not None and best_iou >= iou_thresh:
                    votes[best_pid] += 1
            if not votes:
                mapping[tkey] = None
                continue
            dom_pid, dom_cnt = votes.most_common(1)[0]
            mapping[tkey] = dom_pid if (dom_cnt / max(1, len(obs_list))) >= min_match_ratio else None
    return mapping


def _load_crop(
    crop_src: Any,
    size_wh: tuple[int, int] = (96, 192),
) -> Image.Image:
    w, h = size_wh
    if isinstance(crop_src, Image.Image):
        return crop_src.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    if isinstance(crop_src, np.ndarray) and crop_src.size > 0:
        arr = crop_src
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, ::-1]  # BGR -> RGB
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    if isinstance(crop_src, (str, Path)) and str(crop_src) and Path(crop_src).is_file():
        try:
            with Image.open(crop_src) as im:
                return im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        except Exception:
            pass
    img = Image.new("RGB", (w, h), (35, 42, 56))
    d = ImageDraw.Draw(img)
    d.text((12, h // 2 - 8), "No Crop", fill=(160, 174, 192))
    return img


def export_error_cases_sheet(
    fp_cases: list[dict[str, Any]],
    fn_cases: list[dict[str, Any]],
    out_path: str | Path,
    title: str,
) -> str | None:
    """Render up to 4 False Positive and 4 False Negative cross-camera error cases."""
    fps = fp_cases[:4]
    fns = fn_cases[:4]
    rows = [("FP", c) for c in fps] + [("FN", c) for c in fns]
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    if not rows:
        canvas = Image.new("RGB", (680, 140), (18, 22, 30))
        d = ImageDraw.Draw(canvas)
        d.text((24, 58), f"{title} - No FP/FN errors!", fill=(52, 211, 153), font=font)
        canvas.save(dest)
        return str(dest)

    cw, ch = 96, 192
    row_h = ch + 56
    W = 860
    H = 52 + len(rows) * row_h + 20
    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    d = ImageDraw.Draw(canvas)
    d.text(
        (20, 18),
        f"{title} | FP={len(fp_cases)} (show {len(fps)}) | FN={len(fn_cases)} (show {len(fns)})",
        fill=(241, 245, 249),
        font=font,
    )

    for idx, (kind, case) in enumerate(rows):
        y0 = 52 + idx * row_h
        border = (251, 113, 133) if kind == "FP" else (251, 191, 36)
        d.rounded_rectangle((20, y0, W - 20, y0 + row_h - 10), radius=8, fill=(30, 41, 59), outline=border, width=2)
        im_a = _load_crop(case.get("crop_a_img") if case.get("crop_a_img") is not None else case.get("crop_a"), (cw, ch))
        im_b = _load_crop(case.get("crop_b_img") if case.get("crop_b_img") is not None else case.get("crop_b"), (cw, ch))
        canvas.paste(im_a, (36, y0 + 24))
        canvas.paste(im_b, (W - 36 - cw, y0 + 24))

        d.text((36, y0 + 6), f"{case['key_a']} (GT={case['gt_a']})", fill=(148, 163, 184), font=font)
        d.text((W - 36 - cw - 20, y0 + 6), f"{case['key_b']} (GT={case['gt_b']})", fill=(148, 163, 184), font=font)

        mid_x = 160
        tag_text = "FALSE POSITIVE (Wrong Match)" if kind == "FP" else "FALSE NEGATIVE (Missed Match)"
        d.text((mid_x, y0 + 36), tag_text, fill=border, font=font)
        d.text(
            (mid_x, y0 + 68),
            f"cosine_sim : {case.get('cosine_sim', 0.0):.4f} (thresh={case.get('thresh', 0.0):.2f})",
            fill=(241, 245, 249),
            font=font,
        )
        d.text(
            (mid_x, y0 + 94),
            f"dt_sec     : {case.get('dt_sec', 0.0):.2f}s | overlap={case.get('overlap', False)}",
            fill=(186, 230, 253),
            font=font,
        )
        d.text((mid_x, y0 + 120), f"reason     : {case.get('reason', 'unknown')}", fill=(253, 224, 71), font=font)

    canvas.save(dest)
    return str(dest)


def compute_global_idf1(
    gt_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    tracklets_by_cam: dict[str, list[dict[str, Any]]],
    tracklet_to_anon: dict[str, str],
    iou_thresh: float = 0.50,
    ignore_by_cam: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Compute Global IDF1/IDP/IDR via explicit global-ID bipartite frame-level matching."""
    pred_by_cf: dict[tuple[str, int], list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
    for cam_id, trks in tracklets_by_cam.items():
        for trk in trks:
            tkey = str(trk["tracklet_key"])
            anon_id = str(tracklet_to_anon.get(tkey, tkey))
            for obs in trk.get("observations") or []:
                f_idx = int(obs["frame_idx"])
                xyxy = tuple(float(v) for v in obs["bbox_xyxy"])
                pred_by_cf[(cam_id, f_idx)].append((anon_id, xyxy))  # type: ignore[arg-type]

    gt_obs_counts: Counter[int] = Counter()
    pred_obs_counts: Counter[str] = Counter()
    overlap_counts: Counter[tuple[int, str]] = Counter()

    all_cams = sorted(set(gt_by_cam.keys()) | set(tracklets_by_cam.keys()))
    for cam_id in all_cams:
        gframes = gt_by_cam.get(cam_id, {})
        ig_frames = ignore_by_cam.get(cam_id, {}) if ignore_by_cam else {}
        pred_frames = {fi for (ci, fi) in pred_by_cf if ci == cam_id}
        all_frames = sorted(set(gframes.keys()) | pred_frames)

        for fi in all_frames:
            gts = gframes.get(fi) or []
            raw_preds = pred_by_cf.get((cam_id, fi)) or []
            if ig_frames and raw_preds:
                ignores = ig_frames.get(fi) or []
                if ignores:
                    wrapped = [(idx, _xyxy_to_tlwh(box), box) for idx, (_, box) in enumerate(raw_preds)]
                    kept_wrapped, _ = _filter_preds_against_ignore(gts, wrapped, ignores, iou_thresh)
                    preds = [(raw_preds[idx][0], box) for idx, _, box in kept_wrapped]
                else:
                    preds = raw_preds
            else:
                preds = raw_preds

            for g in gts:
                gt_obs_counts[int(g["gt_id"])] += 1
            for aid, _ in preds:
                pred_obs_counts[aid] += 1

            if not gts or not preds:
                continue

            matched_pairs_in_frame: set[tuple[int, str]] = set()
            for g in gts:
                gid = int(g["gt_id"])
                gbox = g["bbox_xyxy"]
                for aid, pbox in preds:
                    if (gid, aid) in matched_pairs_in_frame:
                        continue
                    if compute_iou_xyxy(gbox, pbox) >= iou_thresh:
                        matched_pairs_in_frame.add((gid, aid))
                        overlap_counts[(gid, aid)] += 1

    total_gt_obs = int(sum(gt_obs_counts.values()))
    total_pred_obs = int(sum(pred_obs_counts.values()))

    gt_ids_list = sorted(gt_obs_counts.keys())
    anon_ids_list = sorted(pred_obs_counts.keys())

    idtp = 0
    if gt_ids_list and anon_ids_list and overlap_counts:
        g_idx = {g: i for i, g in enumerate(gt_ids_list)}
        a_idx = {a: j for j, a in enumerate(anon_ids_list)}
        cost = np.zeros((len(gt_ids_list), len(anon_ids_list)), dtype=np.float64)
        for (gid, aid), cnt in overlap_counts.items():
            cost[g_idx[gid], a_idx[aid]] = -float(cnt)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            val = -cost[r, c]
            if val > 0.0:
                idtp += int(round(val))

    idfp = max(0, total_pred_obs - idtp)
    idfn = max(0, total_gt_obs - idtp)
    idp = idtp / max(1, total_pred_obs)
    idr = idtp / max(1, total_gt_obs)
    idf1 = (2.0 * idtp) / max(1, total_gt_obs + total_pred_obs)

    return {
        "global_IDF1": round(idf1, 4),
        "global_IDP": round(idp, 4),
        "global_IDR": round(idr, 4),
        "IDTP": idtp,
        "IDFP": idfp,
        "IDFN": idfn,
        "total_gt_obs": total_gt_obs,
        "total_pred_obs": total_pred_obs,
    }


def evaluate_cross_camera(
    run_dir: str | Path,
    gt_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    sim_thresh: float = 0.65,
    iou_thresh: float = 0.50,
    error_sheet_out: str | Path | None = None,
    scenario_title: str = "SCOUT Cross-Camera",
    ignore_by_cam: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    gt_cross_cam_id_reliable: bool | None = None,
    provenance_path: str | Path | None = None,
    ephemeral_crops: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate edge-level cross-camera association, Global IDF1, and identity error breakdown."""
    reliable = (
        bool(gt_cross_cam_id_reliable)
        if gt_cross_cam_id_reliable is not None
        else load_gt_cross_cam_reliability(provenance_path)
    )
    metric_tier = "authoritative" if reliable else "proxy_diagnostic"

    rdir = Path(run_dir)
    p1 = rdir / "phase1_tracking"
    p2 = rdir / "phase2_association"
    gid_data = json.loads((p2 / "global_identities.json").read_text(encoding="utf-8"))
    links = gid_data.get("links") or []
    identities = gid_data.get("identities") or []
    tracklet_to_anon = gid_data.get("tracklet_to_anon") or {}

    tracklets_by_cam: dict[str, list[dict[str, Any]]] = {}
    trk_by_key: dict[str, dict[str, Any]] = {}
    per_cam_mot: dict[str, dict[str, Any]] = {}
    cam_keys = sorted(gt_by_cam.keys())

    for cam_id in cam_keys:
        tf = p1 / f"tracks_{cam_id}.json"
        if not tf.is_file():
            tracklets_by_cam[cam_id] = []
            continue
        payload = json.loads(tf.read_text(encoding="utf-8"))
        trks = payload.get("tracklets") or []
        stats = payload.get("stats") or {}
        tracklets_by_cam[cam_id] = trks
        for t in trks:
            trk_by_key[t["tracklet_key"]] = t
        n_frames = stats.get("processed_frames")
        per_cam_mot[cam_id] = evaluate_single_cam_mot(
            tf,
            gt_by_cam[cam_id],
            num_frames=int(n_frames) if n_frames is not None else None,
            iou_thresh=iou_thresh,
            ignore_by_frame=ignore_by_cam.get(cam_id) if ignore_by_cam else None,
        )

    key_to_gt = map_tracklets_to_gt(tracklets_by_cam, gt_by_cam, iou_thresh=iou_thresh)

    # Load similarity matrix for FN root-cause diagnosis
    sim_map: dict[tuple[str, str], float] = {}
    npz_file = p2 / "tracklet_embeddings.npz"
    if npz_file.is_file():
        with np.load(npz_file, allow_pickle=False) as npz:
            keys = [str(k) for k in npz["tracklet_keys"].tolist()]
            mat = npz["similarity_matrix"]
            for i, ki in enumerate(keys):
                for j, kj in enumerate(keys):
                    sim_map[(ki, kj)] = float(mat[i, j])

    def _resolve_crop(t_key: str) -> Any:
        if ephemeral_crops and t_key in ephemeral_crops:
            return ephemeral_crops[t_key]
        trk = trk_by_key.get(t_key) or {}
        bp = trk.get("best_crop_path")
        if bp and Path(bp).is_file():
            return bp
        if ":" in t_key:
            cam, tid_str = t_key.split(":", 1)
            fallback = p2 / "crops" / f"{cam}_{tid_str}.png"
            if fallback.is_file():
                return str(fallback)
        return None

    # Edge-level predicted links evaluation (deduplicated per (cam_u, cam_v, gt_id))
    tp_edges: set[tuple[str, str, int]] = set()
    duplicate_tp_links = 0
    wrong_fp_links = 0
    fp_cases: list[dict[str, Any]] = []
    linked_pairs: set[tuple[str, str]] = set()

    for lnk in links:
        sk, dk = str(lnk["src_key"]), str(lnk["dst_key"])
        linked_pairs.add((sk, dk))
        linked_pairs.add((dk, sk))
        ca = sk.split(":")[0]
        cb = dk.split(":")[0]
        cu, cv = (ca, cb) if ca <= cb else (cb, ca)
        ga, gb = key_to_gt.get(sk), key_to_gt.get(dk)
        if ga is not None and gb is not None and ga == gb and cu != cv:
            ekey = (cu, cv, int(ga))
            if ekey not in tp_edges:
                tp_edges.add(ekey)
            else:
                duplicate_tp_links += 1
        else:
            wrong_fp_links += 1
            fp_cases.append(
                {
                    "key_a": sk,
                    "key_b": dk,
                    "gt_a": ga,
                    "gt_b": gb,
                    "cosine_sim": float(lnk["cosine_sim"]),
                    "dt_sec": float(lnk["dt_sec"]),
                    "overlap": bool(lnk["overlap"]),
                    "thresh": sim_thresh,
                    "crop_a": _resolve_crop(sk),
                    "crop_b": _resolve_crop(dk),
                    "reason": (
                        "similar_appearance_confusion"
                        if (ga is not None and gb is not None)
                        else "noisy_or_unmatched_tracklet"
                    ),
                }
            )

    # All true cross-camera shared IDs & edge triples (regardless of whether detected!)
    true_gt_by_cam: dict[str, set[int]] = {
        c: {int(g["gt_id"]) for items in gt_by_cam[c].values() for g in items} for c in cam_keys
    }
    pred_gt_trks_by_cam: dict[str, dict[int, list[str]]] = {c: defaultdict(list) for c in cam_keys}
    for tk, gpid in key_to_gt.items():
        if gpid is None:
            continue
        cam = tk.split(":")[0]
        if cam in pred_gt_trks_by_cam:
            pred_gt_trks_by_cam[cam][gpid].append(tk)

    all_true_shared_ids = sorted(
        pid for pid in set().union(*true_gt_by_cam.values()) if sum(1 for c in cam_keys if pid in true_gt_by_cam[c]) >= 2
    )
    trackable_shared_ids = sorted(
        pid for pid in all_true_shared_ids if sum(1 for c in cam_keys if pid in pred_gt_trks_by_cam[c]) >= 2
    )

    gt_link_edges: set[tuple[str, str, int]] = set()
    trackable_link_edges: set[tuple[str, str, int]] = set()
    for i in range(len(cam_keys)):
        cu = cam_keys[i]
        for j in range(i + 1, len(cam_keys)):
            cv = cam_keys[j]
            shared_pair = true_gt_by_cam[cu] & true_gt_by_cam[cv]
            for pid in shared_pair:
                gt_link_edges.add((cu, cv, pid))
                if pid in pred_gt_trks_by_cam[cu] and pid in pred_gt_trks_by_cam[cv]:
                    trackable_link_edges.add((cu, cv, pid))

    fn_cases: list[dict[str, Any]] = []
    for cu, cv, pid in sorted(gt_link_edges):
        if (cu, cv, pid) in tp_edges:
            continue
        trks_u = pred_gt_trks_by_cam[cu].get(pid, [])
        trks_v = pred_gt_trks_by_cam[cv].get(pid, [])
        if not trks_u or not trks_v:
            fn_cases.append(
                {
                    "key_a": trks_u[0] if trks_u else f"{cu}:MISS({pid})",
                    "key_b": trks_v[0] if trks_v else f"{cv}:MISS({pid})",
                    "gt_a": pid,
                    "gt_b": pid,
                    "cosine_sim": 0.0,
                    "dt_sec": 0.0,
                    "overlap": False,
                    "thresh": sim_thresh,
                    "crop_a": _resolve_crop(trks_u[0]) if trks_u else None,
                    "crop_b": _resolve_crop(trks_v[0]) if trks_v else None,
                    "reason": "not_detected_or_untracked",
                }
            )
            continue

        ka, kb = trks_u[0], trks_v[0]
        ta, tb = trk_by_key.get(ka) or {}, trk_by_key.get(kb) or {}
        cos = sim_map.get((ka, kb), 0.0)
        s1, e1 = float(ta.get("start_time_sec", 0.0)), float(ta.get("end_time_sec", 0.0))
        s2, e2 = float(tb.get("start_time_sec", 0.0)), float(tb.get("end_time_sec", 0.0))
        ov = e1 >= s2 and e2 >= s1
        dt = 0.0 if ov else min(abs(s2 - e1), abs(s1 - e2))
        if (ka, kb) in linked_pairs:
            reason = "id_switch_or_fragment"
        elif cos < sim_thresh:
            reason = "similarity_below_thresh"
        else:
            reason = "outside_time_window_or_hungarian_conflict"
        fn_cases.append(
            {
                "key_a": ka,
                "key_b": kb,
                "gt_a": pid,
                "gt_b": pid,
                "cosine_sim": cos,
                "dt_sec": dt,
                "overlap": ov,
                "thresh": sim_thresh,
                "crop_a": _resolve_crop(ka),
                "crop_b": _resolve_crop(kb),
                "reason": reason,
            }
        )

    tp_links = len(tp_edges)
    # Any predicted edge not matching a deduplicated TP edge counts as FP
    fp_links = max(0, len(links) - tp_links)
    fn_links = max(0, len(gt_link_edges) - len(tp_edges & gt_link_edges))
    trackable_fn_links = max(0, len(trackable_link_edges) - len(tp_edges & trackable_link_edges))

    link_prec = tp_links / max(1, tp_links + fp_links)
    link_rec = tp_links / max(1, len(gt_link_edges))
    trackable_link_rec = len(tp_edges & trackable_link_edges) / max(1, len(trackable_link_edges))
    link_f1 = 2 * link_prec * link_rec / max(1e-12, link_prec + link_rec)
    identity_coverage = len(trackable_shared_ids) / max(1, len(all_true_shared_ids))
    edge_coverage = len(trackable_link_edges) / max(1, len(gt_link_edges))

    # Cross-camera identity error breakdown
    gt_to_anons: dict[int, set[str]] = defaultdict(set)
    anon_to_gts: dict[str, set[int]] = defaultdict(set)
    for tkey, gpid in key_to_gt.items():
        if gpid is None:
            continue
        aid = str(tracklet_to_anon.get(tkey, tkey))
        gt_to_anons[int(gpid)].add(aid)
        anon_to_gts[aid].add(int(gpid))

    identity_splits = sum(max(0, len(anons) - 1) for anons in gt_to_anons.values())
    identity_merges = sum(max(0, len(gids) - 1) for gids in anon_to_gts.values())
    same_cam_conflicts = 0
    for gid in identities:
        cam_counts = Counter(str(k).split(":")[0] for k in (gid.get("tracklet_keys") or []))
        same_cam_conflicts += sum(max(0, cnt - 1) for cnt in cam_counts.values() if cnt > 1)

    # Explicit global identity frame-level bipartite matching (no concatenated MOTAccumulator)
    global_id_res = compute_global_idf1(
        gt_by_cam=gt_by_cam,
        tracklets_by_cam=tracklets_by_cam,
        tracklet_to_anon=tracklet_to_anon,
        iou_thresh=iou_thresh,
        ignore_by_cam=ignore_by_cam,
    )

    sheet_path = None
    if error_sheet_out is not None:
        sheet_path = export_error_cases_sheet(fp_cases, fn_cases, error_sheet_out, scenario_title)

    return {
        "metric_tier": metric_tier,
        "gt_cross_cam_id_reliable": bool(reliable),
        "total_true_shared_ids": len(all_true_shared_ids),
        "trackable_shared_ids": len(trackable_shared_ids),
        "gt_link_edges": len(gt_link_edges),
        "trackable_link_edges": len(trackable_link_edges),
        "identity_coverage": round(identity_coverage, 4),
        "edge_coverage": round(edge_coverage, 4),
        "pred_links": len(links),
        "TP": tp_links,
        "FP": fp_links,
        "FN": fn_links,
        "trackable_FN": trackable_fn_links,
        "duplicate_tp_links": duplicate_tp_links,
        "link_precision": round(link_prec, 4),
        "link_recall": round(link_rec, 4),
        "trackable_link_recall": round(trackable_link_rec, 4),
        "link_f1": round(link_f1, 4),
        "global_IDF1": global_id_res["global_IDF1"],
        "global_IDP": global_id_res["global_IDP"],
        "global_IDR": global_id_res["global_IDR"],
        "global_id_counts": {
            "IDTP": global_id_res["IDTP"],
            "IDFP": global_id_res["IDFP"],
            "IDFN": global_id_res["IDFN"],
        },
        "error_breakdown": {
            "cross_cam_fp_links": wrong_fp_links,
            "cross_cam_fn_links": fn_links,
            "duplicate_tp_links": duplicate_tp_links,
            "identity_splits": identity_splits,
            "identity_merges": identity_merges,
            "same_cam_conflicts": same_cam_conflicts,
        },
        "per_cam_mot": per_cam_mot,
        "fp_reasons": dict(Counter(c["reason"] for c in fp_cases)),
        "fn_reasons": dict(Counter(c["reason"] for c in fn_cases)),
        "error_sheet_path": sheet_path,
    }
