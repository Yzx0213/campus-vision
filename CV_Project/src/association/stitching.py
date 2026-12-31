"""Same-camera tracklet stitching for fragmented single-camera tracks."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data_manager.schemas import Tracklet, TrackObservation

_INFEASIBLE_COST = 1e6


def _l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < eps or not math.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def _tracklets_overlap(t1: Tracklet, t2: Tracklet) -> bool:
    if not t1.observations or not t2.observations:
        return False
    time_overlap = t1.end_time_sec >= t2.start_time_sec and t2.end_time_sec >= t1.start_time_sec
    frame_overlap = t1.end_frame >= t2.start_frame and t2.end_frame >= t1.start_frame
    return bool(time_overlap or frame_overlap)


def _merge_chain(members: list[Tracklet]) -> Tracklet:
    if len(members) == 1:
        return members[0]

    ordered = sorted(members, key=lambda t: (t.start_frame, t.start_time_sec, t.local_track_id))
    earliest_tid = int(ordered[0].local_track_id)

    merged_obs: list[TrackObservation] = []
    for m in ordered:
        merged_obs.extend(m.observations)
    merged_obs.sort(key=lambda o: (o.frame_idx, o.timestamp_sec))

    emb_vecs: list[np.ndarray] = []
    emb_weights: list[float] = []
    qual_vals: list[float] = []
    qual_weights: list[float] = []
    best_crop: str | None = None
    best_crop_rank = (-1.0, -1)

    for m in ordered:
        n_obs = float(max(1, m.num_obs))
        q = float(m.quality_score) if math.isfinite(float(m.quality_score)) and float(m.quality_score) > 0.0 else 0.0
        if q > 0.0:
            qual_vals.append(q)
            qual_weights.append(n_obs)
        if m.embedding is not None:
            normed = _l2_normalize(m.embedding)
            if float(np.linalg.norm(normed)) > 0.0:
                w = n_obs * (q if q > 0.0 else 1.0)
                emb_vecs.append(normed)
                emb_weights.append(w)
        if m.best_crop_path is not None:
            rank = (q, m.num_obs)
            if rank > best_crop_rank:
                best_crop_rank = rank
                best_crop = m.best_crop_path

    pooled_emb: np.ndarray | None = None
    if emb_vecs:
        w_arr = np.asarray(emb_weights, dtype=np.float32)
        w_sum = float(w_arr.sum())
        if w_sum > 1e-8:
            w_arr = w_arr / w_sum
            mat = np.stack(emb_vecs, axis=0)
            pooled_emb = _l2_normalize((mat * w_arr[:, None]).sum(axis=0))
        else:
            pooled_emb = _l2_normalize(np.mean(np.stack(emb_vecs, axis=0), axis=0))

    avg_quality = (
        float(sum(v * w for v, w in zip(qual_vals, qual_weights)) / max(1e-8, sum(qual_weights)))
        if qual_vals
        else 0.0
    )

    return Tracklet(
        camera_id=ordered[0].camera_id,
        local_track_id=earliest_tid,
        observations=merged_obs,
        embedding=pooled_emb,
        best_crop_path=best_crop,
        quality_score=avg_quality,
    )


def _stitch_camera_group(
    cam_tracklets: list[Tracklet],
    max_gap_sec: float,
    min_sim: float,
    max_speed_px_per_sec: float,
    max_height_ratio: float,
) -> tuple[list[Tracklet], dict[str, str]]:
    if len(cam_tracklets) <= 1:
        return list(cam_tracklets), {t.tracklet_key: t.tracklet_key for t in cam_tracklets}

    ordered = sorted(cam_tracklets, key=lambda t: (t.start_frame, t.start_time_sec, t.local_track_id))
    n = len(ordered)

    normed_embs: list[np.ndarray | None] = [
        _l2_normalize(t.embedding) if t.embedding is not None else None for t in ordered
    ]

    # Pre-gated augmented bipartite matching: predecessor i -> successor j
    unmatched_penalty = 0.5 * ((1.0 - float(min_sim)) + 0.20)
    aug_cost = np.full((2 * n, 2 * n), _INFEASIBLE_COST, dtype=np.float64)
    for i in range(n):
        aug_cost[i, n + i] = unmatched_penalty
        aug_cost[n + i, i] = unmatched_penalty
    aug_cost[n:, n:] = 0.0

    eligible: dict[tuple[int, int], float] = {}
    for i, t1 in enumerate(ordered):
        e1 = normed_embs[i]
        if e1 is None or not t1.observations:
            continue
        obs1 = t1.observations[-1]
        cx1, cy1 = obs1.center_xy
        h1 = max(1.0, float(obs1.bbox_xyxy[3] - obs1.bbox_xyxy[1]))

        for j, t2 in enumerate(ordered):
            if i == j:
                continue
            e2 = normed_embs[j]
            if e2 is None or not t2.observations:
                continue

            # Hard invariant: overlapping same-camera tracklets can NEVER merge
            if _tracklets_overlap(t1, t2):
                continue

            gap_sec = float(t2.start_time_sec - t1.end_time_sec)
            if gap_sec <= 0.0 or gap_sec > max_gap_sec:
                continue
            if t2.start_frame <= t1.end_frame:
                continue

            sim = float(np.clip(float(np.dot(e1, e2)), -1.0, 1.0))
            if sim < min_sim:
                continue

            obs2 = t2.observations[0]
            cx2, cy2 = obs2.center_xy
            h2 = max(1.0, float(obs2.bbox_xyxy[3] - obs2.bbox_xyxy[1]))

            dist_px = math.hypot(cx2 - cx1, cy2 - cy1)
            speed = dist_px / max(gap_sec, 1e-3)
            if speed > max_speed_px_per_sec:
                continue

            h_ratio = max(h1 / h2, h2 / h1)
            if h_ratio > max_height_ratio:
                continue

            pair_cost = (
                (1.0 - sim)
                + 0.10 * (gap_sec / max(max_gap_sec, 1e-6))
                + 0.10 * (speed / max(max_speed_px_per_sec, 1e-6))
            )
            aug_cost[i, j] = pair_cost
            eligible[(i, j)] = pair_cost

    if not eligible:
        return ordered, {t.tracklet_key: t.tracklet_key for t in ordered}

    row_ind, col_ind = linear_sum_assignment(aug_cost)
    next_idx: dict[int, int] = {}
    has_prev: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if r < n and c < n and (r, c) in eligible:
            next_idx[r] = c
            has_prev.add(c)

    # Extract chains and re-verify pairwise non-overlap across all merged members
    chains: list[list[Tracklet]] = []
    visited: set[int] = set()
    for start in range(n):
        if start in has_prev or start in visited:
            continue
        curr: int | None = start
        chain: list[Tracklet] = []
        while curr is not None and curr not in visited:
            visited.add(curr)
            cand = ordered[curr]
            if chain and any(_tracklets_overlap(prev, cand) for prev in chain):
                chains.append(chain)
                chain = [cand]
            else:
                chain.append(cand)
            curr = next_idx.get(curr)
        if chain:
            chains.append(chain)

    # Safety: collect any unvisited node (impossible in DAG, defensive against cycles)
    for idx in range(n):
        if idx not in visited:
            chains.append([ordered[idx]])

    stitched: list[Tracklet] = []
    key_map: dict[str, str] = {}
    for chain in chains:
        merged = _merge_chain(chain)
        stitched.append(merged)
        for m in chain:
            key_map[m.tracklet_key] = merged.tracklet_key

    stitched.sort(key=lambda t: (t.start_frame, t.start_time_sec, t.local_track_id))
    return stitched, key_map


def stitch_same_camera_tracklets_with_map(
    tracklets: list[Tracklet],
    max_gap_sec: float = 5.0,
    min_sim: float = 0.70,
    max_speed_px_per_sec: float = 450.0,
    max_height_ratio: float = 1.8,
) -> tuple[list[Tracklet], dict[str, str]]:
    """Stitch fragmented non-overlapping same-camera tracklets and return ``(stitched, raw_to_stitched_key)``."""
    by_cam: dict[str, list[Tracklet]] = defaultdict(list)
    seen_raw_keys: set[str] = set()
    for trk in tracklets:
        rk = str(trk.tracklet_key)
        if not rk:
            raise ValueError("Empty tracklet_key encountered in stitching input")
        if rk in seen_raw_keys:
            raise ValueError(f"Duplicate raw tracklet_key in stitching input: '{rk}'")
        seen_raw_keys.add(rk)
        by_cam[trk.camera_id].append(trk)

    stitched_all: list[Tracklet] = []
    raw_to_stitched: dict[str, str] = {}
    for cam_id in sorted(by_cam):
        cam_stitched, cam_map = _stitch_camera_group(
            by_cam[cam_id],
            max_gap_sec=float(max_gap_sec),
            min_sim=float(min_sim),
            max_speed_px_per_sec=float(max_speed_px_per_sec),
            max_height_ratio=float(max_height_ratio),
        )
        stitched_all.extend(cam_stitched)
        raw_to_stitched.update(cam_map)

    return stitched_all, raw_to_stitched


def stitch_same_camera_tracklets(
    tracklets: list[Tracklet],
    max_gap_sec: float = 5.0,
    min_sim: float = 0.70,
    max_speed_px_per_sec: float = 450.0,
    max_height_ratio: float = 1.8,
) -> list[Tracklet]:
    """Merge fragmented non-overlapping same-camera tracklets via Hungarian assignment."""
    stitched, _ = stitch_same_camera_tracklets_with_map(
        tracklets=tracklets,
        max_gap_sec=max_gap_sec,
        min_sim=min_sim,
        max_speed_px_per_sec=max_speed_px_per_sec,
        max_height_ratio=max_height_ratio,
    )
    return stitched


def _tracklet_key_sort_tuple(key: str) -> tuple[str, int, str]:
    if ":T" in key:
        cam, tid_str = key.rsplit(":T", 1)
        try:
            return (cam, int(tid_str), key)
        except ValueError:
            return (cam, 10**9, key)
    return (key, 10**9, key)


def _sort_member_keys(rep_key: str, members: list[str]) -> list[str]:
    unique = set(members)
    rest = sorted((k for k in unique if k != rep_key), key=_tracklet_key_sort_tuple)
    return [rep_key, *rest] if rep_key in unique else rest


def _parse_camera_prefix(key: str) -> str | None:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"Invalid empty or non-string tracklet key: {key!r}")
    if ":" not in key:
        return None
    cam, rest = key.split(":", 1)
    if not cam.strip() or not rest.strip():
        raise ValueError(f"Malformed camera-prefixed tracklet key: {key!r}")
    return cam


def _assert_same_camera(raw_key: str, rep_key: str) -> None:
    raw_cam = _parse_camera_prefix(raw_key)
    rep_cam = _parse_camera_prefix(rep_key)
    if raw_cam is not None or rep_cam is not None:
        if raw_cam is None or rep_cam is None or raw_cam != rep_cam:
            raise ValueError(
                f"Cross-camera stitching member rejected: '{raw_key}' (cam={raw_cam!r}) -> '{rep_key}' (cam={rep_cam!r})"
            )


def _validate_r2s_idempotent(r2s: dict[str, str], context: str) -> None:
    for rk, sk in r2s.items():
        _assert_same_camera(rk, sk)
        if sk not in r2s:
            raise ValueError(
                f"[{context}] Representative key '{sk}' (referenced by '{rk}') does not exist in raw_to_stitched"
            )
        if r2s[sk] != sk:
            raise ValueError(
                f"[{context}] Cycle or multi-hop chain detected in raw_to_stitched: "
                f"'{rk}' -> '{sk}' -> '{r2s[sk]}' (representative must map to itself)"
            )


def _validate_member_keys_dict(raw_mem: dict[Any, Any], context: str) -> dict[str, list[str]]:
    seen_global: dict[str, str] = {}
    mem_clean: dict[str, list[str]] = {}
    for sk_raw, mlist in raw_mem.items():
        if not isinstance(sk_raw, str) or not sk_raw.strip():
            raise ValueError(f"[{context}] Empty or non-string representative key: {sk_raw!r}")
        sk = sk_raw
        _parse_camera_prefix(sk)
        if not isinstance(mlist, list) or len(mlist) == 0:
            raise ValueError(f"[{context}] stitched_member_keys['{sk}'] must be a non-empty list")
        seen_in_list: set[str] = set()
        dedup: list[str] = []
        for mk_raw in mlist:
            if not isinstance(mk_raw, str) or not mk_raw.strip():
                raise ValueError(
                    f"[{context}] Empty or non-string member key in stitched_member_keys['{sk}']: {mk_raw!r}"
                )
            mk = mk_raw
            _assert_same_camera(mk, sk)
            if mk in seen_in_list:
                raise ValueError(
                    f"[{context}] Duplicate member key '{mk}' inside stitched_member_keys['{sk}']"
                )
            if mk in seen_global:
                raise ValueError(
                    f"[{context}] Duplicate raw member key '{mk}' across '{seen_global[mk]}' and '{sk}'"
                )
            seen_in_list.add(mk)
            seen_global[mk] = sk
            dedup.append(mk)
        if sk not in seen_in_list:
            raise ValueError(
                f"[{context}] Representative key '{sk}' must be included in its own stitched_member_keys list"
            )
        mem_clean[sk] = _sort_member_keys(sk, dedup)
    return mem_clean


def _extract_identity_rep_keys(gid_payload: dict[str, Any]) -> set[str] | None:
    idents = gid_payload.get("identities")
    if idents is None:
        return None
    if not isinstance(idents, list):
        raise ValueError("gid_payload['identities'] must be a list when present")
    seen_reps: set[str] = set()
    for ident in idents:
        tkeys = ident.get("tracklet_keys") if isinstance(ident, dict) else None
        if not isinstance(tkeys, list):
            raise ValueError("Each identity entry must contain a list 'tracklet_keys'")
        for tk_raw in tkeys:
            if not isinstance(tk_raw, str) or not tk_raw.strip():
                raise ValueError(f"Empty or non-string representative key in identities: {tk_raw!r}")
            _parse_camera_prefix(tk_raw)
            if tk_raw in seen_reps:
                raise ValueError(f"Duplicate representative key in identities: '{tk_raw}'")
            seen_reps.add(tk_raw)
    return seen_reps


def build_stitching_provenance(
    raw_to_stitched: dict[str, str] | None,
    stitched_tracklets: list[Tracklet],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build strictly validated, duplicate-free ``(raw_to_stitched, stitched_member_keys)`` mappings."""
    seen_stitched: set[str] = set()
    for t in stitched_tracklets:
        sk = t.tracklet_key
        _parse_camera_prefix(sk)
        if sk in seen_stitched:
            raise ValueError(f"Duplicate representative tracklet key in stitched_tracklets: '{sk}'")
        seen_stitched.add(sk)

    if raw_to_stitched is None:
        sorted_sk = sorted(seen_stitched, key=_tracklet_key_sort_tuple)
        return {k: k for k in sorted_sk}, {k: [k] for k in sorted_sk}

    cleaned: dict[str, str] = {}
    for raw_k, st_k in raw_to_stitched.items():
        if not isinstance(raw_k, str) or not isinstance(st_k, str):
            raise ValueError(f"Non-string key in raw_to_stitched mapping: {raw_k!r} -> {st_k!r}")
        _assert_same_camera(raw_k, st_k)
        if st_k not in seen_stitched:
            raise ValueError(
                f"raw_to_stitched references non-existent representative key '{st_k}' (from '{raw_k}')"
            )
        cleaned[raw_k] = st_k

    for sk in seen_stitched:
        if sk not in cleaned:
            raise ValueError(f"Representative key '{sk}' missing self-mapping in raw_to_stitched")
        if cleaned[sk] != sk:
            raise ValueError(
                f"Stitched representative key '{sk}' must map to itself, got '{cleaned[sk]}'"
            )

    _validate_r2s_idempotent(cleaned, "build_stitching_provenance")

    grouped: dict[str, list[str]] = defaultdict(list)
    for rk, sk in cleaned.items():
        grouped[sk].append(rk)

    ordered_r2s = {
        rk: cleaned[rk]
        for rk in sorted(cleaned.keys(), key=_tracklet_key_sort_tuple)
    }
    ordered_members = {
        sk: _sort_member_keys(sk, grouped[sk])
        for sk in sorted(grouped.keys(), key=_tracklet_key_sort_tuple)
    }
    return ordered_r2s, ordered_members


def resolve_stitching_provenance(
    gid_payload: dict[str, Any],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Read and strictly validate stitching provenance with legacy identity fallback."""
    ident_reps = _extract_identity_rep_keys(gid_payload)
    raw_r2s_in = gid_payload.get("raw_to_stitched")
    raw_mem_in = gid_payload.get("stitched_member_keys")
    has_r2s = raw_r2s_in is not None
    has_mem = raw_mem_in is not None

    if has_r2s and not isinstance(raw_r2s_in, dict):
        raise ValueError("raw_to_stitched must be a dict when present")
    if has_mem and not isinstance(raw_mem_in, dict):
        raise ValueError("stitched_member_keys must be a dict when present")

    if has_r2s and has_mem:
        r2s_clean: dict[str, str] = {}
        for rk, sk in raw_r2s_in.items():
            if not isinstance(rk, str) or not isinstance(sk, str):
                raise ValueError(f"Non-string entry in raw_to_stitched: {rk!r} -> {sk!r}")
            _assert_same_camera(rk, sk)
            r2s_clean[rk] = sk
        _validate_r2s_idempotent(r2s_clean, "resolve_stitching_provenance")
        mem_clean = _validate_member_keys_dict(raw_mem_in, "resolve_stitching_provenance")

        inv_from_mem = {mk: sk for sk, mlist in mem_clean.items() for mk in mlist}
        if set(mem_clean.keys()) != set(r2s_clean.values()) or inv_from_mem != r2s_clean:
            raise ValueError(
                "Inconsistent raw_to_stitched and stitched_member_keys mappings (exact bijection required)"
            )
        if ident_reps is not None and set(mem_clean.keys()) != ident_reps:
            raise ValueError(
                f"Representative key mismatch between provenance ({sorted(mem_clean.keys())}) "
                f"and identities ({sorted(ident_reps)})"
            )
        return (
            {k: r2s_clean[k] for k in sorted(r2s_clean, key=_tracklet_key_sort_tuple)},
            {k: mem_clean[k] for k in sorted(mem_clean, key=_tracklet_key_sort_tuple)},
        )

    if has_r2s:
        r2s_clean = {}
        for rk, sk in raw_r2s_in.items():
            if not isinstance(rk, str) or not isinstance(sk, str):
                raise ValueError(f"Non-string entry in raw_to_stitched: {rk!r} -> {sk!r}")
            _assert_same_camera(rk, sk)
            r2s_clean[rk] = sk
        _validate_r2s_idempotent(r2s_clean, "resolve_stitching_provenance")
        grouped: dict[str, list[str]] = defaultdict(list)
        for mk, sk in r2s_clean.items():
            grouped[sk].append(mk)
        if ident_reps is not None and set(grouped.keys()) != ident_reps:
            raise ValueError(
                f"Representative key mismatch between raw_to_stitched ({sorted(grouped.keys())}) "
                f"and identities ({sorted(ident_reps)})"
            )
        return (
            {k: r2s_clean[k] for k in sorted(r2s_clean, key=_tracklet_key_sort_tuple)},
            {sk: _sort_member_keys(sk, grouped[sk]) for sk in sorted(grouped, key=_tracklet_key_sort_tuple)},
        )

    if has_mem:
        mem_clean = _validate_member_keys_dict(raw_mem_in, "resolve_stitching_provenance")
        r2s_inv = {mk: sk for sk, mlist in mem_clean.items() for mk in mlist}
        if ident_reps is not None and set(mem_clean.keys()) != ident_reps:
            raise ValueError(
                f"Representative key mismatch between stitched_member_keys ({sorted(mem_clean.keys())}) "
                f"and identities ({sorted(ident_reps)})"
            )
        return (
            {k: r2s_inv[k] for k in sorted(r2s_inv, key=_tracklet_key_sort_tuple)},
            {k: mem_clean[k] for k in sorted(mem_clean, key=_tracklet_key_sort_tuple)},
        )

    # Legacy fallback: identity mapping from validated identities[*].tracklet_keys (or tracklet_to_anon if absent)
    if ident_reps is not None:
        sorted_keys = sorted(ident_reps, key=_tracklet_key_sort_tuple)
    else:
        legacy_keys = {str(tk) for tk in (gid_payload.get("tracklet_to_anon") or {}).keys()}
        for lk in legacy_keys:
            _parse_camera_prefix(lk)
        sorted_keys = sorted(legacy_keys, key=_tracklet_key_sort_tuple)
    return {k: k for k in sorted_keys}, {k: [k] for k in sorted_keys}
