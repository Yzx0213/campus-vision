#!/usr/bin/env python3
"""Offline anonymous human review tool for B7 cross-camera predicted edges.

Two mutually exclusive modes:
  1. Generate a standalone offline HTML review package from cross-camera runs:
       python scripts/b7_review.py --runs outputs/scout_corridor_b7 outputs/scout_plaza_b7 --out <new_dir> [--limit N]
  2. Read back and score a filled review CSV strictly against its private mapping:
       python scripts/b7_review.py --score <csv_path> [--mapping <review_mapping.json>] [--score-out <json_path>]

Design guarantees:
  - CPU-only, frame-by-frame reading, zero clear portrait images written to disk.
  - All visible pedestrians on every sampled frame have their heads blurred in memory
    before target cropping and base64 embedding into standalone offline review.html.
  - Strict anti-leakage audit blocks prediction scores, GT IDs, global IDs, raw
    tracklet keys, and legacy labels from all public artifacts.
  - Strictly reports ONLY reviewed_coverage and predicted_edge_precision. Predicted
    edges are NOT a complete candidate set, so Recall and F1 are never computed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import html
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _resolve_project_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    env_root = os.environ.get("CAMPUS_MTMCT_ROOT") or os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "configs" / "base_config.yaml").is_file() or (cand / "pyproject.toml").is_file():
            return cand
    return here.parents[1]


PROJECT_ROOT = _resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.privacy.anonymizer import blur_pedestrian_heads  # noqa: E402

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"})
FRAME_NUM_RE = re.compile(r"(\d+)(?=\.[^.]+$)")
RAW_TRACKLET_LEAK_RE = re.compile(r"cam_\d+:T\d+")
BASE64_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")
EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)
VERSION_DIR_RE = re.compile(r"Campus_MTMCT_v[\d.]+", re.IGNORECASE)
RUN_SUFFIX_RE = re.compile(r"(?:_b\d+|_a\d+|_v\d+|_test|_val|_run)$", re.IGNORECASE)

PUBLIC_CSV_COLUMNS: tuple[str, ...] = ("case_id", "scene", "cam_a", "cam_b", "judgment", "notes")
PRIVATE_SUBDIR_NAME = "PRIVATE_KEY_DO_NOT_OPEN"
PRIVATE_MAPPING_NAME = "review_mapping.json"
REVIEW_HTML_NAME = "review.html"
REVIEW_CSV_NAME = "b7_review_sheet.csv"
REVIEW_README_NAME = "README_REVIEWER.md"

JUDGMENT_MAP: dict[str, str] = {
    "": "",
    "same_person": "same_person",
    "diff_person": "diff_person",
    "uncertain": "uncertain",
    "相同": "same_person",
    "不同": "diff_person",
    "无法判断": "uncertain",
}

FORBIDDEN_PUBLIC_TOKENS: tuple[str, ...] = (
    "Anon-",
    "anon_id",
    "cosine_sim",
    "joint_cost",
    "temporal_prior",
    "similarity_threshold",
    "dt_sec",
    "gt_id",
    "proxy_TP",
    "proxy_FP",
    "ground_truth",
    "src_key",
    "dst_key",
    "tracklet_key",
    "CASE_",
    "SUP_",
    "Plaza_review_52",
    "review_mapping.json",
)

SCENE_LABELS_ZH: dict[str, str] = {
    "corridor": "走廊",
    "plaza": "广场",
}

METRICS_POLICY_NOTE = (
    "Only reviewed_coverage and predicted_edge_precision are reported. "
    "Predicted cross-camera edges are not a complete candidate set; "
    "recall and F1 are intentionally excluded."
)


def parse_frame_number(path: Path) -> int | None:
    match = FRAME_NUM_RE.search(path.name)
    return int(match.group(1)) if match else None


def _is_within_or_equal(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _resolve_cli_path(raw: str | Path, project_root: Path) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (project_root / p).resolve()


def _dir_has_images(path: Path) -> bool:
    if not path.is_dir():
        return False
    for entry in path.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
            return True
    return False


def _sanitize_scene_slug(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    if cleaned.startswith("scout_"):
        cleaned = cleaned[len("scout_") :]
    cleaned = RUN_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned).strip("_")
    return cleaned or "scene"


def infer_scene_name(run_dir: Path, run_summary: dict[str, Any], cam_a: str, cam_b: str) -> str:
    dataset_name = str(run_summary.get("dataset", {}).get("name", "")).lower()
    run_name = run_dir.name.lower()
    cam_pair = {cam_a, cam_b}
    if "corridor" in dataset_name or "corridor" in run_name or cam_pair == {"cam_12", "cam_15"}:
        return "corridor"
    if "plaza" in dataset_name or "plaza" in run_name or cam_pair == {"cam_23", "cam_24"}:
        return "plaza"
    return _sanitize_scene_slug(run_dir.name)


def scene_display_zh(scene: str) -> str:
    return SCENE_LABELS_ZH.get(scene, scene)


def resolve_camera_source(
    cam_meta: dict[str, Any],
    run_dir: Path,
    run_summary: dict[str, Any],
    project_root: Path,
) -> tuple[Path, str]:
    """Resolve safe image source for a camera without using global_*.mp4 or unblurred fallbacks.

    Resolution order:
      1. Existing ``cam_meta["source_path"]`` if it is inside ``project_root``.
      2. Local project SCOUT path ``project_root/Datasets/SCOUT/scout/images/<seq>/<cam_id>``
         when ``dataset.sequence`` is set and contains images (avoids stale cross-version paths
         like ``v1.1.8`` copied inside ``run_summary.json``).
      3. Existing ``cam_meta["source_path"]`` (for custom paths / synthetic tests).
      4. ``phase1_tracking/tracked_<cam_id>.mp4`` ONLY when ``run_summary["blur_head"] is True``.
      5. Never use ``phase2_association/global_*.mp4`` or unblurred video fallback.
    """
    cam_id = str(cam_meta["camera_id"])
    raw_source = str(cam_meta.get("source_path") or "").strip()
    source_candidate = Path(raw_source) if raw_source else None
    source_exists_dir = bool(source_candidate and source_candidate.is_dir() and _dir_has_images(source_candidate))
    source_exists_file = bool(
        source_candidate and source_candidate.is_file() and source_candidate.suffix.lower() in VIDEO_EXTS
    )

    # Guard against accidentally pointing at global_*.mp4
    if source_candidate and source_candidate.name.lower().startswith("global_"):
        raise ValueError(f"Refusing to use global video with burned-in IDs for {cam_id}: {source_candidate}")

    # 1. Source already inside project_root
    if source_candidate and (source_exists_dir or source_exists_file):
        if _is_within_or_equal(source_candidate, project_root):
            mode = "frames_dir" if source_exists_dir else "video"
            return source_candidate.resolve(), mode

    # 2. Local SCOUT frames directory under project_root (beats stale v1.1.8 paths)
    seq = str(run_summary.get("dataset", {}).get("sequence") or "").strip()
    if seq:
        local_scout = project_root / "Datasets" / "SCOUT" / "scout" / "images" / seq / cam_id
        if _dir_has_images(local_scout):
            return local_scout.resolve(), "frames_dir"

    # 3. Existing external/synthetic source_path (skip stale other-version Campus_MTMCT_v* paths if local missing?
    #    Only allow if not clearly pointing at an unrelated Campus_MTMCT_v* copy.)
    if source_candidate and (source_exists_dir or source_exists_file):
        proj_ver = VERSION_DIR_RE.search(str(project_root))
        src_ver = VERSION_DIR_RE.search(str(source_candidate))
        if not (src_ver and proj_ver and src_ver.group(0).lower() != proj_ver.group(0).lower()):
            mode = "frames_dir" if source_exists_dir else "video"
            return source_candidate.resolve(), mode

    # 4. Safe fallback ONLY to head-blurred phase1_tracking/tracked_<cam_id>.mp4
    tracked_fallback = run_dir / "phase1_tracking" / f"tracked_{cam_id}.mp4"
    blur_head_flag = run_summary.get("blur_head") is True
    if tracked_fallback.is_file():
        if not blur_head_flag:
            raise ValueError(
                f"Raw source missing for {cam_id} and fallback {tracked_fallback.name} "
                "is not marked blur_head=true; refusing unblurred video fallback."
            )
        return tracked_fallback.resolve(), "video_tracked_blurred"

    # Check if only global_*.mp4 exists so we emit an explicit refusal error.
    global_video = run_dir / "phase2_association" / f"global_{cam_id}.mp4"
    if global_video.is_file():
        raise ValueError(
            f"Raw source and safe head-blurred tracked video missing for {cam_id}; "
            f"refusing to use {global_video.name} because it burns global IDs into pixels."
        )

    raise FileNotFoundError(
        f"No safe image/video source found for {cam_id} in run '{run_dir.name}' "
        f"(checked local SCOUT sequence '{seq}', source_path='{raw_source}', and blur_head tracked fallback)."
    )


def _normalize_bbox(raw_box: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite([x1, y1, x2, y2])) or x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _extract_member_keys(primary_key: str, stitched_member_keys: dict[str, Any], raw_to_stitched: dict[str, str]) -> list[str]:
    members: list[str] = []
    listed = stitched_member_keys.get(primary_key)
    if isinstance(listed, list):
        members.extend(str(k) for k in listed if k)
    for raw_key, stitched_key in raw_to_stitched.items():
        if str(stitched_key) == primary_key:
            members.append(str(raw_key))
    if not members:
        members.append(primary_key)
    seen: set[str] = set()
    ordered: list[str] = []
    for k in members:
        if k not in seen:
            seen.add(k)
            ordered.append(k)
    return ordered


def _reconstruct_observations(
    member_keys: list[str],
    obs_by_raw_key: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_frame: dict[int, dict[str, Any]] = {}
    for mk in member_keys:
        for obs in obs_by_raw_key.get(mk, ()):
            fidx = int(obs["frame_idx"])
            existing = by_frame.get(fidx)
            if existing is None:
                by_frame[fidx] = obs
            else:
                # Deterministic tie-break: keep first valid box with larger area if duplicate frame exists.
                if obs.get("source_frame") is not None and existing.get("source_frame") is None:
                    by_frame[fidx] = obs
    return sorted(by_frame.values(), key=lambda o: (int(o["frame_idx"]), float(o["timestamp_sec"])))


def load_run_bundle(run_dir: Path, project_root: Path) -> dict[str, Any]:
    run_summary_path = run_dir / "run_summary.json"
    assoc_path = run_dir / "phase2_association" / "global_identities.json"
    phase1_dir = run_dir / "phase1_tracking"

    if not run_summary_path.is_file():
        raise FileNotFoundError(f"Missing run_summary.json in {run_dir}")
    if not assoc_path.is_file():
        raise FileNotFoundError(f"Missing phase2_association/global_identities.json in {run_dir}")
    if not phase1_dir.is_dir():
        raise FileNotFoundError(f"Missing phase1_tracking directory in {run_dir}")

    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    global_identities = json.loads(assoc_path.read_text(encoding="utf-8"))

    cam_meta_map: dict[str, dict[str, Any]] = {}
    cam_sources: dict[str, tuple[Path, str]] = {}
    for cam in run_summary.get("cameras", []):
        cid = str(cam["camera_id"])
        cam_meta_map[cid] = cam
        cam_sources[cid] = resolve_camera_source(cam, run_dir, run_summary, project_root)

    obs_by_raw_key: dict[str, list[dict[str, Any]]] = {}
    all_boxes_by_cam_frame: dict[tuple[str, int], list[tuple[float, float, float, float]]] = {}
    track_files = sorted(phase1_dir.glob("tracks_*.json"))
    if not track_files:
        raise FileNotFoundError(f"No tracks_*.json files found in {phase1_dir}")

    for tf in track_files:
        data = json.loads(tf.read_text(encoding="utf-8"))
        for trk in data.get("tracklets", []):
            tkey = str(trk.get("tracklet_key") or "")
            cid = str(trk.get("camera_id") or "")
            if not tkey or not cid:
                continue
            cleaned_obs: list[dict[str, Any]] = []
            for ob in trk.get("observations", []):
                box = _normalize_bbox(ob.get("bbox_xyxy"))
                if box is None:
                    continue
                fidx = int(ob["frame_idx"])
                src_f = ob.get("source_frame")
                src_frame_int = int(src_f) if src_f is not None else None
                t_sec = float(ob.get("timestamp_sec", 0.0))
                if not np.isfinite(t_sec):
                    t_sec = 0.0
                cleaned_obs.append(
                    {
                        "frame_idx": fidx,
                        "source_frame": src_frame_int,
                        "timestamp_sec": t_sec,
                        "bbox_xyxy": box,
                    }
                )
                all_boxes_by_cam_frame.setdefault((cid, fidx), []).append(box)
            if cleaned_obs:
                cleaned_obs.sort(key=lambda o: (o["frame_idx"], o["timestamp_sec"]))
                obs_by_raw_key[tkey] = cleaned_obs

    stitched_member_keys = global_identities.get("stitched_member_keys") or {}
    raw_to_stitched = global_identities.get("raw_to_stitched") or {}
    raw_links = list(global_identities.get("links") or [])

    edges: list[dict[str, Any]] = []
    for link in raw_links:
        src_key = str(link["src_key"])
        dst_key = str(link["dst_key"])
        src_cam = str(link.get("src_cam") or src_key.split(":", 1)[0])
        dst_cam = str(link.get("dst_cam") or dst_key.split(":", 1)[0])
        overlap = bool(link.get("overlap", False))

        # Keep camera sides ordered lexicographically so left/right panels remain consistent.
        if src_cam <= dst_cam:
            cam_a, cam_b = src_cam, dst_cam
            side_a_key, side_b_key = src_key, dst_key
        else:
            cam_a, cam_b = dst_cam, src_cam
            side_a_key, side_b_key = dst_key, src_key

        if cam_a not in cam_meta_map or cam_b not in cam_meta_map:
            raise KeyError(f"Link references unknown camera(s) ({cam_a}, {cam_b}) in run '{run_dir.name}'")

        members_a = _extract_member_keys(side_a_key, stitched_member_keys, raw_to_stitched)
        members_b = _extract_member_keys(side_b_key, stitched_member_keys, raw_to_stitched)
        obs_a = _reconstruct_observations(members_a, obs_by_raw_key)
        obs_b = _reconstruct_observations(members_b, obs_by_raw_key)
        if not obs_a or not obs_b:
            raise ValueError(
                f"Link ({src_key} -> {dst_key}) in run '{run_dir.name}' has empty trajectory observations."
            )

        scene = infer_scene_name(run_dir, run_summary, cam_a, cam_b)
        edges.append(
            {
                "run_name": run_dir.name,
                "scene": scene,
                "cam_a": cam_a,
                "cam_b": cam_b,
                "overlap": overlap,
                "src_key": src_key,
                "dst_key": dst_key,
                "side_a_key": side_a_key,
                "side_b_key": side_b_key,
                "side_a_member_keys": members_a,
                "side_b_member_keys": members_b,
                "src_member_keys": members_a if src_cam <= dst_cam else members_b,
                "dst_member_keys": members_b if src_cam <= dst_cam else members_a,
                "obs_a": obs_a,
                "obs_b": obs_b,
            }
        )

    # Deterministic base ordering prior to seeded shuffle.
    edges.sort(key=lambda e: (e["scene"], e["run_name"], e["src_cam"] if "src_cam" in e else e["cam_a"], e["cam_b"], e["src_key"], e["dst_key"]))

    return {
        "run_dir": run_dir,
        "run_name": run_dir.name,
        "run_summary": run_summary,
        "cam_meta": cam_meta_map,
        "cam_sources": cam_sources,
        "all_boxes_by_cam_frame": all_boxes_by_cam_frame,
        "edges": edges,
    }


def _evenly_spaced_indices(count: int, k: int) -> list[int]:
    if count <= 0 or k <= 0:
        return []
    if count <= k:
        return list(range(count))
    if k == 1:
        return [count // 2]
    lo = int(round((count - 1) * 0.05)) if count >= 10 else 0
    hi = int(round((count - 1) * 0.95)) if count >= 10 else (count - 1)
    if hi - lo + 1 < k:
        lo, hi = 0, count - 1
    raw = np.linspace(lo, hi, k)
    picked: list[int] = []
    for val in raw:
        idx = int(round(float(val)))
        if idx not in picked:
            picked.append(idx)
    # Fill if rounding collapsed two slots
    if len(picked) < k:
        for idx in range(count):
            if idx not in picked:
                picked.append(idx)
                if len(picked) == k:
                    break
    return sorted(picked)


def _is_touching_border(box: tuple[float, float, float, float], width: int, height: int, margin: float = 2.0) -> bool:
    if width <= 0 or height <= 0:
        return False
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= (width - margin) or y2 >= (height - margin)


def _pick_independent_obs(
    observations: list[dict[str, Any]],
    k: int,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    targets = _evenly_spaced_indices(len(observations), k)
    chosen_indices: list[int] = []
    for t_idx in targets:
        best_idx = t_idx
        if len(observations) >= 10:
            lo = max(0, t_idx - 2)
            hi = min(len(observations) - 1, t_idx + 2)
            candidates = list(range(lo, hi + 1))
            candidates.sort(
                key=lambda i: (
                    1 if _is_touching_border(observations[i]["bbox_xyxy"], width, height) else 0,
                    abs(i - t_idx),
                    i,
                )
            )
            for cand in candidates:
                if cand not in chosen_indices:
                    best_idx = cand
                    break
        if best_idx not in chosen_indices:
            chosen_indices.append(best_idx)
    if len(chosen_indices) < min(k, len(observations)):
        for i in range(len(observations)):
            if i not in chosen_indices:
                chosen_indices.append(i)
                if len(chosen_indices) >= k:
                    break
    chosen_indices.sort()
    return [observations[i] for i in chosen_indices]


def select_keyframes(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    overlap: bool,
    frames_per_side: int,
    dim_a: tuple[int, int] = (0, 0),
    dim_b: tuple[int, int] = (0, 0),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Select key observations per camera without using model scores or Re-ID confidence.

    Returns ``(selected_a, selected_b, sync_mode)`` where ``sync_mode`` is one of:
      - ``"paired_sync"``
      - ``"non_overlap"``
      - ``"no_sync_fallback"``
    """
    k = max(1, int(frames_per_side))
    if not overlap:
        sel_a = _pick_independent_obs(obs_a, k, dim_a[0], dim_a[1])
        sel_b = _pick_independent_obs(obs_b, k, dim_b[0], dim_b[1])
        return sel_a, sel_b, "non_overlap"

    # Overlapping cameras: look for near-synchronized observation pairs.
    for tol in (0.15, 0.50):
        pairs: list[tuple[float, int, int]] = []
        j_start = 0
        for ia, oa in enumerate(obs_a):
            ta = float(oa["timestamp_sec"])
            best_dt = tol + 1.0
            best_jb = -1
            while j_start < len(obs_b) and float(obs_b[j_start]["timestamp_sec"]) < ta - tol:
                j_start += 1
            jb = j_start
            while jb < len(obs_b) and float(obs_b[jb]["timestamp_sec"]) <= ta + tol:
                diff = abs(float(obs_b[jb]["timestamp_sec"]) - ta)
                if diff < best_dt:
                    best_dt = diff
                    best_jb = jb
                jb += 1
            if best_jb >= 0:
                pairs.append((best_dt, ia, best_jb))
        if pairs:
            slot_idxs = _evenly_spaced_indices(len(pairs), k)
            sel_a: list[dict[str, Any]] = []
            sel_b: list[dict[str, Any]] = []
            seen_a: set[int] = set()
            seen_b: set[int] = set()
            for s in slot_idxs:
                _, ia, jb = pairs[s]
                if ia not in seen_a and jb not in seen_b:
                    seen_a.add(ia)
                    seen_b.add(jb)
                    sel_a.append(obs_a[ia])
                    sel_b.append(obs_b[jb])
            if not sel_a:
                _, ia, jb = pairs[0]
                sel_a.append(obs_a[ia])
                sel_b.append(obs_b[jb])
            return sel_a, sel_b, "paired_sync"

    sel_a = _pick_independent_obs(obs_a, k, dim_a[0], dim_a[1])
    sel_b = _pick_independent_obs(obs_b, k, dim_b[0], dim_b[1])
    return sel_a, sel_b, "no_sync_fallback"


def _select_edges_balanced(
    bundles: list[dict[str, Any]],
    limit: int | None,
    seed: int,
) -> list[tuple[int, dict[str, Any]]]:
    rng = random.Random(seed)
    per_run: list[list[tuple[int, dict[str, Any]]]] = []
    for r_idx, bundle in enumerate(bundles):
        items = [(r_idx, edge) for edge in bundle["edges"]]
        rng.shuffle(items)
        per_run.append(items)

    total_available = sum(len(items) for items in per_run)
    if limit is None or limit >= total_available:
        selected = [it for items in per_run for it in items]
    else:
        if limit <= 0:
            raise ValueError(f"--limit must be a positive integer, got {limit}")
        selected = []
        cursor = [0] * len(per_run)
        while len(selected) < limit:
            progressed = False
            for i, items in enumerate(per_run):
                if cursor[i] < len(items):
                    selected.append(items[cursor[i]])
                    cursor[i] += 1
                    progressed = True
                    if len(selected) >= limit:
                        break
            if not progressed:
                break

    random.Random(seed + 1).shuffle(selected)
    return selected


def _index_frame_files(frames_dir: Path) -> dict[int, Path]:
    mapping: dict[int, Path] = {}
    for entry in frames_dir.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTS:
            continue
        fnum = parse_frame_number(entry)
        if fnum is not None:
            mapping[fnum] = entry
    if not mapping:
        raise FileNotFoundError(f"No numbered image frames found in {frames_dir}")
    return mapping


def _imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _apply_strong_head_blur(
    frame: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    head_ratio: float,
    blur_kernel: int,
) -> np.ndarray:
    """Apply head blur to EVERY pedestrian box in ``frame`` plus stronger pass on close-up heads."""
    if not boxes:
        return frame.copy()
    k = max(3, int(blur_kernel))
    if k % 2 == 0:
        k += 1
    out = blur_pedestrian_heads(frame, boxes, head_ratio=head_ratio, kernel_size=k)
    h, w = out.shape[:2]
    ratio = float(np.clip(head_ratio, 0.05, 1.0))
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            continue
        bx1 = max(0, min(w - 1, int(round(x1))))
        by1 = max(0, min(h - 1, int(round(y1))))
        bx2 = max(bx1 + 1, min(w, int(round(x2))))
        by2 = max(by1 + 1, min(h, int(round(y2))))
        head_h = max(4, int(round((by2 - by1) * ratio)))
        if head_h > 40:
            hy2 = min(by2, by1 + head_h)
            roi = out[by1:hy2, bx1:bx2]
            if roi.shape[0] >= 2 and roi.shape[1] >= 2:
                k2 = min(99, max(k, (head_h // 2) * 2 + 1))
                out[by1:hy2, bx1:bx2] = cv2.GaussianBlur(roi, (k2, k2), sigmaX=0)
    return out


def _resize_keep_aspect(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return img
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    if scale >= 0.999:
        return img
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def _encode_jpeg_data_uri(img: np.ndarray, quality: int) -> str:
    q = max(30, min(95, int(quality)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode blurred crop in memory.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _crop_context_and_tight(
    blurred_frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    jpeg_quality: int,
) -> tuple[str, str]:
    h, w = blurred_frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bx1 = max(0, min(w - 1, int(round(x1))))
    by1 = max(0, min(h - 1, int(round(y1))))
    bx2 = max(bx1 + 1, min(w, int(round(x2))))
    by2 = max(by1 + 1, min(h, int(round(y2))))
    bw = bx2 - bx1
    bh = by2 - by1
    cx = (bx1 + bx2) * 0.5
    cy = (by1 + by2) * 0.5

    # Context crop (~2.2x bbox, minimum 280x280 clamped to frame), clean green box ONLY (no text).
    half_w = max(140.0, bw * 1.1)
    half_h = max(140.0, bh * 1.1)
    cx1 = max(0, int(round(cx - half_w)))
    cy1 = max(0, int(round(cy - half_h)))
    cx2 = min(w, int(round(cx + half_w)))
    cy2 = min(h, int(round(cy + half_h)))
    ctx = blurred_frame[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(
        ctx,
        (max(0, bx1 - cx1), max(0, by1 - cy1)),
        (min(ctx.shape[1] - 1, bx2 - cx1), min(ctx.shape[0] - 1, by2 - cy1)),
        (0, 220, 90),
        2,
    )
    ctx_small = _resize_keep_aspect(ctx, max_w=340, max_h=340)

    # Tight crop (1.12x padded bbox on blurred frame, no overlays/text).
    pad_x = bw * 0.06
    pad_y = bh * 0.06
    tx1 = max(0, int(round(bx1 - pad_x)))
    ty1 = max(0, int(round(by1 - pad_y)))
    tx2 = min(w, int(round(bx2 + pad_x)))
    ty2 = min(h, int(round(by2 + pad_y)))
    tight = blurred_frame[ty1:ty2, tx1:tx2]
    tight_small = _resize_keep_aspect(tight, max_w=220, max_h=220)

    return _encode_jpeg_data_uri(ctx_small, jpeg_quality), _encode_jpeg_data_uri(tight_small, jpeg_quality)


def _render_camera_requests(
    source_path: Path,
    source_mode: str,
    requests_by_frame: dict[int, list[dict[str, Any]]],
    all_boxes_by_frame: dict[int, list[tuple[float, float, float, float]]],
    head_ratio: float,
    blur_kernel: int,
    jpeg_quality: int,
) -> dict[str, dict[str, Any]]:
    """Read frames one at a time in ascending order, blur all heads in memory, encode crops."""
    rendered: dict[str, dict[str, Any]] = {}
    sorted_frames = sorted(requests_by_frame.keys())
    if not sorted_frames:
        return rendered

    if source_mode == "frames_dir":
        frame_index = _index_frame_files(source_path)
        for fidx in sorted_frames:
            reqs = requests_by_frame[fidx]
            src_frame = reqs[0].get("source_frame")
            img_path = frame_index.get(int(src_frame)) if src_frame is not None else None
            if img_path is None:
                img_path = frame_index.get(fidx)
            if img_path is None:
                raise FileNotFoundError(
                    f"Frame source_frame={src_frame}/frame_idx={fidx} not found in {source_path}"
                )
            frame = _imread_unicode(img_path)
            if frame is None:
                raise RuntimeError(f"Failed to decode image frame: {img_path}")
            try:
                boxes = list(all_boxes_by_frame.get(fidx, ()))
                for r in reqs:
                    boxes.append(r["bbox_xyxy"])
                # Deduplicate exact boxes while preserving order
                dedup_boxes = list(dict.fromkeys(boxes))
                blurred = _apply_strong_head_blur(frame, dedup_boxes, head_ratio=head_ratio, blur_kernel=blur_kernel)
                for r in reqs:
                    ctx_uri, tight_uri = _crop_context_and_tight(blurred, r["bbox_xyxy"], jpeg_quality=jpeg_quality)
                    rendered[r["req_id"]] = {
                        "context_img": ctx_uri,
                        "tight_img": tight_uri,
                        "t_sec": round(float(r["timestamp_sec"]), 2),
                    }
            finally:
                del frame
                if "blurred" in locals():
                    del blurred
        return rendered

    # Video mode (sequential ascending reads with single VideoCapture handle).
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source_path}")
    try:
        current_pos = 0
        for fidx in sorted_frames:
            if fidx < current_pos or (fidx - current_pos) > 5:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                current_pos = fidx
            else:
                while current_pos < fidx:
                    ok_grab = cap.grab()
                    if not ok_grab:
                        raise RuntimeError(f"Failed to advance to frame {fidx} in {source_path}")
                    current_pos += 1
            ok, frame = cap.read()
            current_pos += 1
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {fidx} from {source_path}")
            try:
                reqs = requests_by_frame[fidx]
                boxes = list(all_boxes_by_frame.get(fidx, ()))
                for r in reqs:
                    boxes.append(r["bbox_xyxy"])
                dedup_boxes = list(dict.fromkeys(boxes))
                blurred = _apply_strong_head_blur(frame, dedup_boxes, head_ratio=head_ratio, blur_kernel=blur_kernel)
                for r in reqs:
                    ctx_uri, tight_uri = _crop_context_and_tight(blurred, r["bbox_xyxy"], jpeg_quality=jpeg_quality)
                    rendered[r["req_id"]] = {
                        "context_img": ctx_uri,
                        "tight_img": tight_uri,
                        "t_sec": round(float(r["timestamp_sec"]), 2),
                    }
            finally:
                del frame
                if "blurred" in locals():
                    del blurred
    finally:
        cap.release()
    return rendered


def _write_blank_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PUBLIC_CSV_COLUMNS)
        for c in cases:
            writer.writerow([c["case_id"], c["scene"], c["cam_a"], c["cam_b"], "", ""])


def _write_reviewer_readme(path: Path, total_cases: int, scene_counts: dict[str, int]) -> None:
    scene_lines = "、".join(f"{scene_display_zh(s)} {n} 条" for s, n in sorted(scene_counts.items()))
    text = f"""# 跨摄像头轨迹匿名人工复核说明

- 本复核包共包含 **{total_cases}** 条待审跨镜轨迹对（{scene_lines}）。
- 所有图像均为逐帧内存裁剪并预先执行全员头部模糊后内嵌至 `review.html`，**目录中不包含任何清晰人像文件**。
- 页面仅展示场景、两侧摄像头名称、匿名编号及模糊后的关键帧，不包含预测分数、真值标签、全局身份编号、原始轨迹编号或旧标签。

## 操作步骤

1. 直接用本地浏览器双击打开 `review.html`（完全离线，无需联网或启动服务）。
2. 逐条对照左侧与右侧摄像头的关键帧（绿框定位图 + 头部模糊局部图），点击或按键给出判断：
   - `1`：**相同**（`same_person`）
   - `2`：**不同**（`diff_person`）
   - `3`：**无法判断**（`uncertain`）
   - `0`：清除当前判断；`←` / `→`：切换上一条 / 下一条
3. 审阅完毕后点击 **导出 CSV**，保存 `b7_review_sheet.csv`（也可通过 **导入 / 复读 CSV** 继续审阅或核对）。
4. 统计脚本仅计算 **已审覆盖率** 与 **预测边精确率**；已预测边不是完整候选集合，因此不计算召回率或 F1。
5. 请勿打开 `PRIVATE_KEY_DO_NOT_OPEN` 目录中的映射文件，以免影响盲审客观性。
"""
    path.write_text(text, encoding="utf-8")


def _build_review_html(payload: dict[str, Any]) -> str:
    safe_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    title_text = html.escape("跨摄像头轨迹人工复核工具（匿名盲审）")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_text}</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --card: #ffffff;
    --ink: #1e293b;
    --muted: #64748b;
    --border: #d8e0ea;
    --primary: #2563eb;
    --same: #15803d;
    --same-bg: #dcfce7;
    --diff: #b91c1c;
    --diff-bg: #fee2e2;
    --unc: #b45309;
    --unc-bg: #fef3c7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 14px 18px 40px; }}
  header {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 10px; margin-bottom: 10px; }}
  h1 {{ font-size: 20px; margin: 0; }}
  .sub {{ font-size: 12px; color: var(--muted); }}
  .banner {{
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e40af;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    margin-bottom: 12px;
  }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px; margin-bottom: 10px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); }}
  .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
  .scene-table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 4px 8px; text-align: left; border-bottom: 1px solid #eef2f7; }}
  th {{ color: var(--muted); font-weight: 600; }}
  tr:last-child td {{ border-bottom: none; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 12px; margin-bottom: 12px;
  }}
  .toolbar select, .btn {{
    font-size: 13px; padding: 6px 11px; border-radius: 6px;
    border: 1px solid var(--border); background: #fff; color: var(--ink); cursor: pointer;
  }}
  .btn:hover {{ background: #f1f5f9; }}
  .btn-primary {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-danger {{ color: #991b1b; }}
  .spacer {{ flex: 1; }}
  .toast {{
    display: none; position: fixed; right: 20px; bottom: 20px; z-index: 90;
    background: #0f172a; color: #fff; padding: 10px 14px; border-radius: 8px;
    font-size: 13px; max-width: 420px; box-shadow: 0 10px 24px rgba(0,0,0,0.22);
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; margin-bottom: 12px;
  }}
  .card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid #eef2f7; }}
  .case-id {{ font-size: 18px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .badge {{ font-size: 12px; padding: 2px 9px; border-radius: 999px; background: #e2e8f0; color: #334155; }}
  .badge-sync {{ background: #dbeafe; color: #1d4ed8; }}
  .badge-nosync {{ background: #f1f5f9; color: #475569; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .sides {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 900px) {{ .sides {{ grid-template-columns: 1fr; }} }}
  .side-box {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: #fafbfd; }}
  .side-title {{ font-weight: 700; font-size: 14px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }}
  .kf-list {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .kf {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px; }}
  .kf-meta {{ font-size: 11px; color: var(--muted); margin-bottom: 5px; display: flex; justify-content: space-between; }}
  .kf-imgs {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 6px; align-items: center; }}
  .kf-imgs img {{
    width: 100%; height: 150px; object-fit: contain; background: #0f172a;
    border-radius: 4px; cursor: zoom-in;
  }}
  .controls {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    margin-top: 14px; padding-top: 12px; border-top: 1px solid #eef2f7;
  }}
  .j-btn {{
    font-size: 14px; font-weight: 600; padding: 9px 18px; border-radius: 8px;
    border: 2px solid var(--border); background: #fff; cursor: pointer;
  }}
  .j-btn.same.active {{ background: var(--same-bg); border-color: var(--same); color: var(--same); }}
  .j-btn.diff.active {{ background: var(--diff-bg); border-color: var(--diff); color: var(--diff); }}
  .j-btn.unc.active {{ background: var(--unc-bg); border-color: var(--unc); color: var(--unc); }}
  textarea.notes {{
    width: 100%; margin-top: 10px; padding: 8px 10px; font-size: 13px;
    border: 1px solid var(--border); border-radius: 6px; resize: vertical; min-height: 44px;
    font-family: inherit;
  }}
  .jump-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
  .jump-title {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .jump-grid {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .j-dot {{
    min-width: 34px; height: 26px; font-size: 11px; border-radius: 5px;
    border: 1px solid var(--border); background: #f8fafc; cursor: pointer;
    font-family: ui-monospace, Consolas, monospace;
  }}
  .j-dot.cur {{ outline: 2px solid var(--primary); outline-offset: 1px; font-weight: 700; }}
  .j-dot.same {{ background: var(--same-bg); border-color: var(--same); color: var(--same); }}
  .j-dot.diff {{ background: var(--diff-bg); border-color: var(--diff); color: var(--diff); }}
  .j-dot.unc {{ background: var(--unc-bg); border-color: var(--unc); color: var(--unc); }}
  .modal {{
    display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.85);
    z-index: 100; align-items: center; justify-content: center; padding: 20px;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 92vh; border-radius: 6px; background: #000; }}
  .empty-state {{ text-align: center; padding: 36px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{title_text}</h1>
    <div class="sub">完全离线匿名复核 · 全部人像已做头部模糊 · 快捷键：1=相同 / 2=不同 / 3=无法判断 / 0=清除 / ←→=切换</div>
  </header>

  <div class="banner">
    <strong>指标说明：</strong>本工具仅统计<strong>已审覆盖率</strong>与<strong>预测边精确率</strong>（相同 ÷ (相同 + 不同)）；已预测边并非完整候选集合，<strong>不计算召回率或 F1</strong>。
  </div>

  <div class="kpi-row" id="kpi-row"></div>
  <div class="scene-table-wrap"><table id="scene-table"></table></div>

  <div class="toolbar">
    <select id="filter-scene"><option value="all">全部场景</option></select>
    <select id="filter-status">
      <option value="all">全部状态</option>
      <option value="pending">仅未审</option>
      <option value="reviewed">仅已审</option>
      <option value="same_person">相同</option>
      <option value="diff_person">不同</option>
      <option value="uncertain">无法判断</option>
    </select>
    <span class="spacer"></span>
    <button class="btn btn-primary" id="btn-export">导出 CSV</button>
    <button class="btn" id="btn-import">导入 / 复读 CSV</button>
    <input type="file" id="file-import" accept=".csv,text/csv" style="display:none">
    <button class="btn btn-danger" id="btn-clear">清除本地缓存</button>
  </div>

  <div class="card" id="case-card"></div>

  <div class="jump-wrap">
    <div class="jump-title">条目快速跳转</div>
    <div class="jump-grid" id="jump-grid"></div>
  </div>
</div>

<div class="modal" id="img-modal"><img id="modal-img" alt="放大预览"></div>
<div class="toast" id="toast"></div>

<script id="review-data" type="application/json">{safe_json}</script>
<script>
(() => {{
  const DATA = JSON.parse(document.getElementById("review-data").textContent);
  const CASES = DATA.cases || [];
  const ENTRY_MAP = new Map(CASES.map(c => [c.case_id, c]));
  const STORAGE_KEY = "b7_offline_review_" + DATA.package_id;
  const LABELS = {{ same_person: "相同", diff_person: "不同", uncertain: "无法判断" }};
  const CSV_MAP = {{
    "": "",
    "same_person": "same_person",
    "diff_person": "diff_person",
    "uncertain": "uncertain",
    "相同": "same_person",
    "不同": "diff_person",
    "无法判断": "uncertain"
  }};
  const SYNC_ZH = {{
    "paired_sync": ["近同步帧对", "badge-sync"],
    "non_overlap": ["非重叠关键帧", "badge-nosync"],
    "no_sync_fallback": ["无近同步帧，独立采样", "badge-warn"]
  }};

  let state = {{}};
  let filteredIds = CASES.map(c => c.case_id);
  let activePos = 0;

  function loadState() {{
    try {{
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {{
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") state = parsed;
      }}
    }} catch (e) {{}}
  }}

  function saveState() {{
    try {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }} catch (e) {{}}
  }}

  function showToast(msg, ms = 3200) {{
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.style.display = "block";
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {{ el.style.display = "none"; }}, ms);
  }}

  function getEntry(id) {{
    if (!state[id]) state[id] = {{ judgment: "", notes: "" }};
    return state[id];
  }}

  function computeGroupStats(items) {{
    const total = items.length;
    let same = 0, diff = 0, unc = 0;
    for (const c of items) {{
      const j = (state[c.case_id] && state[c.case_id].judgment) || "";
      if (j === "same_person") same++;
      else if (j === "diff_person") diff++;
      else if (j === "uncertain") unc++;
    }}
    const reviewed = same + diff + unc;
    const pending = total - reviewed;
    const decisive = same + diff;
    return {{
      total, reviewed, pending, same, diff, unc, decisive,
      coverage: total > 0 ? reviewed / total : 0,
      precision: decisive > 0 ? same / decisive : null
    }};
  }}

  function fmtPct(v) {{
    return v === null ? "—" : (v * 100).toFixed(1) + "%";
  }}

  function renderMetrics() {{
    const ov = computeGroupStats(CASES);
    const kpiHtml = [
      ["总预测边数", ov.total],
      ["已审 / 待审", ov.reviewed + " / " + ov.pending],
      ["已审覆盖率", fmtPct(ov.coverage)],
      ["相同", ov.same],
      ["不同", ov.diff],
      ["无法判断", ov.unc],
      ["预测边精确率", fmtPct(ov.precision)]
    ].map(([l, v]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`).join("");
    document.getElementById("kpi-row").innerHTML = kpiHtml;

    const scenes = [...new Set(CASES.map(c => c.scene))].sort();
    let tbl = "<thead><tr><th>场景</th><th>总数</th><th>已审</th><th>覆盖率</th><th>相同</th><th>不同</th><th>无法判断</th><th>预测边精确率</th></tr></thead><tbody>";
    for (const sc of scenes) {{
      const st = computeGroupStats(CASES.filter(c => c.scene === sc));
      const scLabel = (DATA.scene_labels && DATA.scene_labels[sc]) || sc;
      tbl += `<tr><td>${{esc(scLabel)}} (${{esc(sc)}})</td><td>${{st.total}}</td><td>${{st.reviewed}}</td><td>${{fmtPct(st.coverage)}}</td><td>${{st.same}}</td><td>${{st.diff}}</td><td>${{st.unc}}</td><td>${{fmtPct(st.precision)}}</td></tr>`;
    }}
    tbl += "</tbody>";
    document.getElementById("scene-table").innerHTML = tbl;
  }}

  function esc(s) {{
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }}

  function applyFilters(keepCaseId) {{
    const sc = document.getElementById("filter-scene").value;
    const st = document.getElementById("filter-status").value;
    filteredIds = CASES.filter(c => {{
      if (sc !== "all" && c.scene !== sc) return false;
      const j = (state[c.case_id] && state[c.case_id].judgment) || "";
      if (st === "pending") return j === "";
      if (st === "reviewed") return j !== "";
      if (st !== "all") return j === st;
      return true;
    }}).map(c => c.case_id);
    if (keepCaseId && filteredIds.includes(keepCaseId)) {{
      activePos = filteredIds.indexOf(keepCaseId);
    }} else {{
      activePos = Math.min(activePos, Math.max(0, filteredIds.length - 1));
    }}
    renderAll();
  }}

  function renderSide(camName, frames) {{
    let html = `<div class="side-box"><div class="side-title"><span>${{esc(camName)}}</span><span class="sub">${{frames.length}} 个关键帧（已模糊头部）</span></div><div class="kf-list">`;
    for (let i = 0; i < frames.length; i++) {{
      const f = frames[i];
      html += `<div class="kf">
        <div class="kf-meta"><span>关键帧 #${{i + 1}}</span><span>t = ${{Number(f.t_sec).toFixed(2)}}s</span></div>
        <div class="kf-imgs">
          <img src="${{f.context_img}}" alt="context" data-zoom="1">
          <img src="${{f.tight_img}}" alt="crop" data-zoom="1">
        </div>
      </div>`;
    }}
    html += "</div></div>";
    return html;
  }}

  function renderCard() {{
    const card = document.getElementById("case-card");
    if (!filteredIds.length) {{
      card.innerHTML = `<div class="empty-state">当前筛选条件下没有条目。</div>`;
      return;
    }}
    const cid = filteredIds[activePos];
    const c = ENTRY_MAP.get(cid);
    const entry = getEntry(cid);
    const scLabel = (DATA.scene_labels && DATA.scene_labels[c.scene]) || c.scene;
    const syncInfo = SYNC_ZH[c.sync_mode] || [c.sync_mode, "badge-nosync"];

    card.innerHTML = `
      <div class="card-head">
        <span class="case-id">${{esc(c.case_id)}}</span>
        <span class="badge">${{esc(scLabel)}} (${{esc(c.scene)}})</span>
        <span class="badge">${{esc(c.cam_a)}} ↔ ${{esc(c.cam_b)}}</span>
        <span class="badge ${{syncInfo[1]}}">${{esc(syncInfo[0])}}</span>
        <span class="spacer"></span>
        <span class="sub">第 ${{activePos + 1}} / ${{filteredIds.length}} 条（当前筛选）</span>
        <button class="btn" id="btn-prev" ${{activePos <= 0 ? "disabled" : ""}}>← 上一条</button>
        <button class="btn" id="btn-next" ${{activePos >= filteredIds.length - 1 ? "disabled" : ""}}>下一条 →</button>
      </div>
      <div class="sides">
        ${{renderSide(c.cam_a, c.frames_a)}}
        ${{renderSide(c.cam_b, c.frames_b)}}
      </div>
      <div class="controls">
        <button class="j-btn same ${{entry.judgment === "same_person" ? "active" : ""}}" data-j="same_person">[1] 相同</button>
        <button class="j-btn diff ${{entry.judgment === "diff_person" ? "active" : ""}}" data-j="diff_person">[2] 不同</button>
        <button class="j-btn unc ${{entry.judgment === "uncertain" ? "active" : ""}}" data-j="uncertain">[3] 无法判断</button>
        <button class="btn" data-j="">[0] 清除</button>
        <span class="spacer"></span>
        <span class="sub">当前结论：<strong>${{entry.judgment ? LABELS[entry.judgment] : "未审"}}</strong></span>
      </div>
      <textarea class="notes" id="case-notes" placeholder="可选备注（例如：遮挡严重、衣着清晰等）">${{esc(entry.notes || "")}}</textarea>
    `;

    card.querySelectorAll("button[data-j]").forEach(btn => {{
      btn.addEventListener("click", () => setJudgment(cid, btn.getAttribute("data-j")));
    }});
    const prevBtn = document.getElementById("btn-prev");
    const nextBtn = document.getElementById("btn-next");
    if (prevBtn) prevBtn.addEventListener("click", () => {{ if (activePos > 0) {{ activePos--; renderAll(); }} }});
    if (nextBtn) nextBtn.addEventListener("click", () => {{ if (activePos < filteredIds.length - 1) {{ activePos++; renderAll(); }} }});
    document.getElementById("case-notes").addEventListener("input", ev => {{
      getEntry(cid).notes = ev.target.value;
      saveState();
    }});
    card.querySelectorAll("img[data-zoom]").forEach(img => {{
      img.addEventListener("click", () => {{
        document.getElementById("modal-img").src = img.src;
        document.getElementById("img-modal").classList.add("open");
      }});
    }});
  }}

  function renderJump() {{
    const grid = document.getElementById("jump-grid");
    const curId = filteredIds[activePos];
    grid.innerHTML = filteredIds.map((id, i) => {{
      const j = (state[id] && state[id].judgment) || "";
      const cls = ["j-dot"];
      if (j === "same_person") cls.push("same");
      else if (j === "diff_person") cls.push("diff");
      else if (j === "uncertain") cls.push("unc");
      if (id === curId) cls.push("cur");
      const shortNum = id.replace(/^.*_/, "");
      return `<button class="${{cls.join(" ")}}" data-pos="${{i}}" title="${{esc(id)}}">${{esc(shortNum)}}</button>`;
    }}).join("");
    grid.querySelectorAll("button[data-pos]").forEach(b => {{
      b.addEventListener("click", () => {{
        activePos = Number(b.getAttribute("data-pos"));
        renderAll();
      }});
    }});
  }}

  function renderAll() {{
    renderMetrics();
    renderCard();
    renderJump();
  }}

  function setJudgment(cid, value) {{
    getEntry(cid).judgment = value;
    saveState();
    renderAll();
  }}

  function csvQuote(v) {{
    const s = String(v == null ? "" : v);
    if (/[",\\r\\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }}

  function exportCsv() {{
    const lines = ["case_id,scene,cam_a,cam_b,judgment,notes"];
    for (const c of CASES) {{
      const e = getEntry(c.case_id);
      lines.push([c.case_id, c.scene, c.cam_a, c.cam_b, e.judgment || "", e.notes || ""].map(csvQuote).join(","));
    }}
    const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n") + "\\r\\n"], {{ type: "text/csv;charset=utf-8;" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "b7_review_sheet.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("已导出 b7_review_sheet.csv");
  }}

  function parseCsv(text) {{
    const clean = text.replace(/^\\uFEFF/, "");
    const rows = [];
    let row = [];
    let cell = "";
    let inQuotes = false;
    for (let i = 0; i < clean.length; i++) {{
      const ch = clean[i];
      if (inQuotes) {{
        if (ch === '"') {{
          if (clean[i + 1] === '"') {{ cell += '"'; i++; }}
          else inQuotes = false;
        }} else {{
          cell += ch;
        }}
      }} else {{
        if (ch === '"') inQuotes = true;
        else if (ch === ',') {{ row.push(cell); cell = ""; }}
        else if (ch === '\\r') {{
          if (clean[i + 1] === '\\n') i++;
          row.push(cell); rows.push(row); row = []; cell = "";
        }} else if (ch === '\\n') {{
          row.push(cell); rows.push(row); row = []; cell = "";
        }} else {{
          cell += ch;
        }}
      }}
    }}
    if (inQuotes) throw new Error("CSV 引号未闭合");
    if (cell.length > 0 || row.length > 0) {{ row.push(cell); rows.push(row); }}
    return rows.filter(r => !(r.length === 1 && r[0].trim() === ""));
  }}

  function importCsvText(text) {{
    const rows = parseCsv(text);
    if (rows.length < 2) throw new Error("CSV 内容为空或缺少数据行");
    const header = rows[0].map(h => h.trim());
    const idxId = header.indexOf("case_id");
    const idxJ = header.indexOf("judgment");
    const idxN = header.indexOf("notes");
    if (idxId < 0 || idxJ < 0) throw new Error("CSV 缺少必需列：case_id 或 judgment");

    const seen = new Set();
    const nextState = {{}};
    for (let i = 1; i < rows.length; i++) {{
      const r = rows[i];
      const cid = String(r[idxId] || "").trim();
      if (!ENTRY_MAP.has(cid)) throw new Error(`第 ${{i + 1}} 行包含未知编号：${{cid}}`);
      if (seen.has(cid)) throw new Error(`第 ${{i + 1}} 行存在重复编号：${{cid}}`);
      seen.add(cid);
      const rawJ = String(r[idxJ] || "").trim();
      const mapped = Object.prototype.hasOwnProperty.call(CSV_MAP, rawJ)
        ? CSV_MAP[rawJ]
        : (Object.prototype.hasOwnProperty.call(CSV_MAP, rawJ.toLowerCase()) ? CSV_MAP[rawJ.toLowerCase()] : undefined);
      if (mapped === undefined) throw new Error(`第 ${{i + 1}} 行（${{cid}}）结论无效：${{rawJ}}`);
      const notes = idxN >= 0 ? String(r[idxN] || "") : "";
      nextState[cid] = {{ judgment: mapped, notes }};
    }}
    if (seen.size !== CASES.length) {{
      throw new Error(`CSV 行数不完整：仅包含 ${{seen.size}} / ${{CASES.length}} 条记录`);
    }}
    state = nextState;
    saveState();
    applyFilters();
    const ov = computeGroupStats(CASES);
    showToast(`导入成功：已审 ${{ov.reviewed}}/${{ov.total}}（覆盖率 ${{fmtPct(ov.coverage)}}，预测边精确率 ${{fmtPct(ov.precision)}}）`, 4200);
  }}

  // Initialize scene filter
  const scSelect = document.getElementById("filter-scene");
  [...new Set(CASES.map(c => c.scene))].sort().forEach(sc => {{
    const opt = document.createElement("option");
    opt.value = sc;
    opt.textContent = ((DATA.scene_labels && DATA.scene_labels[sc]) || sc) + " (" + sc + ")";
    scSelect.appendChild(opt);
  }});

  loadState();
  scSelect.addEventListener("change", () => applyFilters());
  document.getElementById("filter-status").addEventListener("change", () => applyFilters());
  document.getElementById("btn-export").addEventListener("click", exportCsv);
  document.getElementById("btn-import").addEventListener("click", () => document.getElementById("file-import").click());
  document.getElementById("file-import").addEventListener("change", ev => {{
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {{
      try {{ importCsvText(String(reader.result || "")); }}
      catch (err) {{ showToast("导入失败：" + err.message, 5000); }}
      ev.target.value = "";
    }};
    reader.readAsText(file, "utf-8");
  }});
  document.getElementById("btn-clear").addEventListener("click", () => {{
    if (!confirm("确定清除当前浏览器本地缓存的复核记录吗？（不影响已导出的 CSV）")) return;
    state = {{}};
    try {{ localStorage.removeItem(STORAGE_KEY); }} catch (e) {{}}
    applyFilters();
    showToast("已清除本地缓存");
  }});

  document.getElementById("img-modal").addEventListener("click", () => {{
    document.getElementById("img-modal").classList.remove("open");
  }});

  document.addEventListener("keydown", ev => {{
    if (ev.key === "Escape") {{
      document.getElementById("img-modal").classList.remove("open");
      return;
    }}
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT") return;
    if (!filteredIds.length) return;
    const cid = filteredIds[activePos];
    if (ev.key === "1") setJudgment(cid, "same_person");
    else if (ev.key === "2") setJudgment(cid, "diff_person");
    else if (ev.key === "3") setJudgment(cid, "uncertain");
    else if (ev.key === "0") setJudgment(cid, "");
    else if (ev.key === "ArrowLeft" && activePos > 0) {{ activePos--; renderAll(); }}
    else if (ev.key === "ArrowRight" && activePos < filteredIds.length - 1) {{ activePos++; renderAll(); }}
  }});

  applyFilters();
}})();
</script>
</body>
</html>
"""


def audit_public_artifacts(out_dir: Path, mapping_data: dict[str, Any]) -> None:
    """Assert zero image files on disk and zero leakage tokens in public review artifacts."""
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            raise RuntimeError(f"Privacy violation: standalone image file found in output dir: {p}")

    secret_keys: set[str] = set()
    for c in mapping_data.get("cases", {}).values():
        for fld in ("src_key", "dst_key", "side_a_key", "side_b_key"):
            val = c.get(fld)
            if val:
                secret_keys.add(str(val))
        for list_fld in ("src_member_keys", "dst_member_keys"):
            for val in c.get(list_fld, ()):
                if val:
                    secret_keys.add(str(val))

    for name in (REVIEW_HTML_NAME, REVIEW_CSV_NAME, REVIEW_README_NAME):
        fpath = out_dir / name
        raw_text = fpath.read_text(encoding="utf-8-sig" if name.endswith(".csv") else "utf-8")
        text = BASE64_DATA_URI_RE.sub("[IMAGE_DATA_URI]", raw_text)
        for token in FORBIDDEN_PUBLIC_TOKENS:
            if token in text:
                raise RuntimeError(f"Anti-leakage violation: forbidden token '{token}' found in {name}")
        leak_match = RAW_TRACKLET_LEAK_RE.search(text)
        if leak_match:
            raise RuntimeError(
                f"Anti-leakage violation: raw tracklet pattern '{leak_match.group(0)}' found in {name}"
            )
        for sk in secret_keys:
            if sk in text:
                raise RuntimeError(f"Anti-leakage violation: private key '{sk}' leaked into {name}")
        if name == REVIEW_HTML_NAME and EXTERNAL_URL_RE.search(text):
            raise RuntimeError("Offline violation: external http(s) URL found in review.html")


def build_review_package(
    run_dirs: list[Path],
    out_dir: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    limit: int | None = None,
    frames_per_side: int = 3,
    seed: int = 20261229,
    head_ratio: float = 0.25,
    blur_kernel: int = 31,
    jpeg_quality: int = 82,
) -> dict[str, Any]:
    if not run_dirs:
        raise ValueError("At least one input run directory is required.")
    resolved_runs = [Path(r).resolve() for r in run_dirs]
    resolved_out = Path(out_dir).resolve()

    if resolved_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {resolved_out}")
    for rdir in resolved_runs:
        if not rdir.is_dir():
            raise FileNotFoundError(f"Input run directory does not exist: {rdir}")
        if _is_within_or_equal(resolved_out, rdir) or _is_within_or_equal(rdir, resolved_out):
            raise ValueError(f"Output directory '{resolved_out}' must not overlap input run '{rdir}'")

    bundles = [load_run_bundle(rdir, project_root) for rdir in resolved_runs]
    selected = _select_edges_balanced(bundles, limit=limit, seed=seed)
    if not selected:
        raise ValueError("No cross-camera predicted links found across the specified runs.")

    # Plan keyframes & group frame read requests per (run_idx, cam_id).
    requests_plan: dict[tuple[int, str], dict[int, list[dict[str, Any]]]] = {}
    case_specs: list[dict[str, Any]] = []
    pad_w = max(3, len(str(len(selected))))
    for idx, (r_idx, edge) in enumerate(selected, start=1):
        case_id = f"EDGE_{idx:0{pad_w}d}"
        bundle = bundles[r_idx]
        cm_a = bundle["cam_meta"][edge["cam_a"]]
        cm_b = bundle["cam_meta"][edge["cam_b"]]
        dim_a = (int(cm_a.get("width", 0)), int(cm_a.get("height", 0)))
        dim_b = (int(cm_b.get("width", 0)), int(cm_b.get("height", 0)))
        sel_a, sel_b, sync_mode = select_keyframes(
            edge["obs_a"],
            edge["obs_b"],
            overlap=edge["overlap"],
            frames_per_side=frames_per_side,
            dim_a=dim_a,
            dim_b=dim_b,
        )

        req_ids_a: list[str] = []
        for k_i, obs in enumerate(sel_a):
            rid = f"{case_id}_A_{k_i}"
            req_ids_a.append(rid)
            requests_plan.setdefault((r_idx, edge["cam_a"]), {}).setdefault(int(obs["frame_idx"]), []).append(
                {
                    "req_id": rid,
                    "source_frame": obs["source_frame"],
                    "timestamp_sec": obs["timestamp_sec"],
                    "bbox_xyxy": obs["bbox_xyxy"],
                }
            )
        req_ids_b: list[str] = []
        for k_i, obs in enumerate(sel_b):
            rid = f"{case_id}_B_{k_i}"
            req_ids_b.append(rid)
            requests_plan.setdefault((r_idx, edge["cam_b"]), {}).setdefault(int(obs["frame_idx"]), []).append(
                {
                    "req_id": rid,
                    "source_frame": obs["source_frame"],
                    "timestamp_sec": obs["timestamp_sec"],
                    "bbox_xyxy": obs["bbox_xyxy"],
                }
            )

        case_specs.append(
            {
                "case_id": case_id,
                "bundle_idx": r_idx,
                "edge": edge,
                "sync_mode": sync_mode,
                "sel_a": sel_a,
                "sel_b": sel_b,
                "req_ids_a": req_ids_a,
                "req_ids_b": req_ids_b,
            }
        )

    # Render one camera at a time, one frame at a time (low RAM, zero clear images on disk).
    rendered_all: dict[str, dict[str, Any]] = {}
    source_modes_used: dict[str, str] = {}
    for (r_idx, cam_id), reqs_by_frame in sorted(requests_plan.items()):
        bundle = bundles[r_idx]
        src_path, src_mode = bundle["cam_sources"][cam_id]
        source_modes_used[f"{bundle['run_name']}:{cam_id}"] = f"{src_mode}:{src_path}"
        all_boxes_cam = {
            fidx: boxes
            for (c_id, fidx), boxes in bundle["all_boxes_by_cam_frame"].items()
            if c_id == cam_id
        }
        rendered_cam = _render_camera_requests(
            src_path,
            src_mode,
            reqs_by_frame,
            all_boxes_cam,
            head_ratio=head_ratio,
            blur_kernel=blur_kernel,
            jpeg_quality=jpeg_quality,
        )
        rendered_all.update(rendered_cam)

    # Build public HTML payload and private mapping.
    digest_seed = hashlib.sha256(
        json.dumps(
            [(c["case_id"], c["edge"]["run_name"], c["edge"]["src_key"], c["edge"]["dst_key"]) for c in case_specs],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:12]
    package_id = f"b7rev_{digest_seed}"

    public_cases: list[dict[str, Any]] = []
    private_cases: dict[str, dict[str, Any]] = {}
    scene_counts: dict[str, int] = {}
    for spec in case_specs:
        edge = spec["edge"]
        cid = spec["case_id"]
        scene_counts[edge["scene"]] = scene_counts.get(edge["scene"], 0) + 1
        public_cases.append(
            {
                "case_id": cid,
                "scene": edge["scene"],
                "cam_a": edge["cam_a"],
                "cam_b": edge["cam_b"],
                "sync_mode": spec["sync_mode"],
                "frames_a": [rendered_all[rid] for rid in spec["req_ids_a"]],
                "frames_b": [rendered_all[rid] for rid in spec["req_ids_b"]],
            }
        )
        private_cases[cid] = {
            "run_name": edge["run_name"],
            "scene": edge["scene"],
            "cam_a": edge["cam_a"],
            "cam_b": edge["cam_b"],
            "src_key": edge["src_key"],
            "dst_key": edge["dst_key"],
            "side_a_key": edge["side_a_key"],
            "side_b_key": edge["side_b_key"],
            "src_member_keys": edge["src_member_keys"],
            "dst_member_keys": edge["dst_member_keys"],
            "sampled_frames_a": [
                {"frame_idx": int(o["frame_idx"]), "source_frame": o["source_frame"]} for o in spec["sel_a"]
            ],
            "sampled_frames_b": [
                {"frame_idx": int(o["frame_idx"]), "source_frame": o["source_frame"]} for o in spec["sel_b"]
            ],
        }

    generated_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    html_payload = {
        "package_id": package_id,
        "generated_at": generated_at,
        "scene_labels": {s: scene_display_zh(s) for s in scene_counts},
        "cases": public_cases,
    }
    mapping_data = {
        "package_id": package_id,
        "generated_at": generated_at,
        "seed": int(seed),
        "limit": limit,
        "frames_per_side": int(frames_per_side),
        "head_ratio": float(head_ratio),
        "blur_kernel": int(blur_kernel),
        "total_predicted_edges": len(public_cases),
        "scene_counts": scene_counts,
        "runs": [
            {
                "run_name": b["run_name"],
                "available_links": len(b["edges"]),
            }
            for b in bundles
        ],
        "source_modes_used": source_modes_used,
        "cases": private_cases,
    }

    private_dir = resolved_out / PRIVATE_SUBDIR_NAME
    private_dir.mkdir(parents=True, exist_ok=False)
    (resolved_out / REVIEW_HTML_NAME).write_text(_build_review_html(html_payload), encoding="utf-8")
    _write_blank_csv(resolved_out / REVIEW_CSV_NAME, public_cases)
    _write_reviewer_readme(resolved_out / REVIEW_README_NAME, len(public_cases), scene_counts)
    (private_dir / PRIVATE_MAPPING_NAME).write_text(
        json.dumps(mapping_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    audit_public_artifacts(resolved_out, mapping_data)

    return {
        "out_dir": str(resolved_out),
        "package_id": package_id,
        "total_cases": len(public_cases),
        "scene_counts": scene_counts,
        "html_bytes": (resolved_out / REVIEW_HTML_NAME).stat().st_size,
        "source_modes_used": source_modes_used,
    }


def _assert_no_forbidden_metric_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if "recall" in kl or "f1" in kl:
                raise RuntimeError(f"Forbidden metric key detected at {path}.{k}")
            _assert_no_forbidden_metric_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_forbidden_metric_keys(item, f"{path}[{i}]")


def _summarize_counts(total: int, same: int, diff: int, unc: int) -> dict[str, Any]:
    reviewed = same + diff + unc
    pending = total - reviewed
    decisive = same + diff
    return {
        "total_predicted_edges": total,
        "reviewed_count": reviewed,
        "pending_count": pending,
        "reviewed_coverage": round(reviewed / total, 6) if total > 0 else 0.0,
        "same_person_count": same,
        "diff_person_count": diff,
        "uncertain_count": unc,
        "decisive_count": decisive,
        "review_complete": bool(total > 0 and pending == 0),
        "predicted_edge_precision": round(same / decisive, 6) if decisive > 0 else None,
    }


def score_review_csv(
    csv_path: Path,
    mapping_path: Path | None = None,
) -> dict[str, Any]:
    """Read back a review CSV strictly read-only and compute ONLY coverage & precision."""
    csv_file = Path(csv_path).resolve()
    if not csv_file.is_file():
        raise FileNotFoundError(f"Review CSV not found: {csv_file}")
    if mapping_path is None:
        map_file = csv_file.parent / PRIVATE_SUBDIR_NAME / PRIVATE_MAPPING_NAME
    else:
        map_file = Path(mapping_path).resolve()
    if not map_file.is_file():
        raise FileNotFoundError(f"Private mapping JSON not found: {map_file}")

    mapping = json.loads(map_file.read_text(encoding="utf-8"))
    expected_cases: dict[str, dict[str, Any]] = dict(mapping.get("cases") or {})
    if not expected_cases:
        raise ValueError(f"Mapping contains no cases: {map_file}")

    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [fn.strip() for fn in (reader.fieldnames or [])]
        if "case_id" not in fieldnames or "judgment" not in fieldnames:
            raise ValueError(f"CSV must contain 'case_id' and 'judgment' columns; got {fieldnames}")
        seen: set[str] = set()
        judgments: dict[str, str] = {}
        for row_num, row in enumerate(reader, start=2):
            cid = str(row.get("case_id") or "").strip()
            if not cid:
                raise ValueError(f"Row {row_num}: empty case_id")
            if cid in seen:
                raise ValueError(f"Row {row_num}: duplicate case_id '{cid}'")
            if cid not in expected_cases:
                raise ValueError(f"Row {row_num}: unknown case_id '{cid}'")
            seen.add(cid)

            exp = expected_cases[cid]
            for meta_col in ("scene", "cam_a", "cam_b"):
                if meta_col in fieldnames:
                    actual_val = str(row.get(meta_col) or "").strip()
                    if actual_val != str(exp[meta_col]):
                        raise ValueError(
                            f"Row {row_num} ({cid}): '{meta_col}' mismatch "
                            f"(got '{actual_val}', expected '{exp[meta_col]}')"
                        )

            raw_j = str(row.get("judgment") or "").strip()
            norm_j = JUDGMENT_MAP.get(raw_j)
            if norm_j is None:
                norm_j = JUDGMENT_MAP.get(raw_j.lower())
            if norm_j is None:
                raise ValueError(
                    f"Row {row_num} ({cid}): invalid judgment '{raw_j}'. "
                    "Allowed: '', 'same_person', 'diff_person', 'uncertain', '相同', '不同', '无法判断'."
                )
            judgments[cid] = norm_j

    missing = sorted(set(expected_cases.keys()) - seen)
    if missing:
        raise ValueError(f"CSV is missing {len(missing)} case_id row(s): {missing[:10]}")

    overall_same = sum(1 for j in judgments.values() if j == "same_person")
    overall_diff = sum(1 for j in judgments.values() if j == "diff_person")
    overall_unc = sum(1 for j in judgments.values() if j == "uncertain")

    scenes = sorted({str(c["scene"]) for c in expected_cases.values()})
    by_scene: dict[str, dict[str, Any]] = {}
    for sc in scenes:
        sc_ids = [cid for cid, meta in expected_cases.items() if str(meta["scene"]) == sc]
        s_same = sum(1 for cid in sc_ids if judgments[cid] == "same_person")
        s_diff = sum(1 for cid in sc_ids if judgments[cid] == "diff_person")
        s_unc = sum(1 for cid in sc_ids if judgments[cid] == "uncertain")
        by_scene[sc] = _summarize_counts(len(sc_ids), s_same, s_diff, s_unc)

    result: dict[str, Any] = {
        "package_id": mapping.get("package_id"),
        "csv_path": str(csv_file),
        "mapping_path": str(map_file),
        "metrics_policy": METRICS_POLICY_NOTE,
        "overall": _summarize_counts(len(expected_cases), overall_same, overall_diff, overall_unc),
        "by_scene": by_scene,
    }
    _assert_no_forbidden_metric_keys(result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline anonymous human review tool for B7 cross-camera predicted edges "
        "(reports ONLY reviewed_coverage and predicted_edge_precision; never Recall/F1)."
    )
    parser.add_argument("--runs", nargs="+", help="One or more run directories (e.g. outputs/scout_corridor_b7 outputs/scout_plaza_b7).")
    parser.add_argument("--out", help="New output directory for offline review package (must not exist).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of sampled edges across runs.")
    parser.add_argument("--frames-per-side", type=int, default=3, help="Key frames per camera side (default: 3).")
    parser.add_argument("--seed", type=int, default=20261229, help="Deterministic sampling/shuffle seed.")
    parser.add_argument("--head-ratio", type=float, default=0.25, help="Top head ratio blurred in memory (default: 0.25).")
    parser.add_argument("--blur-kernel", type=int, default=31, help="Odd Gaussian kernel size for head blur (default: 31).")
    parser.add_argument("--jpeg-quality", type=int, default=82, help="In-memory JPEG quality (30-95, default: 82).")
    parser.add_argument("--score", help="Path to a filled review CSV for read-back scoring.")
    parser.add_argument("--mapping", help="Optional path to PRIVATE_KEY_DO_NOT_OPEN/review_mapping.json.")
    parser.add_argument("--score-out", help="Optional new JSON path to save read-back scoring summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    gen_mode = args.runs is not None or args.out is not None
    score_mode = args.score is not None

    if gen_mode and score_mode:
        parser.error("Choose either generation mode (--runs ... --out ...) or scoring mode (--score ...), not both.")
    if not gen_mode and not score_mode:
        parser.error("Specify either (--runs ... --out ...) or (--score ...).")

    if gen_mode:
        if not args.runs or not args.out:
            parser.error("Generation mode requires both --runs and --out.")
        run_dirs = [_resolve_cli_path(r, PROJECT_ROOT) for r in args.runs]
        out_dir = _resolve_cli_path(args.out, PROJECT_ROOT)
        summary = build_review_package(
            run_dirs,
            out_dir,
            project_root=PROJECT_ROOT,
            limit=args.limit,
            frames_per_side=args.frames_per_side,
            seed=args.seed,
            head_ratio=args.head_ratio,
            blur_kernel=args.blur_kernel,
            jpeg_quality=args.jpeg_quality,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    csv_path = _resolve_cli_path(args.score, PROJECT_ROOT)
    mapping_path = _resolve_cli_path(args.mapping, PROJECT_ROOT) if args.mapping else None
    result = score_review_csv(csv_path, mapping_path=mapping_path)
    if args.score_out:
        score_out = _resolve_cli_path(args.score_out, PROJECT_ROOT)
        if score_out.exists():
            raise FileExistsError(f"Refusing to overwrite existing score output: {score_out}")
        score_out.parent.mkdir(parents=True, exist_ok=True)
        score_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
