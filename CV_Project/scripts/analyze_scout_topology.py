"""Analyze all 25 SCOUT cameras' calibrations, timestamps, MOT GT schema, and cross-camera clusters."""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

SCOUT_DIR = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"
OUT_JSON = PROJECT_ROOT / "experiments" / "logs" / "scout_topology_analysis.json"


def _cam_sort_key(cam_id: str) -> int:
    try:
        return int(cam_id.split("_")[-1])
    except Exception:
        return 999


def inspect_schemas() -> dict[str, Any]:
    cal_sample = SCOUT_DIR / "calibrations" / "cam_0.json"
    ts_sample = SCOUT_DIR / "timestamps" / "timestamps_sequence_1.json"
    mot_sample = SCOUT_DIR / "annotations" / "mot_format" / "sequence_1" / "cam_0.txt"

    cal_data = json.loads(cal_sample.read_text(encoding="utf-8")) if cal_sample.is_file() else {}
    ts_data = json.loads(ts_sample.read_text(encoding="utf-8")) if ts_sample.is_file() else {}
    ts_preview: Any
    if isinstance(ts_data, dict):
        keys = list(ts_data.keys())[:3]
        ts_preview = {"type": "dict", "len": len(ts_data), "sample_keys": keys}
        k0 = keys[0] if keys else None
        if k0 is not None:
            v0 = ts_data[k0]
            if isinstance(v0, list):
                ts_preview["first_value_type"] = f"list(len={len(v0)})"
                ts_preview["first_value_sample"] = v0[:3]
            elif isinstance(v0, dict):
                vk = list(v0.keys())[:3]
                ts_preview["first_value_type"] = f"dict(len={len(v0)})"
                ts_preview["first_value_sample"] = {kk: v0[kk] for kk in vk}
            else:
                ts_preview["first_value_sample"] = v0
    elif isinstance(ts_data, list):
        ts_preview = {"type": "list", "len": len(ts_data), "sample": ts_data[:3]}
    else:
        ts_preview = {"type": str(type(ts_data))}

    mot_lines: list[str] = []
    if mot_sample.is_file():
        with mot_sample.open("r", encoding="utf-8") as f:
            for _ in range(5):
                line = f.readline().strip()
                if not line:
                    break
                mot_lines.append(line)

    print("=== Schema Inspection ===")
    print("calibrations/cam_0.json:")
    print(json.dumps(cal_data, indent=2)[:1000])
    print("timestamps_sequence_1.json preview:")
    print(json.dumps(ts_preview, indent=2)[:800])
    print("mot_format/sequence_1/cam_0.txt first 5 lines:")
    for ln in mot_lines:
        print(" ", ln)

    return {"calibration_cam0": cal_data, "timestamps_seq1_preview": ts_preview, "mot_sample_lines": mot_lines}


def _extract_cam_pos(cal_data: dict[str, Any]) -> list[float] | None:
    for key in ("t", "tvec", "position", "camera_position", "cam_pos"):
        if key in cal_data and isinstance(cal_data[key], list) and len(cal_data[key]) == 3:
            if key in ("position", "camera_position", "cam_pos"):
                return [float(x) for x in cal_data[key]]
    # Standard extrinsics: X_cam = R X_world + t => cam center in world = -R^T t
    R_raw = cal_data.get("R") or cal_data.get("rotation")
    t_raw = cal_data.get("t") or cal_data.get("tvec") or cal_data.get("translation")
    if R_raw is not None and t_raw is not None:
        try:
            R = np.asarray(R_raw, dtype=np.float64).reshape(3, 3)
            t = np.asarray(t_raw, dtype=np.float64).reshape(3)
            pos = -(R.T @ t)
            return [round(float(x), 3) for x in pos]
        except Exception:
            pass
    return None


def load_cam_positions() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    cal_dir = SCOUT_DIR / "calibrations"
    if not cal_dir.is_dir():
        return out
    for p in sorted(cal_dir.glob("cam_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            pos = _extract_cam_pos(d)
            if pos is not None:
                out[p.stem] = pos
        except Exception:
            continue
    return out


def parse_mot_file(path: Path) -> dict[str, Any]:
    frames_seen: dict[int, int] = defaultdict(int)
    id_min_f: dict[int, int] = {}
    id_max_f: dict[int, int] = {}
    heights: list[float] = []
    total_boxes = 0
    delimiter = ","

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if total_boxes == 0 and "," not in line and " " in line:
                delimiter = " "
            parts = [p.strip() for p in (line.split(",") if delimiter == "," else line.split()) if p.strip()]
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            pid = int(float(parts[1]))
            bh = float(parts[5])
            total_boxes += 1
            frames_seen[frame_id] += 1
            if pid not in id_min_f or frame_id < id_min_f[pid]:
                id_min_f[pid] = frame_id
            if pid not in id_max_f or frame_id > id_max_f[pid]:
                id_max_f[pid] = frame_id
            if total_boxes % 5 == 0 and bh > 0:
                heights.append(bh)

    min_f = min(frames_seen) if frames_seen else -1
    max_f = max(frames_seen) if frames_seen else -1
    n_frames = len(frames_seen)
    med_h = float(np.median(heights)) if heights else 0.0
    p75_h = float(np.percentile(heights, 75)) if heights else 0.0
    avg_ppf = total_boxes / max(1, n_frames)

    return {
        "cam_id": path.stem,
        "total_boxes": total_boxes,
        "unique_ids": len(id_min_f),
        "frames_with_gt": n_frames,
        "min_frame": min_f,
        "max_frame": max_f,
        "avg_persons_per_frame": round(avg_ppf, 2),
        "median_bbox_h": round(med_h, 1),
        "p75_bbox_h": round(p75_h, 1),
        "id_ranges": {pid: (id_min_f[pid], id_max_f[pid]) for pid in id_min_f},
        "frame_counts": dict(frames_seen),
    }


def analyze_sequence(seq_name: str, cam_positions: dict[str, list[float]]) -> dict[str, Any]:
    seq_dir = SCOUT_DIR / "annotations" / "mot_format" / seq_name
    cam_files = sorted(seq_dir.glob("cam_*.txt"), key=lambda p: _cam_sort_key(p.stem))
    print(f"\n=== Analyzing {seq_name} ({len(cam_files)} cameras) ===")

    cam_parsed: dict[str, dict[str, Any]] = {}
    cam_summary: list[dict[str, Any]] = []
    for fp in cam_files:
        info = parse_mot_file(fp)
        cam_parsed[info["cam_id"]] = info
        row = {k: v for k, v in info.items() if k not in ("id_ranges", "frame_counts")}
        if info["cam_id"] in cam_positions:
            row["world_pos"] = cam_positions[info["cam_id"]]
        cam_summary.append(row)

    cam_summary.sort(key=lambda x: (-x["unique_ids"], -x["median_bbox_h"]))
    print(f"Top 10 cameras in {seq_name} by unique IDs:")
    for r in cam_summary[:10]:
        print(
            f"  {r['cam_id']:<7} ids={r['unique_ids']:>4}  boxes={r['total_boxes']:>7}  "
            f"frames={r['min_frame']}..{r['max_frame']}  avg/f={r['avg_persons_per_frame']:>5.2f}  "
            f"med_h={r['median_bbox_h']:>5.1f}px"
        )

    cam_ids = sorted(cam_parsed.keys(), key=_cam_sort_key)
    pairs: list[dict[str, Any]] = []
    pair_shared: dict[tuple[str, str], int] = {}

    for i in range(len(cam_ids)):
        c1 = cam_ids[i]
        r1 = cam_parsed[c1]["id_ranges"]
        ids1 = set(r1.keys())
        h1 = cam_parsed[c1]["median_bbox_h"]
        for j in range(i + 1, len(cam_ids)):
            c2 = cam_ids[j]
            r2 = cam_parsed[c2]["id_ranges"]
            shared = ids1 & set(r2.keys())
            pair_shared[(c1, c2)] = len(shared)
            if not shared:
                continue
            overlap_cnt = 0
            transit_dts: list[float] = []
            for pid in shared:
                s1, e1 = r1[pid]
                s2, e2 = r2[pid]
                if e1 >= s2 and e2 >= s1:
                    overlap_cnt += 1
                else:
                    gap = max(s2 - e1, s1 - e2) / 10.0  # 10 FPS
                    transit_dts.append(gap)
            dist_m = None
            if c1 in cam_positions and c2 in cam_positions:
                dist_m = round(float(np.linalg.norm(np.asarray(cam_positions[c1]) - np.asarray(cam_positions[c2]))), 2)
            h2 = cam_parsed[c2]["median_bbox_h"]
            pairs.append(
                {
                    "cam_a": c1,
                    "cam_b": c2,
                    "shared_ids": len(shared),
                    "overlap_ids": overlap_cnt,
                    "transit_ids": len(transit_dts),
                    "median_transit_sec": round(float(np.median(transit_dts)), 2) if transit_dts else None,
                    "dist_m": dist_m,
                    "med_h_a": h1,
                    "med_h_b": h2,
                    "min_med_h": min(h1, h2),
                }
            )

    pairs.sort(key=lambda x: (-x["shared_ids"], -x["min_med_h"]))
    print(f"\nTop 15 camera pairs in {seq_name} by shared IDs:")
    for p in pairs[:15]:
        print(
            f"  {p['cam_a']:<6}<->{p['cam_b']:<6} shared={p['shared_ids']:>4}  "
            f"overlap={p['overlap_ids']:>4}  transit={p['transit_ids']:>4} "
            f"(med_dt={p['median_transit_sec']}s)  min_h={p['min_med_h']:>5.1f}px  dist={p['dist_m']}m"
        )

    # Clear-scale pairs (both cameras median bbox height >= 110 px)
    clear_pairs = [p for p in pairs if p["min_med_h"] >= 110.0]
    clear_pairs.sort(key=lambda x: (-x["shared_ids"], -x["min_med_h"]))
    print(f"\nTop 10 CLEAR-SCALE pairs (min_med_h >= 110px) in {seq_name}:")
    for p in clear_pairs[:10]:
        print(
            f"  {p['cam_a']:<6}<->{p['cam_b']:<6} shared={p['shared_ids']:>4}  "
            f"overlap={p['overlap_ids']:>4}  transit={p['transit_ids']:>4}  "
            f"h=({p['med_h_a']},{p['med_h_b']})px  dist={p['dist_m']}m"
        )

    # Find top 3-cam and 4-cam clusters among top 12 cameras (scoring shared IDs & scale)
    candidate_pool = [r["cam_id"] for r in sorted(cam_summary, key=lambda x: -(x["unique_ids"] * min(1.5, x["median_bbox_h"] / 120.0)))[:12]]

    def score_cluster(cluster: tuple[str, ...]) -> dict[str, Any]:
        edge_sum = 0
        min_edge = 10**9
        for a, b in itertools.combinations(sorted(cluster, key=_cam_sort_key), 2):
            s = pair_shared.get((a, b), 0)
            edge_sum += s
            min_edge = min(min_edge, s)
        id_sets = [set(cam_parsed[c]["id_ranges"].keys()) for c in cluster]
        in_at_least_2 = sum(1 for pid in set().union(*id_sets) if sum(1 for s in id_sets if pid in s) >= 2)
        in_all = len(set.intersection(*id_sets)) if id_sets else 0
        min_h = min(cam_parsed[c]["median_bbox_h"] for c in cluster)
        return {
            "cameras": sorted(cluster, key=_cam_sort_key),
            "ids_in_2plus": in_at_least_2,
            "ids_in_all": in_all,
            "edge_shared_sum": edge_sum,
            "min_pair_shared": min_edge,
            "min_med_h": min_h,
        }

    clusters_3 = sorted((score_cluster(c) for c in itertools.combinations(candidate_pool, 3)), key=lambda x: (-x["ids_in_2plus"], -x["min_med_h"]))[:5]
    clusters_4 = sorted((score_cluster(c) for c in itertools.combinations(candidate_pool, 4)), key=lambda x: (-x["ids_in_2plus"], -x["min_med_h"]))[:5]

    print(f"\nTop 3-cam clusters in {seq_name}:")
    for cl in clusters_3:
        print(f"  {cl['cameras']} ids_2+={cl['ids_in_2plus']} ids_all={cl['ids_in_all']} min_pair={cl['min_pair_shared']} min_h={cl['min_med_h']}px")

    # Sliding 1200-frame (120s) windows on best 3-cam cluster
    best_windows: list[dict[str, Any]] = []
    if clusters_3:
        best_cams = clusters_3[0]["cameras"]
        max_f = max(cam_parsed[c]["max_frame"] for c in best_cams)
        win = 1200
        step = 600
        for start_f in range(0, max(1, max_f - win + 1), step):
            end_f = start_f + win - 1
            active_sets = []
            box_sum = 0
            for c in best_cams:
                fc = cam_parsed[c]["frame_counts"]
                box_sum += sum(cnt for fi, cnt in fc.items() if start_f <= fi <= end_f)
                aset = {pid for pid, (sf, ef) in cam_parsed[c]["id_ranges"].items() if ef >= start_f and sf <= end_f}
                active_sets.append(aset)
            shared_win = sum(1 for pid in set().union(*active_sets) if sum(1 for s in active_sets if pid in s) >= 2)
            all_win = len(set.intersection(*active_sets))
            best_windows.append(
                {
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "duration_sec": 120,
                    "boxes_total": box_sum,
                    "shared_ids_2plus": shared_win,
                    "shared_ids_all": all_win,
                    "per_cam_ids": [len(s) for s in active_sets],
                }
            )
        best_windows.sort(key=lambda x: (-x["shared_ids_2plus"], -x["boxes_total"]))
        print(f"\nTop 5 120s (1200-frame) windows for {best_cams} in {seq_name}:")
        for w in best_windows[:5]:
            print(
                f"  frames {w['start_frame']:>5}..{w['end_frame']:<5}  shared_2+={w['shared_ids_2plus']:>3}  "
                f"all={w['shared_ids_all']:>3}  boxes={w['boxes_total']:>6}  per_cam_ids={w['per_cam_ids']}"
            )

    return {
        "sequence": seq_name,
        "cameras": cam_summary,
        "top_pairs": pairs[:30],
        "top_clear_pairs": clear_pairs[:20],
        "top_clusters_3": clusters_3,
        "top_clusters_4": clusters_4,
        "best_3cam_windows_1200f": best_windows[:10],
    }


def main() -> int:
    schemas = inspect_schemas()
    cam_positions = load_cam_positions()
    print(f"\nLoaded 3D camera positions for {len(cam_positions)} cameras.")

    results = {
        "schemas": schemas,
        "camera_positions": cam_positions,
        "sequences": {},
    }
    for seq in ("sequence_1", "sequence_2"):
        seq_dir = SCOUT_DIR / "annotations" / "mot_format" / seq
        if seq_dir.is_dir():
            results["sequences"][seq] = analyze_sequence(seq, cam_positions)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[scout-topology] Saved full analysis to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
