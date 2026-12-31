"""Trajectory, ROI occupancy, dwell-time, topology flow, and spatial heatmap analytics."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.analytics.chart_exporter import export_all_charts  # noqa: E402
from src.data_manager.video_loader import FrameSource, load_cameras_config  # noqa: E402

PALETTE_HEX = [
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#a855f7",
    "#06b6d4",
    "#f97316",
    "#84cc16",
    "#6366f1",
    "#ec4899",
]


def _color_hex_for_anon(anon_id: str) -> str:
    return PALETTE_HEX[sum(ord(ch) for ch in anon_id) % len(PALETTE_HEX)]


def _redacted_background(video: Path, width: int, height: int) -> np.ndarray:
    """Use a temporal median of anonymized video frames to remove transient overlays."""
    samples = []
    stream = cv2.VideoCapture(str(video))
    try:
        n = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 0:
            for i in np.linspace(0, n - 1, min(n, 11), dtype=int):
                stream.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = stream.read()
                if ok:
                    samples.append(cv2.resize(frame, (max(1, width // 2), max(1, height // 2)),
                                              interpolation=cv2.INTER_AREA))
    finally:
        stream.release()
    if not samples:
        return np.full((height, width, 3), (34, 41, 56), dtype=np.uint8)
    median = np.median(np.stack(samples), axis=0, overwrite_input=True).astype(np.uint8)
    return cv2.resize(median, (width, height), interpolation=cv2.INTER_LINEAR)


def _extract_background_frame(
    source_path: str | None,
    fallback_video: Path | None,
    width: int,
    height: int,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> np.ndarray:
    """Read frame 0 from original source or fallback video; create subtle slate frame if unavailable."""
    candidates: list[tuple[str, int | None, int | None]] = []
    if source_path:
        candidates.append((source_path, start_frame, end_frame))
    if fallback_video is not None and fallback_video.exists():
        candidates.append((str(fallback_video), None, None))

    for cand, sf, ef in candidates:
        try:
            with FrameSource(cand, start_frame=sf, end_frame=ef) as src:
                for _, _, frame in src.iter_frames(max_frames=1):
                    if frame is not None and frame.size > 0:
                        return frame
        except Exception:
            continue

    canvas = np.full((max(64, height), max(64, width), 3), (34, 41, 56), dtype=np.uint8)
    return canvas


def _compute_heatmap_grid(
    foot_points: list[tuple[float, float]],
    width: int,
    height: int,
    grid_w: int = 160,
    grid_h: int = 90,
) -> np.ndarray:
    grid = np.zeros((grid_h, grid_w), dtype=np.float32)
    if not foot_points or width <= 0 or height <= 0:
        return grid
    sx = (grid_w - 1) / max(1.0, float(width - 1))
    sy = (grid_h - 1) / max(1.0, float(height - 1))
    for fx, fy in foot_points:
        gx = int(np.clip(round(fx * sx), 0, grid_w - 1))
        gy = int(np.clip(round(fy * sy), 0, grid_h - 1))
        grid[gy, gx] += 1.0
    blurred = cv2.GaussianBlur(grid, (17, 17), sigmaX=4.2, sigmaY=4.2)
    max_val = float(blurred.max())
    if max_val > 1e-8:
        blurred /= max_val
    return blurred


def _point_in_polygon(pt: tuple[float, float], polygon: list[list[float]]) -> bool:
    if len(polygon) < 3:
        return False
    contour = np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0


def _path_length(points: list[list[float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        dx = points[i][2] - points[i - 1][2]
        dy = points[i][3] - points[i - 1][3]
        total += float(np.hypot(dx, dy))
    return total


def analyze_run(run_dir: str | Path) -> dict[str, Any]:
    """Compute trajectory, ROI occupancy, dwell-time, topology flow, and heatmap analytics for a run."""
    run_path = resolve_path_token(run_dir, project_root=PROJECT_ROOT)
    summary_path = run_path / "run_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"run_summary.json not found in {run_path}")

    run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    p1_dir = run_path / "phase1_tracking"
    p2_dir = run_path / "phase2_association"
    analytics_dir = run_path / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)

    gid_path = p2_dir / "global_identities.json"
    gid_data = json.loads(gid_path.read_text(encoding="utf-8")) if gid_path.exists() else {}
    tracklet_to_anon: dict[str, str] = dict(gid_data.get("tracklet_to_anon") or {})
    identities: list[dict[str, Any]] = list(gid_data.get("identities") or [])
    links: list[dict[str, Any]] = list(gid_data.get("links") or [])
    anon_meta = {g["anon_id"]: g for g in identities}

    # Parse camera config YAML for ROIs and topology edges (gracefully degrade if moved)
    camera_rois: dict[str, list[dict[str, Any]]] = {}
    camera_labels: dict[str, str] = {}
    camera_sources: dict[str, str] = {}
    configured_edges: list[dict[str, Any]] = []
    cam_cfg_path = run_summary.get("cameras_config")
    if cam_cfg_path:
        resolved_cam_cfg = resolve_path_token(cam_cfg_path, project_root=PROJECT_ROOT)
        if resolved_cam_cfg.is_file():
            _, specs, edges = load_cameras_config(resolved_cam_cfg)
            for s in specs:
                camera_rois[s.camera_id] = list(s.rois or [])
                camera_labels[s.camera_id] = s.label
                camera_sources[s.camera_id] = s.source_path
            configured_edges = [e.to_dict() for e in edges]

    cam_stats_list: list[dict[str, Any]] = list(run_summary.get("cameras") or [])
    cam_info_map: dict[str, dict[str, Any]] = {c["camera_id"]: c for c in cam_stats_list}

    trajectories_by_cam: dict[str, list[dict[str, Any]]] = {}
    heatmaps: dict[str, tuple[np.ndarray, int]] = {}
    camera_backgrounds: dict[str, np.ndarray] = {}
    camera_meta_out: dict[str, dict[str, Any]] = {}
    region_stats: list[dict[str, Any]] = []
    cam_occupancy_map: dict[str, dict[int, set[str]]] = {}
    roi_occupancy_map: dict[str, dict[int, set[str]]] = {}
    all_ts_by_frame: dict[int, float] = {}
    max_frame_idx = -1
    primary_fps = 10.0

    for c_stat in cam_stats_list:
        cam_id = c_stat["camera_id"]
        width = int(c_stat.get("width", 1280))
        height = int(c_stat.get("height", 720))
        fps = float(c_stat.get("fps", 10.0)) or 10.0
        primary_fps = fps
        processed_frames = int(c_stat.get("processed_frames", 0))
        max_frame_idx = max(max_frame_idx, processed_frames - 1)
        camera_labels.setdefault(cam_id, c_stat.get("label", cam_id))

        tracks_file = p1_dir / f"tracks_{cam_id}.json"
        tracks_payload = json.loads(tracks_file.read_text(encoding="utf-8")) if tracks_file.exists() else {"tracklets": []}
        tracklets = list(tracks_payload.get("tracklets") or [])

        rois = camera_rois.get(cam_id) or [
            {"name": "full_frame", "polygon": [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]}
        ]
        camera_rois[cam_id] = rois

        cam_occ: dict[int, set[str]] = defaultdict(set)
        cam_foot_points: list[tuple[float, float]] = []
        cam_trajs: list[dict[str, Any]] = []
        roi_frame_sets: dict[str, dict[int, set[str]]] = {r["name"]: defaultdict(set) for r in rois}
        roi_visitor_times: dict[str, dict[str, list[float]]] = {r["name"]: defaultdict(list) for r in rois}
        roi_obs_counts: dict[str, int] = {r["name"]: 0 for r in rois}

        for trk in tracklets:
            t_key = trk["tracklet_key"]
            if t_key not in tracklet_to_anon:
                raise KeyError(
                    f"Tracklet '{t_key}' missing from tracklet_to_anon; refusing to fall back to raw tracklet key"
                )
            anon_id = tracklet_to_anon[t_key]
            g_info = anon_meta.get(anon_id, {})
            obs_list = trk.get("observations") or []
            pts: list[list[float]] = []

            for obs in obs_list:
                f_idx = int(obs["frame_idx"])
                ts_sec = float(obs["timestamp_sec"])
                x1, y1, x2, y2 = obs["bbox_xyxy"]
                fx = (float(x1) + float(x2)) / 2.0
                fy = float(y2)
                pts.append([f_idx, round(ts_sec, 4), round(fx, 2), round(fy, 2)])
                cam_occ[f_idx].add(anon_id)
                cam_foot_points.append((fx, fy))
                all_ts_by_frame.setdefault(f_idx, ts_sec)
                max_frame_idx = max(max_frame_idx, f_idx)

                for roi in rois:
                    r_name = roi["name"]
                    if _point_in_polygon((fx, fy), roi.get("polygon") or []):
                        roi_frame_sets[r_name][f_idx].add(anon_id)
                        roi_visitor_times[r_name][anon_id].append(ts_sec)
                        roi_obs_counts[r_name] += 1

            cam_trajs.append(
                {
                    "tracklet_key": t_key,
                    "anon_id": anon_id,
                    "local_track_id": int(trk["local_track_id"]),
                    "color": _color_hex_for_anon(anon_id),
                    "is_cross_camera": bool(g_info.get("is_cross_camera", False)),
                    "cameras": list(g_info.get("cameras", [cam_id])),
                    "start_frame": int(trk["start_frame"]),
                    "end_frame": int(trk["end_frame"]),
                    "start_time_sec": float(trk["start_time_sec"]),
                    "end_time_sec": float(trk["end_time_sec"]),
                    "duration_sec": float(trk["duration_sec"]),
                    "path_length_px": round(_path_length(pts), 2),
                    "points": pts,
                }
            )

        trajectories_by_cam[cam_id] = sorted(cam_trajs, key=lambda x: (x["start_frame"], x["anon_id"]))
        cam_occupancy_map[cam_id] = cam_occ
        heatmaps[cam_id] = (_compute_heatmap_grid(cam_foot_points, width, height), len(cam_foot_points))

        fallback_vid = Path(p1_dir / f"tracked_{cam_id}.mp4")
        if run_summary.get("association_scheme") in ("b8", "b9", "b9s"):
            # Never fall back to the original camera images for B8 display backgrounds.
            camera_backgrounds[cam_id] = _redacted_background(fallback_vid, width, height)
        else:
            bg_src = camera_sources.get(cam_id) or c_stat.get("source_path")
            camera_backgrounds[cam_id] = _extract_background_frame(
                bg_src,
                fallback_vid,
                width,
                height,
                start_frame=c_stat.get("start_frame"),
                end_frame=c_stat.get("end_frame"),
            )

        unique_in_cam = sorted({trj["anon_id"] for trj in cam_trajs})
        peak_in_cam = max((len(s) for s in cam_occ.values()), default=0)
        raw_frame_ts = (
            c_stat.get("frame_timestamps_sec")
            or (tracks_payload.get("stats") or {}).get("frame_timestamps_sec")
            or []
        )
        if raw_frame_ts:
            cam_frame_ts = [round(float(t), 6) for t in raw_frame_ts]
        else:
            start_t = float(c_stat.get("start_time_sec", 0.0) or 0.0)
            cam_frame_ts = [round(start_t + i / fps, 6) for i in range(max(0, processed_frames))]
        camera_meta_out[cam_id] = {
            "camera_id": cam_id,
            "label": camera_labels[cam_id],
            "width": width,
            "height": height,
            "fps": fps,
            "processed_frames": processed_frames,
            "frame_timestamps_sec": cam_frame_ts,
            "tracklets_count": len(tracklets),
            "unique_visitors": len(unique_in_cam),
            "peak_occupancy": peak_in_cam,
            "rois": rois,
        }

        frame_denom = max(1, processed_frames)
        for roi in rois:
            r_name = roi["name"]
            f_sets = roi_frame_sets[r_name]
            v_times = roi_visitor_times[r_name]
            roi_key = f"{cam_id}:{r_name}"
            roi_occupancy_map[roi_key] = f_sets

            dwells = []
            for ts_list in v_times.values():
                if not ts_list:
                    continue
                dwells.append(max(ts_list) - min(ts_list) + (1.0 / fps))
            peak_occ = max((len(s) for s in f_sets.values()), default=0)
            avg_occ = sum(len(s) for s in f_sets.values()) / float(frame_denom)
            avg_dwell = float(np.mean(dwells)) if dwells else 0.0
            max_dwell = float(np.max(dwells)) if dwells else 0.0

            region_stats.append(
                {
                    "camera_id": cam_id,
                    "roi_name": r_name,
                    "unique_visitors": len(v_times),
                    "peak_occupancy": peak_occ,
                    "avg_occupancy": round(avg_occ, 3),
                    "avg_dwell_sec": round(avg_dwell, 3),
                    "max_dwell_sec": round(max_dwell, 3),
                    "total_observations": int(roi_obs_counts[r_name]),
                }
            )

    # Build aligned occupancy time series (0..max_frame_idx)
    num_frames_total = max(0, max_frame_idx + 1)
    frame_indices = list(range(num_frames_total))
    timestamps_sec = [round(all_ts_by_frame.get(i, i / primary_fps), 4) for i in frame_indices]
    cam_occ_series = {
        cam_id: [len(cam_occupancy_map[cam_id].get(i, set())) for i in frame_indices]
        for cam_id in sorted(cam_occupancy_map)
    }
    roi_occ_series = {
        roi_key: [len(roi_occupancy_map[roi_key].get(i, set())) for i in frame_indices]
        for roi_key in sorted(roi_occupancy_map)
    }
    occupancy_series = {
        "frame_indices": frame_indices,
        "timestamps_sec": timestamps_sec,
        "cameras": cam_occ_series,
        "rois": roi_occ_series,
    }

    # Build topology flow graph
    links_by_edge: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for lnk in links:
        links_by_edge[(lnk["src_cam"], lnk["dst_cam"])].append(lnk)

    topo_edges_out: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str]] = set()
    for e in configured_edges:
        src, dst = e["from"], e["to"]
        matched = list(links_by_edge.get((src, dst), []))
        if e.get("bidirectional", True) or e.get("overlap", False):
            matched.extend(links_by_edge.get((dst, src), []))
        seen_edges.add((src, dst))
        if e.get("bidirectional", True) or e.get("overlap", False):
            seen_edges.add((dst, src))
        topo_edges_out.append(
            {
                "from": src,
                "to": dst,
                "overlap": bool(e.get("overlap", False)),
                "t_min_sec": float(e.get("t_min_sec", 0.0)),
                "t_max_sec": float(e.get("t_max_sec", 60.0)),
                "bidirectional": bool(e.get("bidirectional", True)),
                "matched_count": len(matched),
                "avg_dt_sec": round(float(np.mean([m["dt_sec"] for m in matched])), 3) if matched else 0.0,
                "avg_cosine_sim": round(float(np.mean([m["cosine_sim"] for m in matched])), 4) if matched else 0.0,
                "anon_ids": sorted({tracklet_to_anon[m["src_key"]] for m in matched}),
            }
        )

    for (src, dst), matched in links_by_edge.items():
        if (src, dst) in seen_edges:
            continue
        topo_edges_out.append(
            {
                "from": src,
                "to": dst,
                "overlap": False,
                "t_min_sec": 0.0,
                "t_max_sec": 0.0,
                "bidirectional": False,
                "matched_count": len(matched),
                "avg_dt_sec": round(float(np.mean([m["dt_sec"] for m in matched])), 3),
                "avg_cosine_sim": round(float(np.mean([m["cosine_sim"] for m in matched])), 4),
                "anon_ids": sorted({tracklet_to_anon[m["src_key"]] for m in matched}),
            }
        )

    topology_graph = {
        "nodes": [
            {
                "id": cam_id,
                "label": meta["label"],
                "unique_visitors": meta["unique_visitors"],
                "peak_occupancy": meta["peak_occupancy"],
                "tracklets_count": meta["tracklets_count"],
            }
            for cam_id, meta in sorted(camera_meta_out.items())
        ],
        "edges": topo_edges_out,
    }

    # Export static charts
    chart_rel_paths = export_all_charts(
        analytics_dir=analytics_dir,
        camera_backgrounds=camera_backgrounds,
        camera_labels=camera_labels,
        camera_rois=camera_rois,
        heatmaps=heatmaps,
        trajectories_by_cam=trajectories_by_cam,
        occupancy_series=occupancy_series,
        region_stats=region_stats,
        topology_graph=topology_graph,
    )

    # Export CSVs (utf-8-sig for Excel compatibility on Windows)
    region_csv = analytics_dir / "region_stats.csv"
    with region_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "camera_id",
                "roi_name",
                "unique_visitors",
                "peak_occupancy",
                "avg_occupancy",
                "avg_dwell_sec",
                "max_dwell_sec",
                "total_observations",
            ],
        )
        w.writeheader()
        w.writerows(region_stats)

    occ_csv = analytics_dir / "occupancy_timeseries.csv"
    cam_cols = sorted(cam_occ_series)
    roi_cols = sorted(roi_occ_series)
    with occ_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "timestamp_sec"] + [f"cam:{c}" for c in cam_cols] + [f"roi:{r}" for r in roi_cols])
        for i in range(num_frames_total):
            w.writerow(
                [frame_indices[i], timestamps_sec[i]]
                + [cam_occ_series[c][i] for c in cam_cols]
                + [roi_occ_series[r][i] for r in roi_cols]
            )

    trajectories_path = analytics_dir / "trajectories.json"
    trajectories_payload = {
        "cameras": camera_meta_out,
        "trajectories": trajectories_by_cam,
    }
    trajectories_path.write_text(json.dumps(trajectories_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save first background frame thumbnails so Web Canvas loads instantly
    bg_rel_paths: dict[str, str] = {}
    for cam_id, bg in camera_backgrounds.items():
        bg_file = analytics_dir / f"bg_{cam_id}.jpg"
        cv2.imencode(".jpg", bg, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(bg_file))
        bg_rel_paths[cam_id] = f"analytics/{bg_file.name}"

    analytics_summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_path),
        "cameras": camera_meta_out,
        "region_stats": region_stats,
        "occupancy_timeseries": occupancy_series,
        "topology_graph": topology_graph,
        "charts": chart_rel_paths,
        "backgrounds": bg_rel_paths,
        "data_files": {
            "analytics_summary_json": "analytics/analytics_summary.json",
            "trajectories_json": "analytics/trajectories.json",
            "region_stats_csv": "analytics/region_stats.csv",
            "occupancy_timeseries_csv": "analytics/occupancy_timeseries.csv",
        },
        "kpis": {
            "total_cameras": len(camera_meta_out),
            "total_tracklets": int(run_summary.get("total_tracklets", 0)),
            "total_identities": int(run_summary.get("total_identities", len(identities))),
            "cross_camera_identities": int(run_summary.get("cross_camera_identities", 0)),
            "total_links": int(run_summary.get("total_links", len(links))),
            "peak_single_cam_occupancy": max((m["peak_occupancy"] for m in camera_meta_out.values()), default=0),
            "total_frames_all_cams": sum(int(c.get("processed_frames", 0)) for c in cam_stats_list),
            "total_elapsed_sec": float(run_summary.get("total_elapsed_sec", 0.0)),
        },
    }
    summary_out = analytics_dir / "analytics_summary.json"
    summary_out.write_text(json.dumps(analytics_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return analytics_summary
