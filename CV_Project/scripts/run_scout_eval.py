"""Revised SCOUT evaluation, Val calibration, B0-B5 rebuild ladder, and R2/R4/R5 ablation suite.

Disjoint Data Split (within SCOUT sequence_2):
  - Scenario A (Non-Overlapping Corridor: cam_12 <-> cam_15):
      Val  : frames 1200..2399 (120s)  -> similarity threshold & directed temporal prior fitting only
      Test : frames 7200..8399 (120s)  -> B0-B5, R2/R4/R5 ablations & revised diagnostics
  - Scenario B (Overlapping Plaza: cam_23 <-> cam_24):
      Val  : frames 3000..4199 (120s)  -> similarity threshold & directed temporal prior fitting only
      Test : frames 8400..9599 (120s)  -> B0-B5, R2/R4/R5 ablations & revised diagnostics
  - Scenario C (3-Camera Indirect Topology: cam_19 <-> cam_24 <-> cam_23):
      Test : frames 8400..9599 (120s)  -> B5 transitive consistency & multi-camera check
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)


DEFAULT_STAGES = [
    "b0_revised",
    "b0_repro",
    "b1",
    "b2",
    "b3",
    "b4",
    "b5",
    "conf_ablation",
    "reid_ablation",
    "temporal_ablation",
]

SCENARIO_CONFIGS = {
    "corridor": "configs/scout_corridor_cam12_15.yaml",
    "plaza": "configs/scout_plaza_cam23_24.yaml",
    "3cam": "configs/scout_3cam_19_23_24.yaml",
}


def _get_paths() -> dict[str, Path]:
    scout_root = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout"
    return {
        "base_cfg": PROJECT_ROOT / "configs" / "base_config.yaml",
        "scout_root": scout_root,
        "mot_seq2": scout_root / "annotations" / "mot_format" / "sequence_2",
        "img_seq2": scout_root / "images" / "sequence_2",
        "provenance": PROJECT_ROOT / "experiments" / "logs" / "scout_gt_provenance.json",
        "revised_dir": PROJECT_ROOT / "experiments" / "revised_metrics",
        "post_fix_dir": PROJECT_ROOT / "experiments" / "post_fix_baseline",
        "vis_dir": PROJECT_ROOT / "experiments" / "vis",
        "cache_tmp": PROJECT_ROOT / ".cache" / "tmp",
    }


def _load_provenance_flag(provenance_path: Path) -> tuple[bool, dict[str, Any]]:
    if not provenance_path.is_file():
        return False, {"gt_cross_cam_id_reliable": False, "note": "scout_gt_provenance.json missing; R3 fail-closed"}
    data = json.loads(provenance_path.read_text(encoding="utf-8"))
    reliable = bool(data.get("gt_cross_cam_id_reliable", False))
    return reliable, {
        "gt_cross_cam_id_reliable": reliable,
        "r3_metric_gate_decision": data.get("r3_metric_gate_decision", ""),
    }


def _val_specs_for_scenario(scenario_key: str, img_seq2: Path, max_frames: int | None = None) -> list[Any]:
    from src.data_manager.schemas import CameraStreamSpec

    if scenario_key == "corridor":
        end_f = 2399 if max_frames is None else min(2399, 1200 + max_frames - 1)
        return [
            CameraStreamSpec("cam_12", "Val Cam12", str(img_seq2 / "cam_12"), fps=10.0, start_frame=1200, end_frame=end_f),
            CameraStreamSpec("cam_15", "Val Cam15", str(img_seq2 / "cam_15"), fps=10.0, start_frame=1200, end_frame=end_f),
        ]
    if scenario_key == "plaza":
        end_f = 4199 if max_frames is None else min(4199, 3000 + max_frames - 1)
        return [
            CameraStreamSpec("cam_23", "Val Cam23", str(img_seq2 / "cam_23"), fps=10.0, start_frame=3000, end_frame=end_f),
            CameraStreamSpec("cam_24", "Val Cam24", str(img_seq2 / "cam_24"), fps=10.0, start_frame=3000, end_frame=end_f),
        ]
    raise ValueError(f"No Val split defined for scenario '{scenario_key}'")


def _load_tracklets_from_json(tracks_json: Path) -> list[Any]:
    from src.data_manager.schemas import Tracklet, TrackObservation

    data = json.loads(tracks_json.read_text(encoding="utf-8"))
    out: list[Tracklet] = []
    for t in data.get("tracklets") or []:
        obs = [
            TrackObservation(
                frame_idx=int(o["frame_idx"]),
                timestamp_sec=float(o["timestamp_sec"]),
                bbox_xyxy=tuple(float(v) for v in o["bbox_xyxy"]),
                conf=float(o["conf"]),
                source_frame=int(o.get("source_frame", -1)),
                timestamp_valid=bool(o.get("timestamp_valid", True)),
            )
            for o in (t.get("observations") or [])
        ]
        out.append(
            Tracklet(
                camera_id=str(t["camera_id"]),
                local_track_id=int(t["local_track_id"]),
                observations=obs,
                quality_score=float(t.get("quality_score", 0.0)),
            )
        )
    return out


def _resolve_raw_embeddings_npz(p2_dir: Path) -> Path:
    raw_npz = p2_dir / "raw_tracklet_embeddings.npz"
    if raw_npz.is_file():
        return raw_npz
    return p2_dir / "tracklet_embeddings.npz"


def _attach_embeddings_from_npz(tracklets: list[Any], npz_path: Path) -> dict[str, np.ndarray]:
    if not npz_path.is_file():
        return {}
    with np.load(npz_path, allow_pickle=False) as npz:
        emb_map = {str(k): np.asarray(npz["embeddings"][i], dtype=np.float32) for i, k in enumerate(npz["tracklet_keys"].tolist())}
    for trk in tracklets:
        trk.embedding = emb_map.get(trk.tracklet_key)
    return emb_map


def _collect_run_perf_stats(run_dir: Path, run_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    p1 = run_dir / "phase1_tracking"
    per_cam: dict[str, Any] = {}
    fps_vals: list[float] = []
    vram_vals: list[float] = []

    for tf in sorted(p1.glob("tracks_*.json")):
        payload = json.loads(tf.read_text(encoding="utf-8"))
        st = payload.get("stats") or {}
        cid = str(st.get("camera_id") or tf.stem.replace("tracks_", ""))
        fps = st.get("processing_fps")
        vram = st.get("peak_vram_mb")
        if fps is not None:
            fps_vals.append(float(fps))
        if vram is not None:
            vram_vals.append(float(vram))
        per_cam[cid] = {
            "processed_frames": st.get("processed_frames"),
            "processing_fps": fps,
            "peak_vram_mb": vram if vram is not None else "待验证",
            "tracklets_count": st.get("tracklets_count"),
            "stage_stats": st.get("stage_stats"),
            "timestamp_stats": st.get("timestamp_stats"),
        }

    overall_vram: Any = None
    if run_summary and run_summary.get("peak_vram_mb") is not None:
        overall_vram = run_summary["peak_vram_mb"]
    elif vram_vals:
        overall_vram = round(max(vram_vals), 2)
    else:
        overall_vram = "待验证"

    return {
        "mean_processing_fps": round(float(np.mean(fps_vals)), 2) if fps_vals else None,
        "peak_vram_mb": overall_vram,
        "total_elapsed_sec": run_summary.get("total_elapsed_sec") if run_summary else None,
        "per_camera": per_cam,
    }


def _load_gt_sets_for_specs(
    specs: list[Any],
    p1_dir: Path,
    mot_seq2: Path,
) -> tuple[dict[str, dict[int, list[dict[str, Any]]]], dict[str, dict[int, list[dict[str, Any]]]], dict[str, dict[int, list[dict[str, Any]]]], dict[str, dict[str, Any]]]:
    from src.evaluation.scout_gt import load_scout_mot_gt, load_scout_mot_gt_with_ignore, summarize_gt_clipping_stats

    gt_all_by_cam: dict[str, dict[int, list[dict[str, Any]]]] = {}
    gt_clear_by_cam: dict[str, dict[int, list[dict[str, Any]]]] = {}
    gt_ignore_by_cam: dict[str, dict[int, list[dict[str, Any]]]] = {}
    clip_stats_by_cam: dict[str, dict[str, Any]] = {}

    for s in specs:
        tf = p1_dir / f"tracks_{s.camera_id}.json"
        s_ids = None
        if tf.is_file():
            st = json.loads(tf.read_text(encoding="utf-8")).get("stats") or {}
            s_ids = st.get("source_frame_ids") or None
        gt_path = mot_seq2 / f"{s.camera_id}.txt"
        sf = s.start_frame or 0
        ef = s.end_frame if s.end_frame is not None else 10**9
        if s_ids:
            ef = max(s_ids)
        gt_all = load_scout_mot_gt(gt_path, start_frame=sf, end_frame=ef, min_box_h=0.0, source_frame_ids=s_ids)
        gt_clr, gt_ign = load_scout_mot_gt_with_ignore(gt_path, start_frame=sf, end_frame=ef, ignore_below_h=50.0, source_frame_ids=s_ids)
        gt_all_by_cam[s.camera_id] = gt_all
        gt_clear_by_cam[s.camera_id] = gt_clr
        gt_ignore_by_cam[s.camera_id] = gt_ign
        clip_stats_by_cam[s.camera_id] = summarize_gt_clipping_stats(gt_path, start_frame=sf, end_frame=ef, source_frame_ids=s_ids)

    return gt_all_by_cam, gt_clear_by_cam, gt_ignore_by_cam, clip_stats_by_cam


def _extract_ephemeral_blurred_crops(
    specs: list[Any],
    tracklets: list[Any],
    max_keys: set[str] | None = None,
    use_real_timestamps: bool = True,
) -> dict[str, np.ndarray]:
    """Extract blurred mid-observation crops purely in-memory without touching disk."""
    from src.data_manager.video_loader import FrameSource
    from src.privacy.anonymizer import blur_pedestrian_heads

    schedule_by_cam: dict[str, dict[int, list[tuple[str, tuple[float, float, float, float]]]]] = defaultdict(lambda: defaultdict(list))
    for trk in tracklets:
        if max_keys is not None and trk.tracklet_key not in max_keys:
            continue
        if not trk.observations:
            continue
        mid_obs = trk.observations[len(trk.observations) // 2]
        schedule_by_cam[trk.camera_id][int(mid_obs.frame_idx)].append((trk.tracklet_key, tuple(float(v) for v in mid_obs.bbox_xyxy)))

    crops_out: dict[str, np.ndarray] = {}
    for spec in specs:
        sched = schedule_by_cam.get(spec.camera_id)
        if not sched:
            continue
        needed = set(sched.keys())
        max_need = max(needed)
        with FrameSource.from_spec(spec, use_real_timestamps=use_real_timestamps) as src:
            limit = min(spec.max_frames, max_need + 1) if spec.max_frames is not None else max_need + 1
            for f_idx, _, frame in src.iter_frames(max_frames=limit):
                if f_idx not in needed:
                    continue
                fh, fw = frame.shape[:2]
                for tkey, (x1, y1, x2, y2) in sched[f_idx]:
                    bx1 = max(0, min(fw - 1, int(round(x1))))
                    by1 = max(0, min(fh - 1, int(round(y1))))
                    bx2 = max(bx1 + 1, min(fw, int(round(x2))))
                    by2 = max(by1 + 1, min(fh, int(round(y2))))
                    crop = frame[by1:by2, bx1:bx2].copy()
                    if crop.size == 0:
                        continue
                    ch, cw = crop.shape[:2]
                    crops_out[tkey] = blur_pedestrian_heads(crop, [(0.0, 0.0, float(cw), float(ch))], kernel_size=25)
    return crops_out


def _fit_val_temporal_priors(
    specs: list[Any],
    edges: list[Any],
    gt_all_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    p1_dir: Path,
    sigma_min: float = 2.0,
    min_samples: int = 3,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Fit directed Gaussian temporal priors strictly on Val split GT real-timestamp intervals."""
    from src.association.topology import CameraTopology

    ts_by_cam: dict[str, list[float]] = {}
    for s in specs:
        tf = p1_dir / f"tracks_{s.camera_id}.json"
        if tf.is_file():
            st = json.loads(tf.read_text(encoding="utf-8")).get("stats") or {}
            ts_by_cam[s.camera_id] = [float(v) for v in (st.get("frame_timestamps_sec") or [])]
        else:
            ts_by_cam[s.camera_id] = []

    def _frame_ts(cam: str, f_idx: int, fps: float) -> float:
        arr = ts_by_cam.get(cam) or []
        if 0 <= f_idx < len(arr):
            return arr[f_idx]
        return float(f_idx) / max(1e-6, fps)

    fps_by_cam = {s.camera_id: float(s.fps) for s in specs}
    seg_by_cam_pid: dict[str, dict[int, tuple[float, float]]] = {s.camera_id: {} for s in specs}
    for cam_id, frames_map in gt_all_by_cam.items():
        by_pid: dict[int, list[float]] = defaultdict(list)
        fps = fps_by_cam.get(cam_id, 10.0)
        for f_idx, items in frames_map.items():
            t = _frame_ts(cam_id, int(f_idx), fps)
            for g in items:
                by_pid[int(g["gt_id"])].append(t)
        for pid, ts_list in by_pid.items():
            seg_by_cam_pid[cam_id][pid] = (min(ts_list), max(ts_list))

    topo = CameraTopology(edges=edges, use_topology=True)
    transitions: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (src_cam, dst_cam), edge in topo._directed_map.items():
        pids_src = seg_by_cam_pid.get(src_cam, {})
        pids_dst = seg_by_cam_pid.get(dst_cam, {})
        shared = set(pids_src.keys()) & set(pids_dst.keys())
        for pid in shared:
            s_a, e_a = pids_src[pid]
            s_b, e_b = pids_dst[pid]
            if edge.overlap:
                ov = min(e_a, e_b) - max(s_a, s_b)
                gap = max(0.0, -ov)
                if 0.0 <= gap <= edge.t_max_sec:
                    transitions[(src_cam, dst_cam)].append(gap)
            else:
                dt = s_b - e_a
                if edge.t_min_sec <= dt <= edge.t_max_sec:
                    transitions[(src_cam, dst_cam)].append(dt)

    priors = topo.fit_temporal_priors(transitions, sigma_min=sigma_min, min_samples=min_samples)
    serialized = {f"{u}->{v}": val for (u, v), val in priors.items()}
    return priors, serialized


def _eval_assoc_variant(
    tracklets: list[Any],
    topology: Any,
    sim_thresh: float,
    gt_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    tracks_dir: Path,
    assignment_mode: str = "pre_gated_dummy",
    temporal_prior_weight: float = 0.0,
    transitive_consistency_check: bool = True,
    ignore_by_cam: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    gt_cross_cam_id_reliable: bool = False,
    error_sheet_out: Path | None = None,
    title: str = "SCOUT",
    ephemeral_crops: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    from src.association.cross_camera import CrossCameraAssociator, export_association_results
    from src.evaluation.mtmct_metrics import evaluate_cross_camera
    from src.privacy.anonymizer import AnonymousIdManager

    tmp_root = PROJECT_ROOT / ".cache" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        td_path = Path(td)
        p1 = td_path / "phase1_tracking"
        p2 = td_path / "phase2_association"
        p1.mkdir()
        p2.mkdir()
        for cam_id in gt_by_cam:
            src_j = tracks_dir / f"tracks_{cam_id}.json"
            if src_j.is_file():
                shutil.copy2(src_j, p1 / f"tracks_{cam_id}.json")
        associator = CrossCameraAssociator(
            topology=topology,
            similarity_threshold=sim_thresh,
            use_hungarian=True,
            assignment_mode=assignment_mode,
            temporal_prior_weight=temporal_prior_weight,
            transitive_consistency_check=transitive_consistency_check,
        )
        res = associator.associate(tracklets, id_manager=AnonymousIdManager(prefix="Anon-"))
        export_association_results(res, tracklets, p2)
        return evaluate_cross_camera(
            run_dir=td_path,
            gt_by_cam=gt_by_cam,
            sim_thresh=sim_thresh,
            iou_thresh=0.50,
            error_sheet_out=error_sheet_out,
            scenario_title=title,
            ignore_by_cam=ignore_by_cam,
            gt_cross_cam_id_reliable=gt_cross_cam_id_reliable,
            ephemeral_crops=ephemeral_crops,
        )


def _calibrate_on_val(
    scenario_key: str,
    val_specs: list[Any],
    edges: list[Any],
    paths: dict[str, Path],
    gt_reliable: bool,
    max_frames: int | None = None,
) -> dict[str, Any]:
    from src.association.topology import CameraTopology
    from src.pipeline import run_pipeline

    print(f"\n[val][{scenario_key}] Running Val calibration (retain_raw_crops=False, use_real_timestamps=True)...")
    paths["cache_tmp"].mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(paths["cache_tmp"])) as td:
        td_path = Path(td)
        val_out = td_path / f"val_{scenario_key}"
        val_cfg = {
            "dataset": {"name": f"val_{scenario_key}", "fps": 10},
            "cameras": [
                {
                    "id": s.camera_id,
                    "label": s.label,
                    "frames_dir": s.source_path,
                    "fps": s.fps,
                    "start_frame": s.start_frame,
                    "end_frame": s.end_frame,
                    "start_time_sec": 0.0,
                }
                for s in val_specs
            ],
            "topology": [e.to_dict() for e in edges],
        }
        val_yaml = td_path / f"val_{scenario_key}.yaml"
        val_yaml.write_text(yaml.safe_dump(val_cfg, sort_keys=False), encoding="utf-8")

        run_pipeline(
            base_config_path=paths["base_cfg"],
            cameras_config_path=val_yaml,
            out_dir=val_out,
            save_video=False,
            run_analytics=False,
            max_frames=max_frames,
            pooling="quality_weighted",
            similarity_threshold=0.65,
            retain_raw_crops=False,
            use_real_timestamps=True,
            assignment_mode="pre_gated_dummy",
            temporal_prior_weight=0.0,
            enable_same_cam_stitching=False,
            transitive_consistency_check=True,
        )

        p1 = val_out / "phase1_tracking"
        p2 = val_out / "phase2_association"
        gt_all_by_cam, _, gt_ign_by_cam, _ = _load_gt_sets_for_specs(val_specs, p1, paths["mot_seq2"])

        all_trks: list[Any] = []
        for s in val_specs:
            all_trks.extend(_load_tracklets_from_json(p1 / f"tracks_{s.camera_id}.json"))
        _attach_embeddings_from_npz(all_trks, p2 / "tracklet_embeddings.npz")

        priors_tuple, priors_serial = _fit_val_temporal_priors(val_specs, edges, gt_all_by_cam, p1)
        topo = CameraTopology(edges=edges, use_topology=True)
        topo.temporal_priors = priors_tuple

        # Sweep similarity_threshold on Val
        sim_sweep: list[dict[str, Any]] = []
        for thr in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
            m = _eval_assoc_variant(
                all_trks,
                topo,
                thr,
                gt_all_by_cam,
                p1,
                assignment_mode="pre_gated_dummy",
                temporal_prior_weight=0.0,
                transitive_consistency_check=True,
                ignore_by_cam=gt_ign_by_cam,
                gt_cross_cam_id_reliable=gt_reliable,
            )
            row = {
                "sim_thresh": thr,
                "TP": m["TP"],
                "FP": m["FP"],
                "FN": m["FN"],
                "link_precision": m["link_precision"],
                "link_recall": m["link_recall"],
                "link_f1": m["link_f1"],
                "global_IDF1": m["global_IDF1"],
            }
            sim_sweep.append(row)

        best_sim_row = max(sim_sweep, key=lambda r: (r["link_f1"], r["global_IDF1"], r["link_precision"]))
        best_thr = float(best_sim_row["sim_thresh"])

        # Sweep temporal_prior_weight on Val with fitted priors
        has_valid_prior = any(not v.get("prior_fallback", True) for v in priors_serial.values())
        tw_sweep: list[dict[str, Any]] = []
        for w in [0.0, 0.05, 0.10, 0.20, 0.30]:
            m = _eval_assoc_variant(
                all_trks,
                topo,
                best_thr,
                gt_all_by_cam,
                p1,
                assignment_mode="pre_gated_dummy",
                temporal_prior_weight=w,
                transitive_consistency_check=True,
                ignore_by_cam=gt_ign_by_cam,
                gt_cross_cam_id_reliable=gt_reliable,
            )
            tw_sweep.append(
                {
                    "temporal_prior_weight": w,
                    "TP": m["TP"],
                    "FP": m["FP"],
                    "FN": m["FN"],
                    "link_f1": m["link_f1"],
                    "global_IDF1": m["global_IDF1"],
                }
            )
        if has_valid_prior:
            # Prefer highest Val F1/IDF1; on ties prefer mild positive weight 0.10 so soft prior breaks ties
            best_tw_row = max(
                tw_sweep,
                key=lambda r: (r["link_f1"], r["global_IDF1"], 1 if abs(r["temporal_prior_weight"] - 0.10) < 1e-6 else 0),
            )
            best_tw = float(best_tw_row["temporal_prior_weight"])
        else:
            best_tw = 0.0

        print(f"  [val][{scenario_key}] selected_sim_thresh={best_thr:.2f}, temporal_prior_weight={best_tw:.2f}")
        return {
            "selected_sim_thresh": best_thr,
            "selected_temporal_prior_weight": best_tw,
            "val_frames": [int(val_specs[0].start_frame or 0), int(val_specs[0].end_frame or 0)],
            "sim_threshold_sweep": sim_sweep,
            "temporal_prior_weight_sweep": tw_sweep,
            "directed_temporal_priors": priors_serial,
        }


def _eval_detection_at_0001(
    specs: list[Any],
    gt_all_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    gt_clear_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    gt_ignore_by_cam: dict[str, dict[int, list[dict[str, Any]]]],
    detector_0001: Any,
    op_conf_thresh: float,
) -> dict[str, Any]:
    from src.data_manager.video_loader import FrameSource
    from src.evaluation.det_metrics import evaluate_detection_map

    det_metrics: dict[str, Any] = {}
    for spec in specs:
        preds_by_frame: dict[int, list[tuple[tuple[float, float, float, float], float]]] = {}
        with FrameSource.from_spec(spec, use_real_timestamps=False) as src:
            for f_idx, _, frame in src.iter_frames(max_frames=spec.max_frames):
                dets = detector_0001.detect_frame(frame, conf=0.001)
                preds_by_frame[f_idx] = [(d.bbox_xyxy, d.conf) for d in dets]
        det_metrics[spec.camera_id] = {
            "camera_id": spec.camera_id,
            "det_eval_conf_floor": 0.001,
            "all_gt": evaluate_detection_map(
                preds_by_frame,
                gt_all_by_cam[spec.camera_id],
                op_conf_thresh=op_conf_thresh,
            ),
            "clear_gt_h50_with_ignore": evaluate_detection_map(
                preds_by_frame,
                gt_clear_by_cam[spec.camera_id],
                op_conf_thresh=op_conf_thresh,
                ignore_by_frame=gt_ignore_by_cam[spec.camera_id],
            ),
        }
    return det_metrics


def _evaluate_run_dir_revised(
    scenario_key: str,
    stage_name: str,
    run_dir: Path,
    specs: list[Any],
    edges: list[Any],
    paths: dict[str, Path],
    sim_thresh: float,
    gt_reliable: bool,
    run_summary: dict[str, Any] | None = None,
    extractor: Any | None = None,
    detector_0001: Any | None = None,
    det_cache: dict[str, Any] | None = None,
    op_conf_thresh: float = 0.05,
    eval_reid: bool = True,
    render_error_sheet: bool = False,
) -> dict[str, Any]:
    from src.evaluation.mot_metrics import evaluate_single_cam_mot
    from src.evaluation.mtmct_metrics import evaluate_cross_camera
    from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval, evaluate_reid_retrieval

    p1 = run_dir / "phase1_tracking"
    p2 = run_dir / "phase2_association"
    gt_all_by_cam, gt_clear_by_cam, gt_ign_by_cam, clip_stats = _load_gt_sets_for_specs(specs, p1, paths["mot_seq2"])

    mot_all: dict[str, Any] = {}
    mot_clear: dict[str, Any] = {}
    tracklets_by_cam: dict[str, list[Any]] = {}
    all_trks: list[Any] = []

    for s in specs:
        tf = p1 / f"tracks_{s.camera_id}.json"
        if not tf.is_file():
            continue
        st = json.loads(tf.read_text(encoding="utf-8")).get("stats") or {}
        n_frames = int(st.get("processed_frames") or 0) or None
        mot_all[s.camera_id] = evaluate_single_cam_mot(tf, gt_all_by_cam[s.camera_id], num_frames=n_frames)
        mot_clear[s.camera_id] = evaluate_single_cam_mot(
            tf,
            gt_clear_by_cam[s.camera_id],
            num_frames=n_frames,
            ignore_by_frame=gt_ign_by_cam[s.camera_id],
        )
        trks = _load_tracklets_from_json(tf)
        tracklets_by_cam[s.camera_id] = trks
        all_trks.extend(trks)

    emb_map = _attach_embeddings_from_npz(all_trks, _resolve_raw_embeddings_npz(p2))

    # E2E Re-ID retrieval on actual tracker tracklets (strictly separate from Oracle GT-crop Re-ID)
    e2e_reid: dict[str, Any] = {}
    if len(specs) >= 2:
        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                ca, cb = specs[i].camera_id, specs[j].camera_id
                pair_key = f"{ca}<->{cb}"
                e2e_reid[pair_key] = evaluate_e2e_reid_retrieval(
                    tracklets_by_cam=tracklets_by_cam,
                    gt_by_cam=gt_all_by_cam,
                    embeddings_by_key=emb_map,
                    cam_a=ca,
                    cam_b=cb,
                    direction="both",
                )

    oracle_reid: dict[str, Any] = {}
    if eval_reid and extractor is not None and len(specs) >= 2:
        oracle_reid = evaluate_reid_retrieval(
            cam_a_spec=specs[0],
            cam_b_spec=specs[1],
            gt_a=gt_all_by_cam[specs[0].camera_id],
            gt_b=gt_all_by_cam[specs[1].camera_id],
            extractor=extractor,
            max_crops_per_id=8,
            min_box_h=32.0,
            pooling="quality_weighted",
            flip_tta=False,
            direction="both",
        )

    det_metrics: dict[str, Any] = {}
    if detector_0001 is not None:
        cache_key = f"{scenario_key}:{specs[0].start_frame}:{specs[0].end_frame}:{op_conf_thresh:.3f}"
        if det_cache is not None and cache_key in det_cache:
            det_metrics = det_cache[cache_key]
        else:
            det_metrics = _eval_detection_at_0001(
                specs,
                gt_all_by_cam,
                gt_clear_by_cam,
                gt_ign_by_cam,
                detector_0001,
                op_conf_thresh=op_conf_thresh,
            )
            if det_cache is not None:
                det_cache[cache_key] = det_metrics

    sheet_out = (paths["vis_dir"] / f"revised_error_cases_{scenario_key}_{stage_name}.png") if render_error_sheet else None
    ephemeral_crops = _extract_ephemeral_blurred_crops(specs, all_trks) if render_error_sheet else None
    mtmct = evaluate_cross_camera(
        run_dir=run_dir,
        gt_by_cam=gt_all_by_cam,
        sim_thresh=sim_thresh,
        iou_thresh=0.50,
        error_sheet_out=sheet_out,
        scenario_title=f"{scenario_key} [{stage_name}] (thr={sim_thresh:.2f})",
        ignore_by_cam=gt_ign_by_cam,
        gt_cross_cam_id_reliable=gt_reliable,
        ephemeral_crops=ephemeral_crops,
    )
    if ephemeral_crops is not None:
        ephemeral_crops.clear()

    return {
        "scenario": scenario_key,
        "stage": stage_name,
        "run_dir": str(run_dir),
        "sim_thresh": sim_thresh,
        "gt_clipping_stats": clip_stats,
        "performance": _collect_run_perf_stats(run_dir, run_summary=run_summary),
        "detection": det_metrics,
        "mot_all_gt": mot_all,
        "mot_clear_gt_h50_ignore": mot_clear,
        "oracle_reid_gt_crops": oracle_reid,
        "e2e_reid_tracker_tracklets": e2e_reid,
        "cross_camera": mtmct,
    }


def _make_temp_base_cfg(base_cfg_path: Path, overrides: dict[str, Any], tmp_dir: Path, tag: str) -> Path:
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
    for section, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(vals)
        else:
            cfg[section] = vals
    out_cfg = tmp_dir / f"base_{tag}.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_cfg


def _re_associate_with_priors(
    run_dir: Path,
    edges: list[Any],
    fitted_priors: dict[tuple[str, str], dict[str, Any]],
    sim_thresh: float,
    temporal_prior_weight: float,
    transitive_consistency_check: bool,
    enable_stitching: bool,
    base_cfg: dict[str, Any],
) -> None:
    from src.association.cross_camera import CrossCameraAssociator, export_association_results
    from src.association.stitching import stitch_same_camera_tracklets_with_map
    from src.association.topology import CameraTopology
    from src.privacy.anonymizer import AnonymousIdManager

    p1 = run_dir / "phase1_tracking"
    p2 = run_dir / "phase2_association"
    all_trks: list[Any] = []
    for tf in sorted(p1.glob("tracks_*.json")):
        all_trks.extend(_load_tracklets_from_json(tf))
    _attach_embeddings_from_npz(all_trks, p2 / "tracklet_embeddings.npz")

    assoc_cfg = base_cfg.get("association") or {}
    if enable_stitching:
        assoc_trks, raw_to_stitched = stitch_same_camera_tracklets_with_map(
            all_trks,
            max_gap_sec=float(assoc_cfg.get("stitch_max_gap_sec", 5.0)),
            min_sim=float(assoc_cfg.get("stitch_min_sim", 0.70)),
            max_speed_px_per_sec=float(assoc_cfg.get("stitch_max_speed_px_per_sec", 450.0)),
        )
    else:
        assoc_trks = all_trks
        raw_to_stitched = {t.tracklet_key: t.tracklet_key for t in all_trks}

    default_tw = tuple(assoc_cfg.get("default_time_window_sec", [0.0, 60.0]))
    topo = CameraTopology(
        edges=edges,
        default_time_window_sec=(float(default_tw[0]), float(default_tw[1])),
        use_topology=True,
        min_overlap_sec=float(assoc_cfg.get("overlap_min_sec", 0.0)),
        sync_tolerance_sec=float(assoc_cfg.get("overlap_sync_tolerance_sec", 0.5)),
    )
    topo.temporal_priors = fitted_priors
    associator = CrossCameraAssociator(
        topology=topo,
        similarity_threshold=sim_thresh,
        use_hungarian=True,
        assignment_mode="pre_gated_dummy",
        temporal_prior_weight=temporal_prior_weight,
        transitive_consistency_check=transitive_consistency_check,
    )
    assoc_res = associator.associate(assoc_trks, id_manager=AnonymousIdManager(prefix="Anon-"))
    for rk, sk in raw_to_stitched.items():
        if rk not in assoc_res["tracklet_to_anon"] and sk in assoc_res["tracklet_to_anon"]:
            assoc_res["tracklet_to_anon"][rk] = assoc_res["tracklet_to_anon"][sk]
    export_association_results(assoc_res, assoc_trks, p2)


def _run_stage_for_scenario(
    stage: str,
    scenario_key: str,
    cfg_path: Path,
    paths: dict[str, Path],
    val_params: dict[str, Any],
    gt_reliable: bool,
    extractor: Any,
    detector_0001: Any,
    det_cache: dict[str, Any],
    max_frames: int | None = None,
    save_video: bool = False,
) -> dict[str, Any]:
    from src.data_manager.video_loader import load_cameras_config
    from src.pipeline import run_pipeline

    _, specs, edges = load_cameras_config(cfg_path)
    if max_frames is not None:
        for s in specs:
            s.max_frames = int(max_frames)

    base_cfg = yaml.safe_load(paths["base_cfg"].read_text(encoding="utf-8")) or {}
    val_sc = val_params.get(scenario_key) or (val_params.get("plaza") if scenario_key == "3cam" else {}) or {}
    sim_thr = float(val_sc.get("selected_sim_thresh", 0.65))
    tw = float(val_sc.get("selected_temporal_prior_weight", 0.10))
    raw_priors = val_sc.get("directed_temporal_priors") or {}
    fitted_priors = {tuple(k.split("->", 1)): v for k, v in raw_priors.items() if "->" in k}

    b2_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b2"
    if stage == "b3" and (b2_dir / "phase1_tracking").is_dir() and (b2_dir / "run_summary.json").is_file():
        out_dir = b2_dir
        run_summary = json.loads((b2_dir / "run_summary.json").read_text(encoding="utf-8"))
        return _evaluate_run_dir_revised(
            scenario_key=scenario_key,
            stage_name="b3",
            run_dir=out_dir,
            specs=specs,
            edges=edges,
            paths=paths,
            sim_thresh=sim_thr,
            gt_reliable=gt_reliable,
            run_summary=run_summary,
            extractor=extractor,
            detector_0001=detector_0001,
            det_cache=det_cache,
            op_conf_thresh=0.05,
            eval_reid=True,
            render_error_sheet=True,
        )

    out_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_{stage}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    stage_opts: dict[str, dict[str, Any]] = {
        "b0_repro": {
            "det_conf": 0.35,
            "use_real_timestamps": False,
            "assignment_mode": "legacy_forced",
            "temporal_prior_weight": 0.0,
            "enable_same_cam_stitching": False,
            "transitive_consistency_check": False,
            "pooling": "mean",
            "sim_thresh": 0.65,
            "inject_priors": False,
        },
        "b1": {
            "det_conf": 0.35,
            "use_real_timestamps": False,
            "assignment_mode": "pre_gated_dummy",
            "temporal_prior_weight": 0.0,
            "enable_same_cam_stitching": False,
            "transitive_consistency_check": False,
            "pooling": "mean",
            "sim_thresh": sim_thr,
            "inject_priors": False,
        },
        "b2": {
            "det_conf": 0.05,
            "use_real_timestamps": False,
            "assignment_mode": "pre_gated_dummy",
            "temporal_prior_weight": 0.0,
            "enable_same_cam_stitching": False,
            "transitive_consistency_check": False,
            "pooling": "mean",
            "sim_thresh": sim_thr,
            "inject_priors": False,
        },
        "b3": {
            "det_conf": 0.05,
            "use_real_timestamps": False,
            "assignment_mode": "pre_gated_dummy",
            "temporal_prior_weight": 0.0,
            "enable_same_cam_stitching": False,
            "transitive_consistency_check": False,
            "pooling": "mean",
            "sim_thresh": sim_thr,
            "inject_priors": False,
        },
        "b4": {
            "det_conf": 0.05,
            "use_real_timestamps": True,
            "assignment_mode": "pre_gated_dummy",
            "temporal_prior_weight": tw,
            "enable_same_cam_stitching": False,
            "transitive_consistency_check": True,
            "pooling": "mean",
            "sim_thresh": sim_thr,
            "inject_priors": True,
        },
        "b5": {
            "det_conf": 0.05,
            "use_real_timestamps": True,
            "assignment_mode": "pre_gated_dummy",
            "temporal_prior_weight": tw,
            "enable_same_cam_stitching": True,
            "transitive_consistency_check": True,
            "pooling": "quality_weighted",
            "sim_thresh": sim_thr,
            "inject_priors": True,
        },
    }
    opts = stage_opts[stage]

    paths["cache_tmp"].mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(paths["cache_tmp"])) as td:
        tmp_base = _make_temp_base_cfg(
            paths["base_cfg"],
            {"detector": {"conf": opts["det_conf"]}},
            Path(td),
            f"{scenario_key}_{stage}",
        )
        run_summary = run_pipeline(
            base_config_path=tmp_base,
            cameras_config_path=cfg_path,
            out_dir=out_dir,
            save_video=save_video,
            max_frames=max_frames,
            pooling=opts["pooling"],
            similarity_threshold=opts["sim_thresh"],
            run_analytics=(stage == "b5"),
            flip_tta=False,
            retain_raw_crops=False,
            use_real_timestamps=opts["use_real_timestamps"],
            assignment_mode=opts["assignment_mode"],
            temporal_prior_weight=opts["temporal_prior_weight"],
            temporal_priors=fitted_priors if (opts["inject_priors"] and fitted_priors) else None,
            enable_same_cam_stitching=opts["enable_same_cam_stitching"],
            transitive_consistency_check=opts["transitive_consistency_check"],
        )

    return _evaluate_run_dir_revised(
        scenario_key=scenario_key,
        stage_name=stage,
        run_dir=out_dir,
        specs=specs,
        edges=edges,
        paths=paths,
        sim_thresh=opts["sim_thresh"],
        gt_reliable=gt_reliable,
        run_summary=run_summary,
        extractor=extractor if stage in {"b3", "b5"} else None,
        detector_0001=detector_0001 if stage in {"b0_repro", "b3", "b5"} else None,
        det_cache=det_cache,
        op_conf_thresh=opts["det_conf"],
        eval_reid=(stage in {"b3", "b5"}),
        render_error_sheet=(stage in {"b3", "b5"}),
    )


def _run_conf_ablation(
    scenario_key: str,
    cfg_path: Path,
    paths: dict[str, Path],
    val_params: dict[str, Any],
    gt_reliable: bool,
    detector_0001: Any,
    det_cache: dict[str, Any],
    max_frames: int | None = None,
) -> dict[str, Any]:
    from src.data_manager.video_loader import load_cameras_config
    from src.pipeline import run_pipeline

    _, specs, edges = load_cameras_config(cfg_path)
    if max_frames is not None:
        for s in specs:
            s.max_frames = int(max_frames)
    sim_thr = float((val_params.get(scenario_key) or {}).get("selected_sim_thresh", 0.65))

    reusable_dirs = {
        0.35: PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b1",
        0.05: PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b2",
    }

    ablation_out: dict[str, Any] = {}
    for conf_val in (0.35, 0.10, 0.05):
        tag = f"conf_{conf_val:.2f}".replace(".", "p")
        reuse = reusable_dirs.get(conf_val)
        if reuse is not None and (reuse / "phase1_tracking").is_dir() and (reuse / "run_summary.json").is_file():
            out_dir = reuse
            run_summary = json.loads((reuse / "run_summary.json").read_text(encoding="utf-8"))
        else:
            out_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b2_{tag}"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            paths["cache_tmp"].mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(paths["cache_tmp"])) as td:
                tmp_base = _make_temp_base_cfg(
                    paths["base_cfg"],
                    {"detector": {"conf": conf_val}},
                    Path(td),
                    f"{scenario_key}_{tag}",
                )
                run_summary = run_pipeline(
                    base_config_path=tmp_base,
                    cameras_config_path=cfg_path,
                    out_dir=out_dir,
                    save_video=False,
                    max_frames=max_frames,
                    pooling="mean",
                    similarity_threshold=sim_thr,
                    run_analytics=False,
                    retain_raw_crops=False,
                    use_real_timestamps=False,
                    assignment_mode="pre_gated_dummy",
                    temporal_prior_weight=0.0,
                    enable_same_cam_stitching=False,
                    transitive_consistency_check=False,
                )
        ablation_out[f"conf={conf_val:.2f}"] = _evaluate_run_dir_revised(
            scenario_key=scenario_key,
            stage_name=f"b2_{tag}",
            run_dir=out_dir,
            specs=specs,
            edges=edges,
            paths=paths,
            sim_thresh=sim_thr,
            gt_reliable=gt_reliable,
            run_summary=run_summary,
            extractor=None,
            detector_0001=detector_0001,
            det_cache=det_cache,
            op_conf_thresh=conf_val,
            eval_reid=False,
            render_error_sheet=False,
        )
    return ablation_out


def _run_reid_ablation(
    scenario_key: str,
    cfg_path: Path,
    paths: dict[str, Path],
    extractor: Any,
    val_params: dict[str, Any],
    gt_reliable: bool,
    max_frames: int | None = None,
) -> dict[str, Any]:
    from src.association.topology import CameraTopology
    from src.data_manager.video_loader import load_cameras_config
    from src.evaluation.reid_metrics import evaluate_e2e_reid_retrieval, evaluate_reid_retrieval
    from src.reid.osnet_extractor import extract_tracklet_features

    _, specs, edges = load_cameras_config(cfg_path)
    if max_frames is not None:
        for s in specs:
            s.max_frames = int(max_frames)

    # Reuse B5 (or B4/B2) Phase 1 tracklets if available
    candidate_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b5"
    if not (candidate_dir / "phase1_tracking").is_dir():
        candidate_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b4"
    if not (candidate_dir / "phase1_tracking").is_dir():
        candidate_dir = PROJECT_ROOT / "outputs" / f"scout_{scenario_key}_b2"
    p1 = candidate_dir / "phase1_tracking"
    if not p1.is_dir():
        return {"status": "skipped", "reason": f"No phase1_tracking found under {candidate_dir}"}

    val_sc = val_params.get(scenario_key) or {}
    sim_thr = float(val_sc.get("selected_sim_thresh", 0.65))
    val_tw = float(val_sc.get("selected_temporal_prior_weight", 0.10))
    raw_priors = val_sc.get("directed_temporal_priors") or {}
    fitted_priors = {tuple(k.split("->", 1)): v for k, v in raw_priors.items() if "->" in k}
    topo = CameraTopology(edges=edges, use_topology=True)
    topo.temporal_priors = fitted_priors

    gt_all_by_cam, _, gt_ign_by_cam, _ = _load_gt_sets_for_specs(specs, p1, paths["mot_seq2"])
    variants = [
        ("mean", False),
        ("confidence_weighted", False),
        ("quality_weighted", False),
        ("quality_weighted", True),
    ]
    results: dict[str, Any] = {}
    for pooling_mode, flip_tta in variants:
        key = f"pooling={pooling_mode}_tta={int(flip_tta)}"
        oracle = evaluate_reid_retrieval(
            cam_a_spec=specs[0],
            cam_b_spec=specs[1],
            gt_a=gt_all_by_cam[specs[0].camera_id],
            gt_b=gt_all_by_cam[specs[1].camera_id],
            extractor=extractor,
            max_crops_per_id=8,
            min_box_h=32.0,
            pooling=pooling_mode,
            flip_tta=flip_tta,
            direction="both",
        )
        trks_by_cam: dict[str, list[Any]] = {}
        all_trks: list[Any] = []
        for s in specs:
            trks = _load_tracklets_from_json(p1 / f"tracks_{s.camera_id}.json")
            extract_tracklet_features(
                spec=s,
                tracklets=trks,
                extractor=extractor,
                crops_out_dir=None,
                max_crops_per_tracklet=16,
                pooling=pooling_mode,
                flip_tta=flip_tta,
                retain_raw_crops=False,
                use_real_timestamps=True,
            )
            trks_by_cam[s.camera_id] = trks
            all_trks.extend(trks)
        e2e = evaluate_e2e_reid_retrieval(
            tracklets_by_cam=trks_by_cam,
            gt_by_cam=gt_all_by_cam,
            cam_a=specs[0].camera_id,
            cam_b=specs[1].camera_id,
            direction="both",
        )
        cross_cam = _eval_assoc_variant(
            all_trks,
            topo,
            sim_thr,
            gt_all_by_cam,
            p1,
            assignment_mode="pre_gated_dummy",
            temporal_prior_weight=val_tw,
            transitive_consistency_check=True,
            ignore_by_cam=gt_ign_by_cam,
            gt_cross_cam_id_reliable=gt_reliable,
        )
        results[key] = {
            "oracle_gt_crops": oracle,
            "e2e_tracker_tracklets": e2e,
            "cross_camera": cross_cam,
        }
    return results


def _write_summary_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
    if not records:
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)


def _build_flat_row(scenario: str, stage: str, res: dict[str, Any]) -> dict[str, Any]:
    cc = res.get("cross_camera") or {}
    perf = res.get("performance") or {}
    mot_all = res.get("mot_all_gt") or {}
    mot_clr = res.get("mot_clear_gt_h50_ignore") or {}
    det = res.get("detection") or {}

    mota_all = [v.get("MOTA", 0.0) for v in mot_all.values()]
    idf1_all = [v.get("IDF1", 0.0) for v in mot_all.values()]
    fm_all = [v.get("FM", 0) for v in mot_all.values()]
    mota_clr = [v.get("MOTA", 0.0) for v in mot_clr.values()]
    map50_clr = [
        v.get("clear_gt_h50_with_ignore", {}).get("mAP@0.5")
        for v in det.values()
        if isinstance(v, dict) and v.get("clear_gt_h50_with_ignore")
    ]
    return {
        "scenario": scenario,
        "stage": stage,
        "metric_tier": cc.get("metric_tier", "proxy_diagnostic"),
        "sim_thresh": res.get("sim_thresh"),
        "mean_det_mAP@0.5_clear_h50": round(float(np.mean(map50_clr)), 4) if map50_clr else None,
        "mean_MOTA_all": round(float(np.mean(mota_all)), 4) if mota_all else None,
        "mean_MOTA_clear_h50": round(float(np.mean(mota_clr)), 4) if mota_clr else None,
        "mean_IDF1_all": round(float(np.mean(idf1_all)), 4) if idf1_all else None,
        "total_FM_all": int(sum(fm_all)) if fm_all else None,
        "link_precision": cc.get("link_precision"),
        "link_recall": cc.get("link_recall"),
        "link_f1": cc.get("link_f1"),
        "identity_coverage": cc.get("identity_coverage"),
        "global_IDF1": cc.get("global_IDF1"),
        "mean_processing_fps": perf.get("mean_processing_fps"),
        "peak_vram_mb": perf.get("peak_vram_mb"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Revised SCOUT evaluation & B0-B5 rebuild benchmark runner")
    parser.add_argument(
        "--stages",
        type=str,
        default="b0_revised",
        help="Comma-separated stages: b0_revised,b0_repro,b1,b2,b3,b4,b5,conf_ablation,reid_ablation,temporal_ablation,all",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="corridor,plaza",
        help="Comma-separated scenarios: corridor,plaza,3cam",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick smoke checks")
    parser.add_argument("--save-video", action="store_true", help="Render global/tracked MP4 videos")
    parser.add_argument("--recalibrate-val", action="store_true", help="Force Val calibration even if val_calibrated_params.yaml exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    paths = _get_paths()
    paths["revised_dir"].mkdir(parents=True, exist_ok=True)
    paths["post_fix_dir"].mkdir(parents=True, exist_ok=True)
    paths["vis_dir"].mkdir(parents=True, exist_ok=True)
    paths["cache_tmp"].mkdir(parents=True, exist_ok=True)

    raw_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    stages = list(DEFAULT_STAGES) if "all" in raw_stages else raw_stages
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    gt_reliable, provenance_meta = _load_provenance_flag(paths["provenance"])
    print(f"[eval] R3 Provenance Gate: gt_cross_cam_id_reliable={gt_reliable}")

    from src.data_manager.video_loader import load_cameras_config

    val_yaml_path = paths["revised_dir"] / "val_calibrated_params.yaml"
    val_params: dict[str, Any] = {}
    if val_yaml_path.is_file():
        loaded_val = yaml.safe_load(val_yaml_path.read_text(encoding="utf-8")) or {}
        val_params = dict(loaded_val.get("scenarios") or {})

    # Lazy-load heavy GPU models only for stages that require inference
    need_gpu = any(st != "b0_revised" for st in stages)
    detector_0001 = None
    extractor = None
    if need_gpu:
        base_cfg = yaml.safe_load(paths["base_cfg"].read_text(encoding="utf-8")) or {}
        from src.detection.yolo_detector import YOLODetector
        from src.reid.osnet_extractor import OSNetExtractor

        detector_0001 = YOLODetector(
            weights_path=base_cfg["detector"]["weights_path"],
            conf=0.001,
            iou=float(base_cfg["detector"].get("iou", 0.50)),
            imgsz=int(base_cfg["detector"].get("imgsz", 640)),
            classes=base_cfg["detector"].get("classes", [0]),
            device=str(base_cfg["detector"].get("device", "cuda:0")),
        )
        extractor = OSNetExtractor(
            weights_path=base_cfg["reid"]["weights_path"],
            arch=str(base_cfg["reid"].get("arch", "osnet_x1_0")),
            input_size=tuple(base_cfg["reid"].get("input_size", [256, 128])),
            batch_size=int(base_cfg["reid"].get("batch_size", 64)),
            device=str(base_cfg["reid"].get("device", "cuda:0")),
        )

    # Calibrate on Val splits when missing or explicitly requested
    need_val = any(st in {"b1", "b2", "b3", "b4", "b5", "conf_ablation", "temporal_ablation"} for st in stages)
    if need_val:
        val_updated = False
        for sc in scenarios:
            if sc not in ("corridor", "plaza"):
                continue
            if sc not in val_params or args.recalibrate_val or ("all" in raw_stages and args.max_frames is None):
                cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
                _, _, edges = load_cameras_config(cfg_path)
                val_specs = _val_specs_for_scenario(sc, paths["img_seq2"], max_frames=args.max_frames)
                val_params[sc] = _calibrate_on_val(sc, val_specs, edges, paths, gt_reliable, max_frames=args.max_frames)
                val_updated = True
        if val_updated or not val_yaml_path.is_file():
            val_payload = {
                "note": (
                    "Val (Corridor 1200..2399, Plaza 3000..4199) and Test (Corridor 7200..8399, Plaza 8400..9599) "
                    "both originate from SCOUT sequence_2 (disjoint windows within the same sequence). "
                    "Per R3 gate, sequence_2 cross-camera GT IDs carry gt_cross_cam_id_reliable=false."
                ),
                "provenance": provenance_meta,
                "scenarios": val_params,
            }
            val_yaml_path.write_text(yaml.safe_dump(val_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    det_cache: dict[str, Any] = {}
    all_stage_results: dict[str, Any] = {}
    flat_rows: list[dict[str, Any]] = []

    # 1) Read-only evaluation of pre-audit B0 outputs under revised protocol
    if "b0_revised" in stages:
        b0_map = {
            "corridor": PROJECT_ROOT / "outputs" / "scout_corridor_cam12_15",
            "plaza": PROJECT_ROOT / "outputs" / "scout_plaza_cam23_24",
        }
        b0_res: dict[str, Any] = {}
        for sc in scenarios:
            if sc not in b0_map or not b0_map[sc].is_dir():
                continue
            cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
            _, specs, edges = load_cameras_config(cfg_path)
            b0_res[sc] = _evaluate_run_dir_revised(
                scenario_key=sc,
                stage_name="b0_pre_audit_readonly",
                run_dir=b0_map[sc],
                specs=specs,
                edges=edges,
                paths=paths,
                sim_thresh=0.65 if sc == "corridor" else 0.55,
                gt_reliable=gt_reliable,
                run_summary=None,
                extractor=None,
                detector_0001=None,
                eval_reid=False,
                render_error_sheet=False,
            )
            flat_rows.append(_build_flat_row(sc, "b0_revised_readonly", b0_res[sc]))
        all_stage_results["b0_revised"] = b0_res
        (paths["revised_dir"] / "b0_revised_metrics.json").write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": b0_res}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 2) Sequential B0_repro -> B5 runs (and standalone 3cam when requested without b5)
    for st in ("b0_repro", "b1", "b2", "b3", "b4", "b5"):
        if st not in stages:
            continue
        st_scenarios = list(scenarios)
        if st == "b5" and ("3cam" not in st_scenarios):
            st_scenarios.append("3cam")
        st_res: dict[str, Any] = {}
        for sc in st_scenarios:
            if sc not in SCENARIO_CONFIGS:
                continue
            if st != "b5" and sc == "3cam":
                continue
            cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
            st_res[sc] = _run_stage_for_scenario(
                stage=st,
                scenario_key=sc,
                cfg_path=cfg_path,
                paths=paths,
                val_params=val_params,
                gt_reliable=gt_reliable,
                extractor=extractor,
                detector_0001=detector_0001,
                det_cache=det_cache,
                max_frames=args.max_frames,
                save_video=args.save_video,
            )
            flat_rows.append(_build_flat_row(sc, st, st_res[sc]))
        all_stage_results[st] = st_res
        target_dir = paths["post_fix_dir"] if st == "b5" else paths["revised_dir"]
        (target_dir / f"{st}_metrics.json").write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": st_res}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if "3cam" in stages and "b5" not in stages:
        b5_json_path = paths["post_fix_dir"] / "b5_metrics.json"
        b5_existing: dict[str, Any] = {}
        if b5_json_path.is_file():
            b5_existing = dict((json.loads(b5_json_path.read_text(encoding="utf-8")) or {}).get("scenarios") or {})
        cfg_path = resolve_path_token(SCENARIO_CONFIGS["3cam"], project_root=PROJECT_ROOT)
        b5_existing["3cam"] = _run_stage_for_scenario(
            stage="b5",
            scenario_key="3cam",
            cfg_path=cfg_path,
            paths=paths,
            val_params=val_params,
            gt_reliable=gt_reliable,
            extractor=extractor,
            detector_0001=detector_0001,
            det_cache=det_cache,
            max_frames=args.max_frames,
            save_video=args.save_video,
        )
        all_stage_results["b5"] = b5_existing
        b5_json_path.write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": b5_existing}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 3) R2 detector conf ablation inside B2
    if "conf_ablation" in stages:
        conf_res: dict[str, Any] = {}
        for sc in scenarios:
            if sc not in ("corridor", "plaza"):
                continue
            cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
            conf_res[sc] = _run_conf_ablation(
                scenario_key=sc,
                cfg_path=cfg_path,
                paths=paths,
                val_params=val_params,
                gt_reliable=gt_reliable,
                detector_0001=detector_0001,
                det_cache=det_cache,
                max_frames=args.max_frames,
            )
            for tag, item in conf_res[sc].items():
                flat_rows.append(_build_flat_row(sc, f"b2_{tag}", item))
        all_stage_results["conf_ablation"] = conf_res
        (paths["revised_dir"] / "conf_ablation_metrics.json").write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": conf_res}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 4) R4/R5 Re-ID pooling & flip-TTA ablation
    if "reid_ablation" in stages:
        reid_res: dict[str, Any] = {}
        for sc in scenarios:
            if sc not in ("corridor", "plaza"):
                continue
            cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
            reid_res[sc] = _run_reid_ablation(
                sc,
                cfg_path,
                paths,
                extractor=extractor,
                val_params=val_params,
                gt_reliable=gt_reliable,
                max_frames=args.max_frames,
            )
        all_stage_results["reid_ablation"] = reid_res
        (paths["revised_dir"] / "reid_ablation_metrics.json").write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": reid_res}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 5) R5/H Temporal prior & real-timestamps ablation
    if "temporal_ablation" in stages:
        from src.association.topology import CameraTopology

        temp_res: dict[str, Any] = {}
        for sc in scenarios:
            if sc not in ("corridor", "plaza"):
                continue
            cfg_path = resolve_path_token(SCENARIO_CONFIGS[sc], project_root=PROJECT_ROOT)
            _, specs, edges = load_cameras_config(cfg_path)
            val_sc = val_params.get(sc) or {}
            sim_thr = float(val_sc.get("selected_sim_thresh", 0.65))
            val_tw = float(val_sc.get("selected_temporal_prior_weight", 0.10))
            raw_priors = val_sc.get("directed_temporal_priors") or {}
            fitted_priors = {tuple(k.split("->", 1)): v for k, v in raw_priors.items() if "->" in k}

            sc_temp: dict[str, Any] = {}
            for ts_label, cand_tags in (("synth_ts", ("b3", "b2")), ("real_ts", ("b4", "b5"))):
                rdir = None
                for tag in cand_tags:
                    cand = PROJECT_ROOT / "outputs" / f"scout_{sc}_{tag}"
                    if (cand / "phase1_tracking").is_dir() and (cand / "phase2_association" / "tracklet_embeddings.npz").is_file():
                        rdir = cand
                        break
                if rdir is None:
                    continue
                p1 = rdir / "phase1_tracking"
                p2 = rdir / "phase2_association"
                gt_all_by_cam, _, gt_ign_by_cam, _ = _load_gt_sets_for_specs(specs, p1, paths["mot_seq2"])
                trks: list[Any] = []
                for s in specs:
                    trks.extend(_load_tracklets_from_json(p1 / f"tracks_{s.camera_id}.json"))
                _attach_embeddings_from_npz(trks, _resolve_raw_embeddings_npz(p2))

                topo = CameraTopology(edges=edges, use_topology=True)
                topo.temporal_priors = fitted_priors
                weights = [0.0] if ts_label == "synth_ts" else sorted({0.0, val_tw, 0.10, 0.20})
                for w in weights:
                    vkey = f"{ts_label}_tw={w:.2f}"
                    sc_temp[vkey] = _eval_assoc_variant(
                        trks,
                        topo,
                        sim_thr,
                        gt_all_by_cam,
                        p1,
                        assignment_mode="pre_gated_dummy",
                        temporal_prior_weight=w,
                        transitive_consistency_check=True,
                        ignore_by_cam=gt_ign_by_cam,
                        gt_cross_cam_id_reliable=gt_reliable,
                    )
            temp_res[sc] = sc_temp
        all_stage_results["temporal_ablation"] = temp_res
        (paths["revised_dir"] / "temporal_ablation_metrics.json").write_text(
            json.dumps({"provenance": provenance_meta, "scenarios": temp_res}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    elapsed = round(time.perf_counter() - t0, 2)
    summary_json_path = paths["post_fix_dir"] / "scout_revised_summary.json"
    merged_results: dict[str, Any] = {}
    if summary_json_path.is_file():
        try:
            prev_payload = json.loads(summary_json_path.read_text(encoding="utf-8"))
            merged_results = dict(prev_payload.get("results") or {})
        except Exception:
            merged_results = {}
    for k, v in all_stage_results.items():
        if isinstance(v, dict) and isinstance(merged_results.get(k), dict):
            merged_sc = dict(merged_results[k])
            merged_sc.update(v)
            merged_results[k] = merged_sc
        else:
            merged_results[k] = v

    summary_payload = {
        "total_eval_elapsed_sec": elapsed,
        "provenance": provenance_meta,
        "stages_executed": stages,
        "scenarios": scenarios,
        "results": merged_results,
    }
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rebuilt_rows: list[dict[str, Any]] = []
    for st in ("b0_revised", "b0_repro", "b1", "b2", "b3", "b4", "b5"):
        st_block = merged_results.get(st)
        if not isinstance(st_block, dict):
            continue
        row_stage = "b0_revised_readonly" if st == "b0_revised" else st
        for sc in ("corridor", "plaza", "3cam"):
            if isinstance(st_block.get(sc), dict):
                rebuilt_rows.append(_build_flat_row(sc, row_stage, st_block[sc]))
    conf_block = merged_results.get("conf_ablation")
    if isinstance(conf_block, dict):
        for sc in ("corridor", "plaza"):
            sc_conf = conf_block.get(sc)
            if isinstance(sc_conf, dict):
                for tag, item in sc_conf.items():
                    rebuilt_rows.append(_build_flat_row(sc, f"b2_{tag}", item))
    _write_summary_csv(rebuilt_rows or flat_rows, paths["post_fix_dir"] / "scout_revised_table.csv")

    print(f"\n[eval] DONE in {elapsed:.2f}s -> {paths['post_fix_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
