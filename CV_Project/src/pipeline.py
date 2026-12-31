"""Unified end-to-end Phase 1 + Phase 2 multi-camera tracking & Re-ID pipeline."""

from __future__ import annotations

import json
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import yaml
import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.association.cross_camera import (  # noqa: E402
    CrossCameraAssociator,
    export_association_results,
    render_global_annotated_videos,
)
from src.association.geometry_cost import GeometryCostEvaluator  # noqa: E402
from src.association.stitching import stitch_same_camera_tracklets_with_map  # noqa: E402
from src.association.topology import CameraTopology  # noqa: E402
from src.data_manager.schemas import Tracklet  # noqa: E402
from src.data_manager.video_loader import compute_shared_t0, load_cameras_config  # noqa: E402
from src.detection.yolo_detector import YOLODetector, get_peak_vram_mb, reset_peak_vram  # noqa: E402
from src.privacy.anonymizer import AnonymousIdManager  # noqa: E402
from src.reid.osnet_extractor import OSNetExtractor, extract_tracklet_features  # noqa: E402
from src.tracking.bytetrack_tracker import track_camera_stream  # noqa: E402


def _save_raw_tracklet_embeddings_npz(tracklets: list[Tracklet], npz_path: Path) -> Path:
    """Persist pre-stitching raw Phase-1 tracklet embeddings in standard NPZ format."""
    valid = [t for t in tracklets if t.embedding is not None]
    if valid:
        emb_keys = [t.tracklet_key for t in valid]
        emb_mat = np.stack([t.embedding for t in valid], axis=0).astype(np.float32)
        norms = np.clip(np.linalg.norm(emb_mat, axis=1, keepdims=True), 1e-12, None)
        normed = emb_mat / norms
        sim_mat = np.clip(normed @ normed.T, -1.0, 1.0).astype(np.float32)
        quality_arr = np.asarray([float(t.quality_score) for t in valid], dtype=np.float32)
        np.savez_compressed(
            npz_path,
            tracklet_keys=np.asarray(emb_keys),
            embeddings=emb_mat,
            similarity_matrix=sim_mat,
            quality_scores=quality_arr,
        )
    else:
        np.savez_compressed(
            npz_path,
            tracklet_keys=np.asarray([], dtype=str),
            embeddings=np.empty((0, 512), dtype=np.float32),
            similarity_matrix=np.empty((0, 0), dtype=np.float32),
            quality_scores=np.empty((0,), dtype=np.float32),
        )
    return npz_path


def _resolve_temporal_priors(
    temporal_priors: dict[Any, dict[str, Any]] | None,
    temporal_priors_yaml: str | Path | None,
    assoc_cfg: dict[str, Any],
) -> dict[Any, dict[str, Any]] | None:
    if temporal_priors is not None:
        return temporal_priors
    yaml_ref = temporal_priors_yaml if temporal_priors_yaml is not None else assoc_cfg.get("temporal_priors_yaml")
    if yaml_ref:
        yaml_path = resolve_path_token(yaml_ref, project_root=PROJECT_ROOT)
        if yaml_path.is_file():
            loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                if isinstance(loaded.get("temporal_priors"), dict):
                    return loaded["temporal_priors"]
                return loaded
    cfg_priors = assoc_cfg.get("temporal_priors")
    return cfg_priors if isinstance(cfg_priors, dict) else None


def runtime_device(requested: str) -> str:
    """Use the configured device when available and keep a CPU-only demo usable."""
    if requested.lower().startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print(f"[pipeline] {requested} unavailable. Using CPU.")
            return "cpu"
    return requested


def run_pipeline(
    base_config_path: str | Path,
    cameras_config_path: str | Path,
    out_dir: str | Path,
    blur_head: bool | None = None,
    save_video: bool = True,
    max_frames: int | None = None,
    pooling: str | None = None,
    similarity_threshold: float | None = None,
    run_analytics: bool = True,
    flip_tta: bool | None = None,
    retain_raw_crops: bool | None = None,
    use_real_timestamps: bool | None = None,
    assignment_mode: str | None = None,
    temporal_prior_weight: float | None = None,
    temporal_priors: dict[Any, dict[str, Any]] | None = None,
    temporal_priors_yaml: str | Path | None = None,
    enable_same_cam_stitching: bool | None = None,
    transitive_consistency_check: bool | None = None,
    geometry_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 (YOLO + ByteTrack) and Phase 2 (OSNet + Cross-Camera Association)."""
    t_start = time.perf_counter()
    resolved_base_cfg = resolve_path_token(base_config_path, project_root=PROJECT_ROOT)
    resolved_cam_cfg = resolve_path_token(cameras_config_path, project_root=PROJECT_ROOT)
    base_cfg = yaml.safe_load(resolved_base_cfg.read_text(encoding="utf-8")) or {}
    dataset_meta, specs, edges = load_cameras_config(resolved_cam_cfg)

    if max_frames is not None:
        for spec in specs:
            spec.max_frames = int(max_frames)

    out_path = resolve_path_token(out_dir, project_root=PROJECT_ROOT)
    p1_dir = out_path / "phase1_tracking"
    p2_dir = out_path / "phase2_association"
    crops_dir = p2_dir / "crops"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = base_cfg.get("data") or {}
    det_cfg = base_cfg.get("detector") or {}
    trk_cfg = base_cfg.get("tracker") or {}
    reid_cfg = base_cfg.get("reid") or {}
    assoc_cfg = base_cfg.get("association") or {}
    priv_cfg = base_cfg.get("privacy") or {}

    eff_use_real_timestamps = (
        bool(data_cfg.get("use_real_timestamps", True))
        if use_real_timestamps is None
        else bool(use_real_timestamps)
    )
    eff_blur = bool(priv_cfg.get("blur_head", False)) if blur_head is None else bool(blur_head)
    blur_kernel = int(priv_cfg.get("blur_kernel_size", 25))
    eff_retain_raw_crops = (
        bool(priv_cfg.get("retain_raw_crops", False))
        if retain_raw_crops is None
        else bool(retain_raw_crops)
    )
    if eff_retain_raw_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    eff_pooling = str(reid_cfg.get("pooling", "quality_weighted")) if pooling is None else str(pooling)
    eff_flip_tta = bool(reid_cfg.get("flip_tta", False)) if flip_tta is None else bool(flip_tta)

    sim_thresh = (
        float(assoc_cfg.get("similarity_threshold", 0.65))
        if similarity_threshold is None
        else float(similarity_threshold)
    )
    eff_assignment_mode = (
        str(assoc_cfg.get("assignment_mode", "pre_gated_dummy"))
        if assignment_mode is None
        else str(assignment_mode)
    )
    eff_temporal_prior_weight = (
        float(assoc_cfg.get("temporal_prior_weight", 0.0))
        if temporal_prior_weight is None
        else float(temporal_prior_weight)
    )
    eff_temporal_priors = _resolve_temporal_priors(temporal_priors, temporal_priors_yaml, assoc_cfg)
    eff_enable_stitching = (
        bool(assoc_cfg.get("enable_same_cam_stitching", True))
        if enable_same_cam_stitching is None
        else bool(enable_same_cam_stitching)
    )
    eff_transitive_consistency = (
        bool(assoc_cfg.get("transitive_consistency_check", True))
        if transitive_consistency_check is None
        else bool(transitive_consistency_check)
    )

    shared_t0 = compute_shared_t0(specs, use_real_timestamps=eff_use_real_timestamps)
    peer_cam_keys = [s.camera_id for s in specs]

    det_weights = resolve_path_token(det_cfg["weights_path"], project_root=PROJECT_ROOT)
    det_device = runtime_device(str(det_cfg.get("device", "cuda:0")))
    print(f"[pipeline] Loading YOLOv8 detector: {det_weights} ({det_device})")
    detector = YOLODetector(
        weights_path=det_weights,
        conf=float(det_cfg.get("conf", 0.05)),
        iou=float(det_cfg.get("iou", 0.50)),
        imgsz=int(det_cfg.get("imgsz", 640)),
        second_size=int(det_cfg.get("second_size", 0)),
        classes=det_cfg.get("classes", [0]),
        device=det_device,
    )

    # Phase 1: Single-camera tracking sequentially (writes raw tracks_{cam}.json before stitching)
    cam_stats: list[dict[str, Any]] = []
    all_tracklets: list[Tracklet] = []
    tracklets_by_cam: dict[str, list[Tracklet]] = {}
    peak_vram_samples: list[float] = []

    from src.detection.box_calibration import scoped_detectors
    eff_geom_cfg = dict(geometry_cfg) if geometry_cfg is not None else dict(base_cfg.get("geometry") or {})
    coefficients = det_cfg.get("box_calibration")
    calibrated, calibration_note = scoped_detectors(
        detector, coefficients, specs, dataset_meta, geometry=bool(eff_geom_cfg.get("enabled", False))
    )
    calibrated_cameras = list(calibrated)
    if calibration_note:
        print("[pipeline] " + calibration_note)
    if calibrated:
        frozen = json.loads((PROJECT_ROOT / "experiments/b6/frozen.json").read_bytes())
        if detector.weights_sha256 != frozen["sha256"]:
            raise ValueError("B6 校准系数与当前检测权重不对应。")
    for spec in specs:
        print(f"[pipeline][Phase 1] Tracking {spec.camera_id} from {spec.source_path}")
        cam_detector = calibrated.get(spec.camera_id, detector)
        res = track_camera_stream(
            spec=spec,
            detector=cam_detector,
            tracker_cfg=trk_cfg,
            out_dir=p1_dir,
            min_track_frames=int(trk_cfg.get("min_track_frames", 3)),
            save_video=save_video,
            blur_head=eff_blur,
            blur_kernel_size=blur_kernel,
            use_real_timestamps=eff_use_real_timestamps,
            t0_sec=shared_t0,
            peer_cam_keys=peer_cam_keys,
        )
        cam_stats.append(res["stats"])
        if res["stats"].get("peak_vram_mb") is not None:
            peak_vram_samples.append(float(res["stats"]["peak_vram_mb"]))
        tracklets_by_cam[spec.camera_id] = res["tracklets"]
        all_tracklets.extend(res["tracklets"])
        print(
            f"  -> {spec.camera_id}: {res['stats']['processed_frames']} frames, "
            f"{res['stats']['tracklets_count']} tracklets, {res['stats']['processing_fps']} FPS"
        )

    # Phase 2a: OSNet Re-ID feature extraction
    reid_weights = resolve_path_token(reid_cfg["weights_path"], project_root=PROJECT_ROOT)
    reid_device = runtime_device(str(reid_cfg.get("device", "cuda:0")))
    print(f"[pipeline][Phase 2] Loading OSNet: {reid_cfg['arch']} ({reid_weights})")
    reset_peak_vram(reid_device)
    extractor = OSNetExtractor(
        weights_path=reid_weights,
        arch=str(reid_cfg.get("arch", "osnet_x1_0")),
        input_size=tuple(reid_cfg.get("input_size", [256, 128])),
        batch_size=int(reid_cfg.get("batch_size", 64)),
        device=reid_device,
    )
    for spec in specs:
        trks = tracklets_by_cam.get(spec.camera_id, [])
        feats = extract_tracklet_features(
            spec=spec,
            tracklets=trks,
            extractor=extractor,
            crops_out_dir=crops_dir if eff_retain_raw_crops else None,
            max_crops_per_tracklet=int(reid_cfg.get("max_crops_per_tracklet", 16)),
            pooling=eff_pooling,
            flip_tta=eff_flip_tta,
            blur_head=eff_blur,
            blur_kernel_size=blur_kernel,
            retain_raw_crops=eff_retain_raw_crops,
            use_real_timestamps=eff_use_real_timestamps,
        )
        print(f"  -> {spec.camera_id}: extracted {len(feats)}/{len(trks)} tracklet embeddings")

    reid_peak_vram = get_peak_vram_mb(reid_device)
    if reid_peak_vram is not None:
        peak_vram_samples.append(float(reid_peak_vram))
    overall_peak_vram = round(max(peak_vram_samples), 2) if peak_vram_samples else None

    # Persist pre-stitching raw tracklet embeddings so Phase-1 embeddings are never lost
    raw_npz_path = _save_raw_tracklet_embeddings_npz(all_tracklets, p2_dir / "raw_tracklet_embeddings.npz")

    # Optional Phase 2a.5: Same-camera tracklet stitching (strictly after raw tracks_{cam}.json)
    if eff_enable_stitching:
        assoc_tracklets, raw_to_stitched = stitch_same_camera_tracklets_with_map(
            all_tracklets,
            max_gap_sec=float(assoc_cfg.get("stitch_max_gap_sec", 5.0)),
            min_sim=float(assoc_cfg.get("stitch_min_sim", 0.70)),
            max_speed_px_per_sec=float(assoc_cfg.get("stitch_max_speed_px_per_sec", 450.0)),
        )
    else:
        assoc_tracklets = list(all_tracklets)
        raw_to_stitched = {t.tracklet_key: t.tracklet_key for t in all_tracklets}

    # Phase 2b: Topology + Time-Window + Augmented Hungarian Cross-Camera Association
    default_tw = tuple(assoc_cfg.get("default_time_window_sec", [0.0, 60.0]))
    topology = CameraTopology(
        edges=edges,
        default_time_window_sec=(float(default_tw[0]), float(default_tw[1])),
        use_topology=bool(assoc_cfg.get("use_topology", True)),
        min_overlap_sec=float(assoc_cfg.get("overlap_min_sec", 0.0)),
        sync_tolerance_sec=float(assoc_cfg.get("overlap_sync_tolerance_sec", 0.5)),
        temporal_priors=eff_temporal_priors,
    )
    eff_geom_enabled = bool(eff_geom_cfg.get("enabled", False))
    geometry_evaluator: GeometryCostEvaluator | None = None
    eff_geom_mode = "none"
    if eff_geom_enabled:
        geometry_evaluator = GeometryCostEvaluator.from_config(
            eff_geom_cfg,
            specs=specs,
            project_root=PROJECT_ROOT,
        )
        eff_geom_mode = geometry_evaluator.config.mode

    associator = CrossCameraAssociator(
        topology=topology,
        similarity_threshold=sim_thresh,
        use_hungarian=bool(assoc_cfg.get("use_hungarian", True)),
        assignment_mode=eff_assignment_mode,
        temporal_prior_weight=eff_temporal_prior_weight,
        transitive_consistency_check=eff_transitive_consistency,
        geometry_evaluator=geometry_evaluator,
    )
    id_manager = AnonymousIdManager(prefix=str(priv_cfg.get("anonymous_prefix", "Anon-")))
    assoc_result = associator.associate(assoc_tracklets, id_manager=id_manager)

    # Propagate Anon-XXX mapping to any raw tracklets merged during same-camera stitching
    for raw_key, stitched_key in raw_to_stitched.items():
        if raw_key not in assoc_result["tracklet_to_anon"] and stitched_key in assoc_result["tracklet_to_anon"]:
            assoc_result["tracklet_to_anon"][raw_key] = assoc_result["tracklet_to_anon"][stitched_key]

    assoc_result["raw_to_stitched"] = dict(raw_to_stitched)
    exported_files = export_association_results(
        assoc_result,
        assoc_tracklets,
        p2_dir,
        raw_to_stitched=raw_to_stitched,
    )
    exported_files["raw_tracklet_embeddings_npz"] = str(raw_npz_path)

    global_videos: dict[str, str] = {}
    if save_video:
        global_videos = render_global_annotated_videos(
            specs=specs,
            tracklets=assoc_tracklets,
            tracklet_to_anon=assoc_result["tracklet_to_anon"],
            out_dir=p2_dir,
            blur_head=eff_blur,
            blur_kernel_size=blur_kernel,
            use_real_timestamps=eff_use_real_timestamps,
            t0_sec=shared_t0,
        )

    elapsed_total = time.perf_counter() - t_start
    summary = {
        "dataset": dataset_meta,
        "runtime_devices": {"detector": det_device, "reid": reid_device},
        "detector_sizes": [int(det_cfg.get("imgsz", 640))] + ([int(det_cfg["second_size"])] if det_cfg.get("second_size") else []),
        "detector_model": det_weights.name,
        "calibrated_cameras": calibrated_cameras,
        "calibration_note": calibration_note,
        "detector_weights_sha256": getattr(detector, "weights_sha256", None),
        "calibration_sha256": hashlib.sha256(json.dumps(coefficients, sort_keys=True).encode()).hexdigest() if calibrated else None,
        "config_sha256": hashlib.sha256(resolved_base_cfg.read_bytes()).hexdigest(),
        "base_config": str(resolved_base_cfg),
        "cameras_config": str(resolved_cam_cfg),
        "output_dir": str(out_path),
        "use_real_timestamps": eff_use_real_timestamps,
        "blur_head": eff_blur,
        "retain_raw_crops": eff_retain_raw_crops,
        "pooling": eff_pooling,
        "flip_tta": eff_flip_tta,
        "similarity_threshold": sim_thresh,
        "assignment_mode": eff_assignment_mode,
        "temporal_prior_weight": eff_temporal_prior_weight,
        "temporal_priors_count": len(topology.temporal_priors),
        "enable_same_cam_stitching": eff_enable_stitching,
        "transitive_consistency_check": eff_transitive_consistency,
        "geometry_enabled": eff_geom_enabled,
        "geometry_mode": eff_geom_mode,
        "total_elapsed_sec": round(elapsed_total, 4),
        "peak_vram_mb": overall_peak_vram,
        "cameras": cam_stats,
        "raw_tracklets_count": len(all_tracklets),
        "total_tracklets": len(assoc_tracklets),
        "total_identities": len(assoc_result["identities"]),
        "cross_camera_identities": sum(1 for gid in assoc_result["identities"] if len(gid.cameras) > 1),
        "total_links": len(assoc_result["links"]),
        "exported_files": exported_files,
        "global_videos": global_videos,
    }
    summary_path = out_path / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if run_analytics:
        from src.analytics.metrics_analytics import analyze_run

        print("[pipeline][Phase 3] Computing trajectory, ROI, heatmap & topology analytics...")
        analytics_res = analyze_run(out_path)
        summary["analytics_summary_path"] = str(out_path / "analytics" / "analytics_summary.json")
        summary["analytics_files"] = {
            **analytics_res.get("data_files", {}),
            "charts": analytics_res.get("charts", {}),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[pipeline] DONE in {elapsed_total:.2f}s | identities={summary['total_identities']} "
        f"(cross_cam={summary['cross_camera_identities']}), links={summary['total_links']}"
    )
    return summary
